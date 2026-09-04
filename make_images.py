"""
Render the Luminet black hole, HD, in the style of the 1979 original.

    python3 make_images.py                  # defaults: 80 deg, 3200x1900
    python3 make_images.py --quality draft   # fast preview
    python3 make_images.py --inclination 85 --width 5000 --height 3000

Outputs land in ./output.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import luminet_physics as lp
import luminet_render as lr

QUALITY = {
    #            n_radii  n_azimuth  supersample
    "draft":    (200,     900,       1),
    "standard": (420,     2000,      2),
    "fine":     (700,     3600,      2),
}


def block_average(image, factor):
    """Downsample by an integer factor, averaging each block (antialiasing)."""
    if factor == 1:
        return image
    h, w = image.shape
    h -= h % factor
    w -= w % factor
    return image[:h, :w].reshape(h // factor, factor,
                                 w // factor, factor).mean(axis=(1, 3))


def draw_curves(path, curve_sets, extent, width, height, background="white"):
    """Plot line art -- isoradials or isophotes -- as ink on paper."""
    dpi = 100.0
    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)
    x0, x1, y0, y1 = extent
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    ink = "black" if background == "white" else "white"
    for xs, ys, lw, alpha in curve_sets:
        ax.plot(xs, ys, color=ink, linewidth=lw, alpha=alpha,
                solid_capstyle="round", solid_joinstyle="round")

    canvas.draw()
    fig.savefig(path, dpi=dpi, facecolor=background)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inclination", type=float, default=80.0,
                    help="observer polar angle in degrees; 90 is edge-on "
                         "(default 80, as in Luminet 1979)")
    ap.add_argument("--r-inner", type=float, default=lp.R_ISCO,
                    help="inner disk radius in units of M (default 6, the ISCO)")
    ap.add_argument("--r-outer", type=float, default=200.0,
                    help="outer disk radius in units of M (default 200; it "
                         "needs to reach ~100 to fully occult the ghost "
                         "image's lower arc, and beyond that the original "
                         "cannot constrain it -- so this is set large enough "
                         "that the disk also runs past the edge of the plate "
                         "rather than ending inside it)")
    ap.add_argument("--frame-radius", type=float, default=34.0,
                    help="half-width of the plate in units of M (default 34, "
                         "fitted against the original); 0 fits the frame to "
                         "the disk instead")
    ap.add_argument("--width", type=int, default=3200)
    ap.add_argument("--height", type=int, default=1900)
    ap.add_argument("--quality", choices=sorted(QUALITY), default="standard")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="tone curve; lower is higher contrast (default 1.0, "
                         "fitted against the original)")
    ap.add_argument("--percentile", type=float, default=99.0,
                    help="flux percentile mapped to white (default 99.0, "
                         "fitted against the original)")
    ap.add_argument("--zoom", type=float, default=1.15,
                    help="crop tightness; >1 lets the faint outer disk run off "
                         "the plate, as in the original (default 1.15)")
    ap.add_argument("--ink", choices=("stipple", "halftone"), default="stipple",
                    help="stipple varies dot *density* like a pen; halftone "
                         "varies dot size on a fixed grid like a printer")
    ap.add_argument("--density", type=float, default=0.55,
                    help="stipple density exponent; lower fills dim areas in "
                         "more readily (default 0.55)")
    ap.add_argument("--dot", type=int, default=0,
                    help="dot lattice spacing in pixels (default: scale with "
                         "output width, about 1280 dots across)")
    ap.add_argument("--outdir", default="output")
    args = ap.parse_args()

    # Keep the grain the same relative size whatever the output resolution.
    dot = args.dot if args.dot > 0 else max(2, round(args.width / 1280))

    n_radii, n_azimuth, supersample = QUALITY[args.quality]
    theta0 = np.deg2rad(args.inclination)
    os.makedirs(args.outdir, exist_ok=True)
    out = lambda name: os.path.join(args.outdir, name)

    disk = dict(r_inner=args.r_inner, r_outer=args.r_outer)

    # --- the computation Luminet ran on the IBM ---------------------------
    print(f"inclination {args.inclination} deg, disk {args.r_inner}-{args.r_outer} M, "
          f"mesh {n_radii}x{n_azimuth}")
    t0 = time.time()
    secondary = lp.image_of_disk(theta0, n_radii=n_radii, n_azimuth=n_azimuth,
                                 order=1, **disk)
    print(f"  secondary image  {time.time()-t0:5.1f}s   "
          f"{secondary['blocked'].mean()*100:.0f}% hidden behind the disk")
    t0 = time.time()
    direct = lp.image_of_disk(theta0, n_radii=n_radii, n_azimuth=n_azimuth,
                              order=0, **disk)
    print(f"  direct image     {time.time()-t0:5.1f}s")

    layers = [secondary, direct]          # secondary first: the disk overpaints it
    if args.frame_radius > 0:
        extent = lr.frame_of_radius(args.frame_radius, args.width / args.height)
    else:
        extent = lr.frame_for(layers, args.width / args.height, zoom=args.zoom)
    scale = lr.reference_scale(layers, args.percentile)

    # --- greyscale flux map ----------------------------------------------
    t0 = time.time()
    # rasterize returns linear flux; the display tone curve is applied here.
    brightness = block_average(
        lr.rasterize(layers, args.width * supersample, args.height * supersample,
                     extent, scale),
        supersample) ** (1.0 / args.gamma)
    print(f"  rasterize        {time.time()-t0:5.1f}s")

    lr.save_png(out("luminet_smooth.png"), brightness)

    # --- the 1979 look: inked stipple, then photographed as a negative ----
    if args.ink == "stipple":
        ink = lr.stipple(brightness, spacing=dot, density_gamma=args.density)
    else:
        ink = lr.halftone(brightness, cell=dot)
    print(f"  ink              {ink.mean()*100:5.1f}% coverage, {dot}px grain")
    lr.save_png(out("luminet_negative.png"), ink)          # white on black
    lr.save_png(out("luminet_as_inked.png"), ink, invert=True)  # black on white

    # --- Luminet's isoradial line drawing --------------------------------
    # Only draw isoradials that land inside the plate.
    r_drawn = min(args.r_outer, args.frame_radius or args.r_outer)
    radii = np.arange(args.r_inner, r_drawn + 1e-9,
                      max(2.0, (r_drawn - args.r_inner) / 12.0))
    curves = []
    for r in radii:
        for order, lw in ((0, 1.6), (1, 0.7)):
            X, Y = lp.isoradial(r, theta0, n_azimuth=1600, order=order)
            if order == 1:
                # Hide the parts of the ghost image the disk itself blocks.
                phi = np.linspace(0.0, 2.0 * np.pi, 1600)
                gamma = np.arccos(np.clip(np.sin(theta0) * np.cos(phi), -1, 1))
                P = lp.solve_periastron(np.full_like(phi, r),
                                        lp.sweep_angle(phi, theta0, order=1))
                hidden = lp.occulted_by_disk(P, gamma, 1, args.r_inner, args.r_outer)
                X, Y = np.where(hidden, np.nan, X), np.where(hidden, np.nan, Y)
            curves.append((X, Y, lw, 0.9))
    draw_curves(out("luminet_isoradials.png"), curves, extent,
                args.width, args.height)

    print("\nwrote:")
    for name in ("luminet_negative.png", "luminet_as_inked.png",
                 "luminet_smooth.png", "luminet_isoradials.png"):
        p = out(name)
        print(f"  {p}   {os.path.getsize(p)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
