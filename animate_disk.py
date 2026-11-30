"""
Animate the disk as orbiting fluid, in the style of the 1979 stipple.

    python3 animate_disk.py

The image of a steady axisymmetric disk does not change with time -- the bright
crescent, the shadow and the arcs all sit still.  What moves is the gas. So
every dot here is a fluid parcel on its own circular orbit, and what you watch
is Keplerian shear: the inner disk laps the outer many times over, and each
parcel brightens as it swings onto the approaching side and dims as it recedes.

The expensive part -- turning a disk position into a sky position -- depends
only on (r, phi) and not on time, so it is computed once on a grid and then
interpolated per frame.  That turns hundreds of millions of geodesic solves
into a table lookup.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy import ndimage

import luminet_physics as lp


# Time in these units is GM/c^3; one such unit is 4.926 microseconds per solar mass.
SECONDS_PER_M_PER_SOLAR_MASS = 4.9255e-6


def build_tables(theta0, r_inner, r_outer, n_radii, n_azimuth):
    """Precompute sky position, flux, occultation and the map's Jacobian.

    The Jacobian |d(X,Y)/d(r,phi)| is what keeps the picture honest.  Tracers
    are laid down evenly in the *disk*, but the disk-to-sky map stretches wildly
    -- the ghost image in particular squeezes a huge span of radii into a thin
    arc, piling dots up there.  Surface brightness must not care how the dots
    happen to bunch, so each dot's weight carries a factor of J, exactly
    cancelling the pile-up and leaving the observed flux behind.
    """
    tables = {}
    dlnr = np.log(r_outer / r_inner) / (n_radii - 1)
    dphi = 2.0 * np.pi / (n_azimuth - 1)

    for order in (0, 1):
        img = lp.image_of_disk(theta0, r_inner=r_inner, r_outer=r_outer,
                               n_radii=n_radii, n_azimuth=n_azimuth, order=order)
        r_col = img["r"]
        # Index-space derivatives, converted to d/dr and d/dphi.
        dXdi, dXdj = np.gradient(img["X"])
        dYdi, dYdj = np.gradient(img["Y"])
        dXdr, dXdp = dXdi / (r_col * dlnr), dXdj / dphi
        dYdr, dYdp = dYdi / (r_col * dlnr), dYdj / dphi
        img["jacobian"] = np.abs(dXdr * dYdp - dXdp * dYdr)
        tables[order] = img
    return tables


def sample_tracers(n_dots, r_inner, r_outer, rng):
    """Seed fluid parcels, one per unit of emitted light.

    Density in radius follows r * F(r), the luminosity radiated per unit radius,
    so dots collect where the disk actually shines instead of being wasted on
    the vast, cold outer regions.  Azimuth is uniform, as it must be for a
    steady disk.
    """
    grid = np.geomspace(r_inner, r_outer, 4000)
    weight = grid * lp.intrinsic_flux(grid)
    weight = np.nan_to_num(weight, nan=0.0, posinf=0.0, neginf=0.0)
    cdf = np.cumsum(weight)
    cdf /= cdf[-1]
    r = np.interp(rng.random(n_dots), cdf, grid)
    phi = rng.uniform(0.0, 2.0 * np.pi, n_dots)
    return r, phi


def lookup(table, r, phi, r_inner, r_outer, n_radii, n_azimuth):
    """Bilinear interpolation of the precomputed grid at arbitrary (r, phi)."""
    row = (np.log(r) - np.log(r_inner)) / (np.log(r_outer) - np.log(r_inner)) \
        * (n_radii - 1)
    col = (phi % (2.0 * np.pi)) / (2.0 * np.pi) * (n_azimuth - 1)
    coords = np.vstack([row, col])

    def grab(field):
        return ndimage.map_coordinates(field, coords, order=1, mode="nearest")

    return (grab(table["X"]), grab(table["Y"]), grab(table["flux"]),
            grab(table["blocked"].astype(float)), grab(table["jacobian"]))


def splat(buffer, x_px, y_px, weight, radius=1.6):
    """Accumulate dots into the frame as small round marks.

    Each parcel is drawn as a soft disc rather than a single sample, so an
    individual dot is big enough to follow with the eye from frame to frame --
    the whole point of the animation.  The kernel is normalized, so making dots
    larger spreads a parcel's light without changing how much it contributes.
    """
    h, w = buffer.shape
    reach = int(np.ceil(radius))
    x0 = np.round(x_px).astype(np.int64)
    y0 = np.round(y_px).astype(np.int64)
    dx0 = x_px - x0
    dy0 = y_px - y0

    flat = buffer.ravel()
    offsets = [(i, j) for i in range(-reach, reach + 1)
               for j in range(-reach, reach + 1)]
    kernels = []
    for i, j in offsets:
        d = np.hypot(i - dx0, j - dy0)
        kernels.append(np.clip(1.0 - d / radius, 0.0, None))
    norm = np.sum(kernels, axis=0)
    norm[norm <= 0] = 1.0

    for (i, j), kern in zip(offsets, kernels):
        xi, yi = x0 + j, y0 + i
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h) & (kern > 0)
        if not ok.any():
            continue
        idx = yi[ok] * w + xi[ok]
        flat += np.bincount(idx, weights=(weight * kern / norm)[ok],
                            minlength=flat.size)
    return buffer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inclination", type=float, default=80.0)
    ap.add_argument("--r-inner", type=float, default=lp.R_ISCO)
    ap.add_argument("--r-outer", type=float, default=200.0)
    ap.add_argument("--frame-radius", type=float, default=34.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--dots", type=int, default=260_000)
    ap.add_argument("--dot-radius", type=float, default=1.7,
                    help="radius in pixels of each parcel's mark (default 1.7)")
    ap.add_argument("--orbits-at-peak", type=float, default=1.0,
                    help="how many orbits the brightest ring completes over the "
                         "clip; this sets the whole time scale (default 1)")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--percentile", type=float, default=99.0)
    ap.add_argument("--crf", type=int, default=20,
                    help="H.264 quality; grain is expensive to encode, so this "
                         "trades file size against dot crispness (default 20)")
    ap.add_argument("--out", default="output_anim/luminet_orbit.mp4")
    args = ap.parse_args()

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    theta0 = np.deg2rad(args.inclination)
    n_radii, n_azimuth = 500, 2400
    rng = np.random.default_rng(7)

    # --- the time scale ---------------------------------------------------
    grid = np.geomspace(args.r_inner, args.r_outer, 20000)
    r_peak = float(grid[np.nanargmax(lp.intrinsic_flux(grid))])
    period_peak = 2.0 * np.pi * r_peak ** 1.5          # in GM/c^3
    total_M = args.orbits_at_peak * period_peak
    per_second = total_M / args.seconds

    print(f"brightest ring at r = {r_peak:.2f} M, orbital period "
          f"{period_peak:.1f} GM/c^3")
    print(f"clip spans {total_M:.1f} GM/c^3 over {args.seconds:g} s "
          f"=> {per_second:.1f} GM/c^3 per second")
    for name, r in (("ISCO", args.r_inner), ("brightest ring", r_peak),
                    ("r = 20 M", 20.0), ("r = 30 M", 30.0), ("r = 100 M", 100.0)):
        print(f"   {name:16s} completes {total_M / (2*np.pi*r**1.5):5.2f} orbits")

    t0 = time.time()
    tables = build_tables(theta0, args.r_inner, args.r_outer, n_radii, n_azimuth)
    print(f"lookup tables built in {time.time()-t0:.0f}s")

    r, phi0 = sample_tracers(args.dots, args.r_inner, args.r_outer, rng)
    omega = r ** -1.5                                   # rad per GM/c^3

    # Radial density the tracers were drawn from, needed to undo the sampling
    # bias so that what is drawn is surface brightness rather than dot density.
    grid = np.geomspace(args.r_inner, args.r_outer, 4000)
    wgrid = np.nan_to_num(grid * lp.intrinsic_flux(grid), nan=0.0, posinf=0.0)
    pdf_r = np.interp(r, grid, wgrid / np.trapezoid(wgrid, grid))
    inv_density = 1.0 / np.maximum(pdf_r, 1e-30)

    half_x = args.frame_radius
    half_y = half_x * args.height / args.width
    px_per_M = args.width / (2.0 * half_x)

    n_frames = int(round(args.seconds * args.fps))

    def render_frame(k):
        t_M = total_M * k / n_frames
        phi = phi0 + omega * t_M
        buf = np.zeros((args.height, args.width), dtype=np.float64)
        for order in (0, 1):
            X, Y, flux, blocked, jac = lookup(tables[order], r, phi,
                                              args.r_inner, args.r_outer,
                                              n_radii, n_azimuth)
            # surface brightness = flux; dot pile-up cancelled by J / density
            weight = flux * jac * inv_density
            visible = (blocked < 0.5) & np.isfinite(X) & np.isfinite(Y) \
                & np.isfinite(weight)
            x_px = (X + half_x) * px_per_M
            y_px = (half_y - Y) * px_per_M
            inside = visible & (x_px > 0) & (x_px < args.width - 1) \
                & (y_px > 0) & (y_px < args.height - 1)
            splat(buf, x_px[inside], y_px[inside], weight[inside],
                  radius=args.dot_radius)
        return buf

    # One exposure for the whole clip, from a sparse pre-pass, so the
    # brightness does not pump frame to frame.  Frames are streamed to the
    # encoder rather than kept -- holding 150 of them at HD is gigabytes.
    t0 = time.time()
    lit = []
    for k in range(0, n_frames, max(1, n_frames // 6)):
        buf = render_frame(k)
        lit.append(buf[buf > 0].ravel())
    probe = np.concatenate(lit)
    scale = float(np.percentile(probe, args.percentile))
    del probe, lit
    print(f"exposure: {args.percentile} percentile = {scale:.3e} "
          f"({time.time()-t0:.0f}s pre-pass)")

    import imageio.v2 as imageio
    writer = imageio.get_writer(
        args.out, fps=args.fps, codec="libx264", macro_block_size=1,
        output_params=["-crf", str(args.crf), "-preset", "slow"])
    t0 = time.time()
    for k in range(n_frames):
        v = np.clip(render_frame(k) / scale, 0.0, 1.0) ** (1.0 / args.gamma)
        writer.append_data((v * 255).astype(np.uint8))
        if (k + 1) % 30 == 0:
            print(f"  frame {k+1}/{n_frames}  ({time.time()-t0:.0f}s)")
    writer.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
