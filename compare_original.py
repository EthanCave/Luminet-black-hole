"""
Register this reproduction against a scan of Luminet's 1979 original and
report where they differ.

    python3 compare_original.py path/to/original.jpg

The scan and the render disagree about tone for reasons that have nothing to do
with the physics -- film response, scanner, JPEG, the age of the paper.  So the
render is histogram-matched to the scan before anything is compared, which
removes the tone difference entirely and leaves geometry: is the shadow the
right size, is it in the right place, is the disk the right shape, is the bright
core on the right side and the right distance out.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from scipy import ndimage

import luminet_physics as lp
import luminet_render as lr


# ---------------------------------------------------------------------------

def load_scan(path, border_frac=0.02):
    """Load a scan as a greyscale float image, trimming the plate edge."""
    import matplotlib.image as mpimg

    img = mpimg.imread(path).astype(np.float64)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    if img.max() > 1.0:
        img /= 255.0

    h, w = img.shape
    by, bx = int(h * border_frac), int(w * border_frac)
    return img[by:h - by, bx:w - bx]


def model_field(theta0, r_outer, half_x=44.0, half_y=24.0, n=1400,
                secondary=True):
    """Render the model's brightness on a fixed sky grid, in units of M.

    Returned in the same orientation as an image: row 0 is the top, which is
    +Y on the sky.
    """
    direct = lp.image_of_disk(theta0, n_radii=420, n_azimuth=2000,
                              order=0, r_outer=r_outer)
    layers = [direct]
    if secondary:
        ghost = lp.image_of_disk(theta0, n_radii=420, n_azimuth=2000,
                                 order=1, r_outer=r_outer)
        layers = [ghost, direct]

    aspect = half_x / half_y
    height = int(n / aspect)
    extent = (-half_x, half_x, -half_y, half_y)
    scale = lr.reference_scale(layers, 99.5)
    # Linear flux; histogram matching sets the curve later.
    field = lr.rasterize(layers, n, height, extent, scale)
    return field, extent


def sample_model(field, extent, shape, px_per_M, cx, cy):
    """Resample the model onto an image grid with the given scale and centre.

    ``cx``/``cy`` are the pixel coordinates of the black hole's centre in the
    target image; ``px_per_M`` is how many pixels one gravitational radius spans.
    """
    h, w = shape
    x0, x1, y0, y1 = extent
    fh, fw = field.shape

    yy, xx = np.mgrid[0:h, 0:w]
    # Target pixel -> sky coordinates in M
    sky_x = (xx - cx) / px_per_M
    sky_y = -(yy - cy) / px_per_M          # image rows run downward

    # Sky coordinates -> model field pixel indices
    col = (sky_x - x0) / (x1 - x0) * (fw - 1)
    row = (y1 - sky_y) / (y1 - y0) * (fh - 1)

    return ndimage.map_coordinates(field, [row, col], order=1, mode="constant")


def match_histogram(src, ref):
    """Remap src's values so its histogram matches ref's, killing tone bias."""
    src_flat, ref_flat = src.ravel(), ref.ravel()
    order = np.argsort(src_flat)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(src_flat.size)
    quantiles = ranks / max(src_flat.size - 1, 1)
    return np.interp(quantiles, np.linspace(0, 1, ref_flat.size),
                     np.sort(ref_flat)).reshape(src.shape)


def register(scan, field, extent, work_width=190, blur=1.5):
    """Find the scale and centre that best line the model up with the scan.

    The search runs on a downsampled copy and scores with plain normalized
    correlation rather than a full histogram match -- an argsort per trial would
    make the sweep hopelessly slow, and correlation on standardized images is
    already invariant to the brightness and contrast offsets we do not care
    about here.  Histogram matching is applied once, at the end, for the
    pictures and the numbers.
    """
    h, w = scan.shape
    factor = max(1, int(round(w / work_width)))
    small = ndimage.zoom(scan, 1.0 / factor, order=1)
    target = ndimage.gaussian_filter(small, blur)
    target = (target - target.mean()) / (target.std() + 1e-12)
    sh, sw = small.shape

    def score(px_per_M, cx, cy):
        model = sample_model(field, extent, small.shape,
                             px_per_M / factor, cx / factor, cy / factor)
        model = ndimage.gaussian_filter(model, blur)
        model = (model - model.mean()) / (model.std() + 1e-12)
        return float(np.mean(model * target))       # maximize

    best = None
    grid = dict(px_per_M=np.linspace(w / 90.0, w / 26.0, 26),
                cx=np.linspace(0.35 * w, 0.75 * w, 17),
                cy=np.linspace(0.30 * h, 0.80 * h, 17))
    for _ in range(3):
        for s in grid["px_per_M"]:
            for x in grid["cx"]:
                for y in grid["cy"]:
                    v = score(s, x, y)
                    if best is None or v > best[0]:
                        best = (v, s, x, y)
        _, s, x, y = best
        ds = grid["px_per_M"][1] - grid["px_per_M"][0]
        dx = grid["cx"][1] - grid["cx"][0]
        dy = grid["cy"][1] - grid["cy"][0]
        grid = dict(px_per_M=np.linspace(s - ds, s + ds, 9),
                    cx=np.linspace(x - dx, x + dx, 9),
                    cy=np.linspace(y - dy, y + dy, 9))
    return best  # (correlation, px_per_M, cx, cy)


# ---------------------------------------------------------------------------

def brightest_point(image, blur=3.0):
    sm = ndimage.gaussian_filter(image, blur)
    return np.unravel_index(np.argmax(sm), sm.shape)   # (row, col)


def shadow_metrics(image, cx, cy, px_per_M, blur=2.0):
    """Measure the dark region: how far the shadow edge sits from centre."""
    sm = ndimage.gaussian_filter(image, blur)
    lo, hi = np.percentile(sm, [2, 98])
    dark = sm < lo + 0.28 * (hi - lo)

    # Walk outward from the centre along a few directions to the first light.
    out = {}
    for name, (dy, dx) in {"up": (-1, 0), "down": (1, 0),
                           "left": (0, -1), "right": (0, 1)}.items():
        r = 0.0
        while True:
            y, x = int(round(cy + dy * r)), int(round(cx + dx * r))
            if not (0 <= y < image.shape[0] and 0 <= x < image.shape[1]):
                break
            if not dark[y, x] and r > 2:
                break
            r += 0.5
        out[name] = r / px_per_M
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", help="image file of the 1979 original")
    ap.add_argument("--inclination", type=float, default=80.0)
    ap.add_argument("--r-outer", type=float, default=100.0)
    ap.add_argument("--outdir", default="output")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    out = lambda n: os.path.join(args.outdir, n)

    scan = load_scan(args.scan)
    print(f"scan: {scan.shape[1]}x{scan.shape[0]}")

    theta0 = np.deg2rad(args.inclination)
    field, extent = model_field(theta0, args.r_outer)

    corr, px_per_M, cx, cy = register(scan, field, extent)
    print(f"\nbest fit: {px_per_M:.3f} px per M, centre at "
          f"({cx:.1f}, {cy:.1f}) px,  correlation {corr:.4f}")
    print(f"  => the scan shows the disk out to "
          f"{scan.shape[1]/2/px_per_M:.1f} M at the frame edge")

    model = sample_model(field, extent, scan.shape, px_per_M, cx, cy)
    model_matched = match_histogram(ndimage.gaussian_filter(model, 2.0),
                                    ndimage.gaussian_filter(scan, 2.0))
    target = ndimage.gaussian_filter(scan, 2.0)

    # --- geometry comparison ---------------------------------------------
    print("\nshadow edge distance from centre (units of M):")
    s_scan = shadow_metrics(target, cx, cy, px_per_M)
    s_model = shadow_metrics(model_matched, cx, cy, px_per_M)
    for k in ("up", "down", "left", "right"):
        print(f"   {k:6s}  scan {s_scan[k]:6.2f}   model {s_model[k]:6.2f}   "
              f"diff {s_model[k]-s_scan[k]:+6.2f}")

    print("\nbrightest point, relative to the hole (units of M):")
    for name, img in (("scan", target), ("model", model_matched)):
        r, c = brightest_point(img)
        print(f"   {name:6s}  X {(c-cx)/px_per_M:+6.2f}   Y {-(r-cy)/px_per_M:+6.2f}")

    # --- left/right asymmetry --------------------------------------------
    print("\nDoppler asymmetry (mean brightness, left half vs right half):")
    for name, img in (("scan", target), ("model", model_matched)):
        left = img[:, :int(cx)].mean()
        right = img[:, int(cx):].mean()
        print(f"   {name:6s}  left {left:.4f}   right {right:.4f}   "
              f"ratio {left/right:.3f}")

    # --- pictures ---------------------------------------------------------
    lr.save_png(out("compare_model_registered.png"), model_matched)
    lr.save_png(out("compare_scan.png"), target)

    diff = model_matched - target
    d = 0.5 + diff / (2 * max(abs(diff).max(), 1e-9))
    lr.save_png(out("compare_difference.png"), d)

    # Red = original, cyan = model: grey where they agree, coloured where not.
    import matplotlib.image
    rgb = np.zeros(scan.shape + (3,))
    rgb[..., 0] = target
    rgb[..., 1] = model_matched
    rgb[..., 2] = model_matched
    matplotlib.image.imsave(out("compare_overlay.png"), np.clip(rgb, 0, 1))

    # Profiles through the hole.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    row = int(cy)
    axes[0].plot((np.arange(scan.shape[1]) - cx) / px_per_M, target[row],
                 label="original", lw=1.4)
    axes[0].plot((np.arange(scan.shape[1]) - cx) / px_per_M, model_matched[row],
                 label="this render", lw=1.4)
    axes[0].set_xlabel("X through the hole  (M)")
    axes[0].set_ylabel("brightness")
    axes[0].legend()
    col = int(cx)
    axes[1].plot((cy - np.arange(scan.shape[0])) / px_per_M, target[:, col],
                 label="original", lw=1.4)
    axes[1].plot((cy - np.arange(scan.shape[0])) / px_per_M,
                 model_matched[:, col], label="this render", lw=1.4)
    axes[1].set_xlabel("Y through the hole  (M)")
    axes[1].set_ylabel("brightness")
    axes[1].legend()
    fig.savefig(out("compare_profiles.png"), dpi=140)

    print(f"\nwrote comparison images to {args.outdir}/")


if __name__ == "__main__":
    main()
