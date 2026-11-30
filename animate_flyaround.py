"""
Orbiting gas seen from a camera that rises out of the disk plane.

    python3 animate_flyaround.py

Two motions at once: every dot is a fluid parcel on its own Keplerian orbit, as
in animate_disk.py, while the observer swings from nearly edge-on up towards
face-on and back.  Edge-on gives the 1979 picture -- a thin band with the far
side lensed over the top.  Face-on gives a plain bright ring.  The whole family
in between is what the camera move sweeps through.

Orbiting the hole in *azimuth* would show nothing: the disk is axisymmetric, so
sliding the camera around the spin axis leaves the picture identical.
Inclination is the only camera angle that changes what you see.

The trick that makes a moving camera affordable: the costly part of the physics,
solving a null geodesic for its impact parameter b(r, psi), depends only on the
emission radius and the angle the photon sweeps -- *not* on where the observer
sits.  Inclination enters afterwards, through cheap closed-form projection.  So
one table, built once, serves every frame at every viewing angle.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
from scipy import ndimage

import luminet_physics as lp
from animate_disk import splat, sample_tracers


def build_sweep_table(r_inner, r_outer, n_radii, n_psi, psi_pad=0.05):
    """Tabulate impact parameter and periastron over (log r, sweep angle).

    Independent of inclination, which is the whole point -- see the module
    docstring.
    """
    r = np.geomspace(r_inner, r_outer, n_radii)[:, None]
    psi = np.linspace(psi_pad, 2.0 * np.pi - psi_pad, n_psi)[None, :]
    rr = np.broadcast_to(r, (n_radii, n_psi))
    pp = np.broadcast_to(psi, (n_radii, n_psi))

    b = lp.solve_impact_parameter(rr, pp)
    # Periastron exists only for the deflected branch; NaN elsewhere, which is
    # fine because only the higher-order images ever need it.
    P = lp.solve_periastron(rr, pp)
    return {"b": b, "P": P, "psi_lo": psi_pad,
            "psi_hi": 2.0 * np.pi - psi_pad, "n_psi": n_psi,
            "r_inner": r_inner, "r_outer": r_outer, "n_radii": n_radii}


def _interp(table, field, r, psi):
    t = table
    row = (np.log(r) - np.log(t["r_inner"])) \
        / (np.log(t["r_outer"]) - np.log(t["r_inner"])) * (t["n_radii"] - 1)
    col = (psi - t["psi_lo"]) / (t["psi_hi"] - t["psi_lo"]) * (t["n_psi"] - 1)
    return ndimage.map_coordinates(t[field], np.vstack([row, col]),
                                   order=1, mode="nearest")


def project(table, r, phi, theta0, order, r_inner, r_outer, want_block=True):
    """Map disk parcels to the sky for an observer at polar angle theta0."""
    cos_gamma = np.sin(theta0) * np.cos(phi)
    gamma = np.arccos(np.clip(cos_gamma, -1.0, 1.0))
    psi = gamma if order == 0 else 2.0 * np.pi - gamma
    psi = np.clip(psi, table["psi_lo"], table["psi_hi"])

    b = _interp(table, "b", r, psi)
    X, Y = lp.sky_coordinates(b, phi, theta0, order=order)
    flux = lp.intrinsic_flux(r) / lp.redshift_factor(r, X, theta0) ** 4

    blocked = np.zeros(np.shape(r), dtype=bool)
    if order > 0 and want_block:
        P = _interp(table, "P", r, psi)
        with np.errstate(invalid="ignore", divide="ignore"):
            r_cross = 1.0 / lp.inverse_radius(P, np.pi - gamma)
            blocked = np.isfinite(r_cross) & (r_cross >= r_inner) \
                & (r_cross <= r_outer)
            blocked |= ~np.isfinite(P)
    return X, Y, flux, blocked


def jacobian_field(table, theta0, order, r_inner, r_outer, n_r=220, n_p=440):
    """|d(X,Y)/d(r,phi)| on a grid, for the current inclination.

    Recomputed each frame because the projection changes with the camera, but
    on a coarse grid rather than per parcel -- it is a smooth field and the
    dots interpolate into it.
    """
    r = np.geomspace(r_inner, r_outer, n_r)
    phi = np.linspace(0.0, 2.0 * np.pi, n_p)
    R, PH = np.meshgrid(r, phi, indexing="ij")
    X, Y, _, _ = project(table, R.ravel(), PH.ravel(), theta0, order,
                         r_inner, r_outer, want_block=False)
    X = X.reshape(R.shape)
    Y = Y.reshape(R.shape)

    dlnr = np.log(r_outer / r_inner) / (n_r - 1)
    dphi = 2.0 * np.pi / (n_p - 1)
    dXdi, dXdj = np.gradient(X)
    dYdi, dYdj = np.gradient(Y)
    dXdr, dXdp = dXdi / (R * dlnr), dXdj / dphi
    dYdr, dYdp = dYdi / (R * dlnr), dYdj / dphi
    return np.abs(dXdr * dYdp - dXdp * dYdr)


def sample_jacobian(field, r, phi, r_inner, r_outer):
    n_r, n_p = field.shape
    row = (np.log(r) - np.log(r_inner)) / (np.log(r_outer) - np.log(r_inner)) \
        * (n_r - 1)
    col = (phi % (2.0 * np.pi)) / (2.0 * np.pi) * (n_p - 1)
    return ndimage.map_coordinates(field, np.vstack([row, col]), order=1,
                                   mode="nearest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--incl-max", type=float, default=84.0,
                    help="most edge-on point of the camera move, degrees")
    ap.add_argument("--incl-min", type=float, default=18.0,
                    help="most face-on point of the camera move, degrees")
    ap.add_argument("--r-inner", type=float, default=lp.R_ISCO)
    ap.add_argument("--r-outer", type=float, default=200.0)
    ap.add_argument("--frame-radius", type=float, default=34.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--dots", type=int, default=260_000)
    ap.add_argument("--dot-radius", type=float, default=1.7)
    ap.add_argument("--M-per-second", type=float, default=37.1,
                    help="orbital time scale, GM/c^3 per second of video "
                         "(default 37.1, same as the 5 s clip)")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--percentile", type=float, default=99.0)
    ap.add_argument("--crf", type=int, default=30,
                    help="H.264 quality; the grain is expensive, so this "
                         "matters a lot for file size (default 30)")
    ap.add_argument("--out", default="output_anim/luminet_flyaround.mp4")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rng = np.random.default_rng(11)
    n_frames = int(round(args.seconds * args.fps))
    total_M = args.M_per_second * args.seconds

    grid = np.geomspace(args.r_inner, args.r_outer, 20000)
    r_peak = float(grid[np.nanargmax(lp.intrinsic_flux(grid))])
    print(f"camera: {args.incl_max}deg (edge-on) -> {args.incl_min}deg "
          f"(face-on) -> back, over {args.seconds:g} s")
    print(f"gas: {args.M_per_second:g} GM/c^3 per second, "
          f"{total_M:.0f} GM/c^3 total")
    for name, rr in (("ISCO", args.r_inner), ("brightest ring", r_peak),
                     ("r = 30 M", 30.0)):
        print(f"   {name:16s} makes {total_M/(2*np.pi*rr**1.5):5.1f} orbits")

    t0 = time.time()
    table = build_sweep_table(args.r_inner, args.r_outer, 400, 2000)
    print(f"sweep table built in {time.time()-t0:.0f}s "
          f"(serves every camera angle)")

    r, phi0 = sample_tracers(args.dots, args.r_inner, args.r_outer, rng)
    omega = r ** -1.5

    wgrid = np.nan_to_num(grid * lp.intrinsic_flux(grid), nan=0.0, posinf=0.0)
    pdf_r = np.interp(r, grid, wgrid / np.trapezoid(wgrid, grid))
    inv_density = 1.0 / np.maximum(pdf_r, 1e-30)

    half_x = args.frame_radius
    half_y = half_x * args.height / args.width
    px_per_M = args.width / (2.0 * half_x)

    mid = 0.5 * (args.incl_max + args.incl_min)
    amp = 0.5 * (args.incl_max - args.incl_min)

    def inclination(k):
        """Cosine ease, so the move starts and ends at rest and loops."""
        return np.deg2rad(mid + amp * np.cos(2.0 * np.pi * k / n_frames))

    def render_frame(k):
        theta0 = inclination(k)
        phi = phi0 + omega * (total_M * k / n_frames)
        buf = np.zeros((args.height, args.width), dtype=np.float64)
        for order in (0, 1):
            jac_grid = jacobian_field(table, theta0, order,
                                      args.r_inner, args.r_outer)
            X, Y, flux, blocked = project(table, r, phi, theta0, order,
                                          args.r_inner, args.r_outer)
            jac = sample_jacobian(jac_grid, r, phi, args.r_inner, args.r_outer)
            weight = flux * jac * inv_density
            ok = (~blocked) & np.isfinite(X) & np.isfinite(Y) \
                & np.isfinite(weight)
            x_px = (X + half_x) * px_per_M
            y_px = (half_y - Y) * px_per_M
            ok &= (x_px > 0) & (x_px < args.width - 1) \
                & (y_px > 0) & (y_px < args.height - 1)
            splat(buf, x_px[ok], y_px[ok], weight[ok], radius=args.dot_radius)
        return buf

    # The disk is far brighter edge-on than face-on -- beaming plus the fact
    # that a thin disk seen flat covers less sky.  A single fixed exposure
    # would crush the face-on half of the move, so the exposure is measured on
    # a sparse pre-pass and then smoothed hard in time: it tracks the camera
    # but cannot pump frame to frame.
    t0 = time.time()
    probe_at = np.arange(0, n_frames, max(1, n_frames // 24))
    probe = []
    for k in probe_at:
        buf = render_frame(k)
        probe.append(np.percentile(buf[buf > 0], args.percentile))
    probe = np.array(probe)
    scales = np.interp(np.arange(n_frames), probe_at, probe,
                       left=probe[0], right=probe[-1])
    scales = ndimage.gaussian_filter1d(scales, n_frames / 40.0, mode="nearest")
    print(f"exposure pre-pass {time.time()-t0:.0f}s; "
          f"scale varies {scales.min():.2e} to {scales.max():.2e}")

    import imageio.v2 as imageio
    writer = imageio.get_writer(
        args.out, fps=args.fps, codec="libx264", macro_block_size=1,
        output_params=["-crf", str(args.crf), "-preset", "slow"])
    t0 = time.time()
    for k in range(n_frames):
        v = np.clip(render_frame(k) / scales[k], 0.0, 1.0) ** (1.0 / args.gamma)
        writer.append_data((v * 255).astype(np.uint8))
        if (k + 1) % 60 == 0:
            done = (k + 1) / n_frames
            print(f"  frame {k+1}/{n_frames}  ({time.time()-t0:.0f}s, "
                  f"~{(time.time()-t0)*(1/done-1):.0f}s left)")
    writer.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
