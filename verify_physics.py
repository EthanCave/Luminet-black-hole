"""
Independent checks on the Luminet physics core.

Luminet's closed-form elliptic solution is compact but easy to get subtly
wrong, so every piece of it is checked here against something derived a
different way: direct numerical integration of the geodesic equation, known
Schwarzschild landmarks, and the weak-field deflection limit.
"""

import numpy as np
from scipy.integrate import solve_ivp

import luminet_physics as lp


def integrate_orbit(b, psi_max, n=20001):
    """Numerically integrate the exact null orbit equation u'' + u = 3u^2.

    Starts at infinity (u = 0) with du/dpsi = 1/b, and stops if the photon
    reaches the horizon.  Completely independent of the elliptic machinery.
    """
    def rhs(_psi, y):
        return [y[1], 3.0 * y[0] ** 2 - y[0]]

    def hit_horizon(_psi, y):
        return y[0] - 0.5  # u = 1/2  <->  r = 2
    hit_horizon.terminal = True

    sol = solve_ivp(rhs, (0.0, psi_max), [0.0, 1.0 / b], events=hit_horizon,
                    rtol=1e-11, atol=1e-14, dense_output=True,
                    t_eval=np.linspace(0.0, psi_max, n))
    return sol


def check_closed_form_against_integration():
    """The headline check: Luminet's sn^2 formula vs. brute-force integration."""
    print("closed-form orbit  vs.  numerical integration of u'' + u = 3u^2")
    worst = 0.0
    for P in [3.05, 3.5, 4.0, 6.0, 10.0, 20.0, 50.0]:
        b = float(lp.impact_parameter(P))
        # Sweep only up to periastron, where the numerical solution is cleanest.
        sol = integrate_orbit(b, psi_max=6.0)
        u_num = sol.y[0]
        psi = sol.t
        # Restrict to the inbound leg, before the turning point.
        turning = np.argmax(u_num)
        psi, u_num = psi[: turning + 1], u_num[: turning + 1]

        u_closed = lp.inverse_radius(P, psi)
        err = np.max(np.abs(u_num - u_closed))
        worst = max(worst, err)
        print(f"   P = {P:6.2f}   b = {b:8.4f}   "
              f"max |u_closed - u_numeric| = {err:.3e}")
    print(f"   worst case: {worst:.3e}")
    assert worst < 1e-7, "closed form disagrees with numerical integration"
    print("   OK\n")


def check_landmarks():
    """Known Schwarzschild values that fall out of the formulae."""
    print("Schwarzschild landmarks")

    b_crit = float(lp.impact_parameter(lp.R_PHOTON_SPHERE))
    print(f"   b(P -> 3M) = {b_crit:.6f}   expected 3*sqrt(3) = {3*np.sqrt(3):.6f}")
    assert abs(b_crit - 3 * np.sqrt(3)) < 1e-9

    # A photon launched exactly on the photon sphere spirals in forever.
    r_spiral = 1.0 / lp.inverse_radius(3.0 + 1e-12, 60.0)
    print(f"   r(P = 3M, psi = 60 rad) = {r_spiral:.6f}   expected -> 3")
    assert abs(r_spiral - 3.0) < 1e-4

    # Page-Thorne flux must vanish at the ISCO (zero-torque inner boundary).
    f_isco = float(lp.intrinsic_flux(lp.R_ISCO))
    print(f"   F(r = 6M) = {f_isco:.3e}   expected 0")
    assert abs(f_isco) < 1e-12

    # ...and fall off as r^-3 far from the hole (Newtonian thin-disk limit).
    # Convergence is only as fast as sqrt(6/r), the residue of the zero-torque
    # boundary condition at the ISCO, so this needs genuinely large radii.
    r = np.array([1e6, 1e8, 1e10])
    ratio = lp.intrinsic_flux(r) * r ** 3
    print("   F * r^3 -> 1 as r -> inf:  " +
          ",  ".join(f"r=1e{int(np.log10(ri))}: {ra:.6f}"
                     for ri, ra in zip(r, ratio)))
    assert np.all(np.diff(ratio) > 0), "should increase monotonically toward 1"
    assert abs(ratio[-1] - 1.0) < 1e-4
    print("   OK\n")


def check_disk_flux_against_integral():
    """The disk flux's closed form vs. the Page-Thorne integral it comes from.

    Worth its own check because the two obvious properties of this formula --
    that it vanishes at the ISCO and that it goes as r^-3 far out -- both hold
    for *any* coefficient on the logarithm, since the log's argument is 1 at
    r = 6 and tends to a constant at large r.  Only integrating

        int_{6}^{r} (E - Omega L) dL/dr' dr'

    numerically actually pins that coefficient down.
    """
    from scipy.integrate import quad
    print("disk flux vs. the Page-Thorne integral")

    def integrand(r):
        # E - Omega L = sqrt(1 - 3/r);  L = r/sqrt(r-3)  =>  dL/dr as below.
        return np.sqrt(1.0 - 3.0 / r) * (r - 6.0) / (2.0 * (r - 3.0) ** 1.5)

    worst = 0.0
    for r in [6.5, 8.0, 10.0, 15.0, 30.0, 100.0]:
        expected, _ = quad(integrand, 6.0, r, limit=200)
        # Undo the prefactor to recover the bracket the closed form builds.
        got = float(lp.intrinsic_flux(r)) * (r - 3.0) * r ** 2.5
        rel = abs(got - expected) / max(abs(expected), 1e-12)
        worst = max(worst, rel)
        print(f"   r = {r:6.1f}   integral {expected:12.8f}   "
              f"closed form {got:12.8f}   rel err {rel:.2e}")
    assert worst < 1e-8, "flux bracket disagrees with its defining integral"
    print("   OK\n")


def check_weak_field_deflection():
    """Total deflection of a distant ray must approach Einstein's 4M/b."""
    print("weak-field light deflection")
    for P in [200.0, 1000.0, 5000.0]:
        b = float(lp.impact_parameter(P))
        deflection = float(lp.deflection_angle(P))
        einstein = 4.0 / b
        # Schwarzschild expansion: 4M/b + 15 pi M^2/(4 b^2) + 128 M^3/(3 b^3).
        series = einstein + 15.0 * np.pi / (4.0 * b ** 2) + 128.0 / (3.0 * b ** 3)
        print(f"   b = {b:9.2f}   deflection = {deflection:.8e}   "
              f"4M/b = {einstein:.8e}   series = {series:.8e}   "
              f"resid {abs(deflection/series - 1):.2e}")
        assert abs(deflection / einstein - 1.0) < 0.02
        # What is left after three terms is the fourth-order tail, so the
        # residual must itself fall off like b^-3.
        assert abs(deflection / series - 1.0) < 200.0 / b ** 3
    print("   OK\n")


def check_flat_space_limit():
    """With the hole's mass switched off in effect, the disk image is an ellipse.

    Far from the hole, lensing is negligible, so the image of a circle of radius
    r should approach the classical foreshortened ellipse with semi-axes r and
    r*cos(theta0).
    """
    print("large-radius limit -> projected ellipse")
    theta0 = np.deg2rad(80.0)
    for r in [4e3, 4e4, 4e5, 4e6]:
        X, Y = lp.isoradial(r, theta0, n_azimuth=4001)
        semi_x, semi_y = np.nanmax(np.abs(X)), np.nanmax(np.abs(Y))
        err_x = abs(semi_x / r - 1.0)
        err_y = abs(semi_y / (r * np.cos(theta0)) - 1.0)
        print(f"   r = {r:9.0f}:  semi-axes ({semi_x:12.2f}, {semi_y:10.2f})"
              f"   expected ({r:11.2f}, {r*np.cos(theta0):9.2f})"
              f"   err ({err_x:.2e}, {err_y:.2e})")
        # Residual lensing dies off as 1/r, but at 80 deg the far edge is very
        # nearly grazing, which multiplies it by cot(gamma) ~ 130.
        assert err_x < 20.0 / r
        assert err_y < 200.0 / r
    print("   OK\n")


def check_branch_continuity():
    """The plunging and deflected branches must agree where they meet.

    At b = b_crit the periastron parametrization degenerates to P = 3, so
    Luminet's closed form and the plunging quadrature describe the same ray and
    must return the same sweep angle.
    """
    print("branch continuity at b = b_crit")
    worst = 0.0
    for r_e in [6.0, 10.0, 20.0, 30.0]:
        # Sweep to r_e along the grazing ray, from each side of the boundary.
        psi_quad = float(lp.sweep_angle_inbound(np.array(lp.B_CRITICAL),
                                                np.array(r_e)))
        # Closed form: find where the P -> 3 orbit reaches r_e.
        psi = np.linspace(0.0, psi_quad * 2.0, 2_000_001)
        u = lp.inverse_radius(3.0 + 1e-13, psi)
        psi_closed = psi[np.argmin(np.abs(u - 1.0 / r_e))]
        err = abs(psi_quad - psi_closed)
        worst = max(worst, err)
        print(f"   r_e = {r_e:5.1f}:  quadrature {psi_quad:.9f}   "
              f"closed form {psi_closed:.9f}   diff {err:.2e}")
    assert worst < 1e-5
    print("   OK\n")


def check_no_gaps():
    """Every point of the disk must now map somewhere on the sky."""
    print("image completeness")
    theta0 = np.deg2rad(80.0)
    for order in (0, 1):
        img = lp.image_of_disk(theta0, n_radii=120, n_azimuth=480, order=order)
        n_bad = int(np.isnan(img["X"]).sum())
        b = img["b"]
        print(f"   order {order}: unmapped samples {n_bad} / {img['X'].size}   "
              f"b in [{np.nanmin(b):.3f}, {np.nanmax(b):.3f}]")
        assert n_bad == 0, "disk still has holes"
    print("   OK\n")


def check_doppler_asymmetry():
    """The approaching side must be brighter -- the point of the whole image."""
    print("Doppler asymmetry")
    theta0 = np.deg2rad(80.0)
    img = lp.image_of_disk(theta0, n_radii=60, n_azimuth=240)
    left = np.nanmax(np.where(img["X"] < 0, img["flux"], np.nan))
    right = np.nanmax(np.where(img["X"] > 0, img["flux"], np.nan))
    print(f"   peak flux left (approaching)  = {left:.4e}")
    print(f"   peak flux right (receding)    = {right:.4e}")
    print(f"   contrast ratio = {left/right:.2f}x")
    assert left > right, "approaching side should be the bright one"
    print("   OK\n")


if __name__ == "__main__":
    check_closed_form_against_integration()
    check_landmarks()
    check_disk_flux_against_integral()
    check_weak_field_deflection()
    check_flat_space_limit()
    check_branch_continuity()
    check_no_gaps()
    check_doppler_asymmetry()
    print("all checks passed")
