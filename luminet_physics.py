"""
Luminet (1979) black hole imaging -- physics core.

Reproduces the computation from

    J.-P. Luminet, "Image of a spherical black hole with thin accretion disk",
    Astronomy & Astrophysics 75, 228-235 (1979)

using Luminet's own formulation: photon orbits around a Schwarzschild black
hole solved in closed form with Jacobi elliptic functions, parametrized by the
orbit's periastron P rather than by the impact parameter b.

Geometric units throughout: G = c = 1 and the black hole mass M = 1, so every
length is in units of M and the Schwarzschild radius is r_s = 2.

Geometry / conventions
----------------------
The disk lies in the equatorial plane z = 0.  The observer sits at infinity in
the direction

    n = (sin(theta0), 0, cos(theta0)),

so theta0 is the polar angle: theta0 = 90 deg is edge-on, and Luminet's famous
figure uses theta0 = 80 deg (the observer 10 deg above the disk plane).

A disk element at radius r and azimuth phi sits at p = (cos(phi), sin(phi), 0).
Sky coordinates (X, Y) are measured in the plane normal to n, with

    e_X = (0, 1, 0)                          -- "horizontal", X to the right
    e_Y = (-cos(theta0), 0, sin(theta0))     -- projection of the spin axis

so that e_X x e_Y = n.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ellipj, ellipk, ellipkinc

# Schwarzschild landmarks, in units of M.
R_HORIZON = 2.0                 # event horizon
R_PHOTON_SPHERE = 3.0           # unstable circular photon orbit
R_ISCO = 6.0                    # innermost stable circular orbit (disk edge)
B_CRITICAL = 3.0 * np.sqrt(3.0)  # critical impact parameter, ~5.196 M


# ---------------------------------------------------------------------------
# Photon orbits: Luminet's closed-form solution
# ---------------------------------------------------------------------------

def impact_parameter(P):
    """Impact parameter b of the null geodesic whose periastron is P.

    From the orbit equation (du/dpsi)^2 = 1/b^2 - u^2 + 2u^3 (with M = 1),
    the turning point u = 1/P gives b^2 = P^3 / (P - 2).
    """
    P = np.asarray(P, dtype=float)
    return P ** 1.5 / np.sqrt(P - 2.0)


def _elliptic_parameters(P):
    """Luminet's Q, modulus and zeta_infinity for a photon orbit of periastron P.

    Returns (Q, m, zeta_inf) where m = k^2 is the *parameter* in SciPy's
    convention (SciPy takes m, not the modulus k).
    """
    Q = np.sqrt((P - 2.0) * (P + 6.0))
    m = (Q - P + 6.0) / (2.0 * Q)
    sin2_zeta_inf = (Q - P + 2.0) / (Q - P + 6.0)
    zeta_inf = np.arcsin(np.sqrt(np.clip(sin2_zeta_inf, 0.0, 1.0)))
    return Q, m, zeta_inf


def inverse_radius(P, psi):
    """u = 1/r along the photon orbit of periastron P, at sweep angle psi.

    psi is the angle swept by the photon's position vector, measured from the
    asymptotic direction at infinity, so psi = 0 corresponds to r = infinity.
    This is Luminet's equation for the orbit,

        1/r = -(Q - P + 2M)/(4MP)
              + (Q - P + 6M)/(4MP) * sn^2( psi/2 * sqrt(Q/P) + F(zeta_inf, k), k )

    with M = 1.  It is exact -- no series expansion, no weak-field
    approximation -- and covers both the inbound leg and the outbound leg past
    periastron, so it also describes photons that wind around the hole.
    """
    P = np.asarray(P, dtype=float)
    psi = np.asarray(psi, dtype=float)

    Q, m, zeta_inf = _elliptic_parameters(P)
    F_inf = ellipkinc(zeta_inf, m)
    argument = 0.5 * psi * np.sqrt(Q / P) + F_inf
    sn, _cn, _dn, _ph = ellipj(argument, m)

    return -(Q - P + 2.0) / (4.0 * P) + ((Q - P + 6.0) / (4.0 * P)) * sn ** 2


def sweep_to_periastron(P):
    """Sweep angle at which an orbit of periastron P reaches its turning point.

    The turning point is where sn^2 first equals 1, i.e. where the elliptic
    argument reaches the complete integral K(m), so this is exact:

        psi_peri = 2 (K(m) - F(zeta_inf, m)) / sqrt(Q/P).

    The total deflection of a ray that comes in from infinity and escapes is
    then 2 psi_peri - pi.
    """
    Q, m, zeta_inf = _elliptic_parameters(P)
    return 2.0 * (ellipk(m) - ellipkinc(zeta_inf, m)) / np.sqrt(Q / P)


def deflection_angle(P):
    """Total light bending for a ray from infinity with periastron P."""
    return 2.0 * sweep_to_periastron(P) - np.pi


def solve_periastron(r_emit, psi, iterations=60):
    """Invert the orbit equation: find the periastron P reaching r_emit at psi.

    For a fixed sweep angle psi, r(P, psi) increases monotonically with P, so a
    plain bisection on P in (3, r_emit] is both safe and trivially vectorized --
    which matters, because a full image needs hundreds of thousands of these.

    Returns NaN where no photon from infinity connects the observer to that
    point (which happens only right at the grazing near edge of the disk).
    """
    r_emit, psi = np.broadcast_arrays(
        np.asarray(r_emit, dtype=float), np.asarray(psi, dtype=float)
    )
    u_target = 1.0 / r_emit

    # P must exceed the photon sphere for the ray to come in from infinity and
    # escape again; it cannot exceed r_emit, since the periastron of a ray that
    # reaches r_emit is always inside it.
    lo = np.full(r_emit.shape, R_PHOTON_SPHERE + 1e-10)
    hi = r_emit.astype(float).copy()

    with np.errstate(invalid="ignore", divide="ignore"):
        # g(P) = u(P, psi) - u_target is decreasing in P.  A root exists only if
        # it is positive at the photon sphere and negative at r_emit.
        reachable = (inverse_radius(lo, psi) - u_target) > 0.0

        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            deeper = (inverse_radius(mid, psi) - u_target) > 0.0
            lo = np.where(deeper, mid, lo)
            hi = np.where(deeper, hi, mid)

    P = 0.5 * (lo + hi)
    return np.where(reachable, P, np.nan)


# Fixed-order Gauss-Legendre nodes for the plunging branch below.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def sweep_angle_inbound(b, r_emit):
    """Sweep angle from infinity down to r_emit for a ray of impact parameter b.

    Used for the *plunging* rays, b < b_crit = 3 sqrt(3), which have no turning
    point outside the horizon and so fall outside Luminet's periastron
    parametrization.  Physically these are the photons from the near rim of the
    disk: they leave the disk already heading outward and never go near the
    hole, which is exactly why the front of the disk is seen crossing in front
    of the shadow.

    With no turning point, the integrand of

        psi = int_0^{1/r_emit} du / sqrt(1/b^2 - u^2 + 2u^3)

    never vanishes -- and since the disk starts at the ISCO, u stays below 1/6,
    far from the near-double root at u = 1/3 that would stiffen the integral.
    So fixed-order Gauss-Legendre is accurate to roundoff here.
    """
    b = np.asarray(b, dtype=float)
    u_e = 1.0 / np.asarray(r_emit, dtype=float)
    u = 0.5 * u_e[..., None] * (_GL_NODES + 1.0)
    f = 1.0 / b[..., None] ** 2 - u ** 2 + 2.0 * u ** 3
    return 0.5 * u_e * np.sum(_GL_WEIGHTS / np.sqrt(f), axis=-1)


def solve_impact_parameter(r_emit, psi, iterations=60):
    """Impact parameter b of the photon linking a disk point to the observer.

    Covers both families of ray with the appropriate exact treatment:

    * b > b_crit -- the ray comes in from infinity, rounds a periastron P > 3
      and escapes.  Solved with Luminet's closed-form elliptic orbit.
    * b < b_crit -- the ray would plunge; it reaches the disk on the way in.
      Solved from the non-singular sweep integral above.

    The two branches meet continuously at b = b_crit, where P -> 3.
    """
    r_emit, psi = np.broadcast_arrays(
        np.asarray(r_emit, dtype=float), np.asarray(psi, dtype=float)
    )

    b = np.empty(r_emit.shape, dtype=float)

    with np.errstate(invalid="ignore", divide="ignore"):
        # A ray grazing the photon sphere sweeps psi_crit on its way to r_emit.
        # Less than that, and the photon never got close enough to turn around.
        psi_crit = sweep_angle_inbound(np.full(r_emit.shape, B_CRITICAL), r_emit)
        plunging = psi < psi_crit
        deflected = ~plunging

        # --- deflected branch: Luminet's closed form, bisecting on periastron
        if deflected.any():
            b[deflected] = impact_parameter(
                solve_periastron(r_emit[deflected], psi[deflected], iterations)
            )

        # --- plunging branch: bisect on b directly; psi increases with b
        if plunging.any():
            r_p, psi_p = r_emit[plunging], psi[plunging]
            lo = np.full(r_p.shape, 1e-9)
            hi = np.full(r_p.shape, B_CRITICAL)
            for _ in range(iterations):
                mid = 0.5 * (lo + hi)
                too_small = sweep_angle_inbound(mid, r_p) < psi_p
                lo = np.where(too_small, mid, lo)
                hi = np.where(too_small, hi, mid)
            b[plunging] = 0.5 * (lo + hi)

    return b


# ---------------------------------------------------------------------------
# Mapping the disk onto the observer's sky
# ---------------------------------------------------------------------------

def sweep_angle(phi, theta0, order=0):
    """Angle psi swept by the photon travelling from the disk to the observer.

    The photon's orbital plane contains both the observer direction n and the
    emission point p, and the position vector rotates from n through psi to
    reach p, so cos(gamma) = n . p = sin(theta0) cos(phi).

    order = 0 gives the direct image (psi = gamma).  order = 1 gives the
    secondary or "ghost" image, whose photons sweep psi = 2*pi - gamma: they
    pass around the far side of the hole and show the *underside* of the disk,
    squeezed into a thin ring just outside the shadow.
    """
    cos_gamma = np.sin(theta0) * np.cos(phi)
    gamma = np.arccos(np.clip(cos_gamma, -1.0, 1.0))
    if order == 0:
        return gamma
    return 2.0 * np.pi * order - gamma if order % 2 else 2.0 * np.pi * order + gamma


def plane_crossings(gamma, order):
    """Sweep angles at which a photon crosses the equatorial plane, before its
    target crossing.

    Writing the photon's height above the plane as a function of sweep angle
    gives z(psi) proportional to sin(gamma - psi) for even image orders and
    sin(gamma + psi) for odd ones.  So the crossings sit at

        even orders: psi = gamma, gamma + pi, gamma + 2pi, ...
        odd orders:  psi = pi - gamma, 2pi - gamma, ...

    and the target crossing is the (order+1)-th of them.  Everything earlier is
    a chance for the disk to get in the way.
    """
    gamma = np.asarray(gamma, dtype=float)
    if order % 2 == 0:
        return [gamma + k * np.pi for k in range(order)]
    return [(k + 1) * np.pi - gamma for k in range(order)]


def occulted_by_disk(P, gamma, order, r_inner=R_ISCO, r_outer=30.0):
    """True where the disk itself blocks the photon before it arrives.

    The higher-order images are formed by photons that loop around the hole, and
    on the way they punch through the equatorial plane.  Wherever such a
    crossing lands on the opaque disk, that light never reaches us -- which is
    what squeezes the secondary image down from a broad annulus into the thin
    arc hugging the shadow.
    """
    blocked = np.zeros(np.shape(gamma), dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        for psi_cross in plane_crossings(gamma, order):
            r_cross = 1.0 / inverse_radius(P, psi_cross)
            blocked |= (r_cross >= r_inner) & (r_cross <= r_outer)
    return blocked


def sky_coordinates(b, phi, theta0, order=0):
    """Project a disk point onto the observer's sky, given its impact parameter.

    The image lies at distance b from the centre, along the direction of the
    component of p perpendicular to n.  For odd image orders the photon sweeps
    past pi, which flips that direction to the opposite side of the sky.
    """
    cos_gamma = np.sin(theta0) * np.cos(phi)
    sin_gamma = np.sqrt(np.clip(1.0 - cos_gamma ** 2, 1e-30, None))

    # e_perp . e_X = sin(phi)/sin(gamma),  e_perp . e_Y = -cos(phi)cos(theta0)/sin(gamma)
    X = b * np.sin(phi) / sin_gamma
    Y = -b * np.cos(phi) * np.cos(theta0) / sin_gamma

    if order % 2:
        X, Y = -X, -Y
    return X, Y


# ---------------------------------------------------------------------------
# Photometry: what Luminet actually shaded the drawing with
# ---------------------------------------------------------------------------

def redshift_factor(r, X, theta0):
    """1 + z for a Keplerian disk element, combining gravity and Doppler.

    The emitter has four-velocity u = u^t (1, 0, 0, Omega) with Omega = r^-3/2
    and u^t = 1/sqrt(1 - 3/r), so

        1 + z = (1 - Omega L_z / E) / sqrt(1 - 3/r).

    The photon's angular momentum about the spin axis works out to
    L_z/E = -sin(theta0) X, giving Luminet's form

        1 + z = (1 + Omega sin(theta0) X) / sqrt(1 - 3/r) .

    The X dependence is the whole reason the image is lopsided: at X > 0 the
    gas recedes and dims, at X < 0 it approaches and is beamed bright.
    """
    Omega = r ** -1.5
    return (1.0 + Omega * X * np.sin(theta0)) / np.sqrt(1.0 - 3.0 / r)


def intrinsic_flux(r):
    """Page & Thorne (1974) radiated flux of a Schwarzschild thin disk.

    Steady state, zero-torque inner boundary at the ISCO, in units of
    3 M Mdot / 8 pi.  The flux vanishes at r = 6 and falls off as r^-3 far out.

    The bracket is the Page-Thorne integral

        int_{6}^{r} (E - Omega L) dL/dr' dr' ,

    which for Schwarzschild collapses neatly: E - Omega L = sqrt(1 - 3/r) and
    L = r/sqrt(r - 3), so with u = sqrt(r) the whole thing is

        int (u^2 - 6)/(u^2 - 3) du  =  u - (sqrt3/2) ln((u - sqrt3)/(u + sqrt3)),

    giving the sqrt(3)/2 below.  (It is sqrt(3)/2, not sqrt(3)/3: the partial
    fraction 3/(u^2 - 3) integrates to (3/(2 sqrt3)) ln|...|.)
    """
    r = np.asarray(r, dtype=float)
    s, s3, s6 = np.sqrt(r), np.sqrt(3.0), np.sqrt(6.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        bracket = s - s6 + (s3 / 2.0) * np.log(
            ((s + s3) * (s6 - s3)) / ((s - s3) * (s6 + s3))
        )
        return bracket / ((r - 3.0) * r ** 2.5)


def observed_flux(r, X, theta0):
    """Bolometric flux seen at infinity: F_intrinsic / (1 + z)^4."""
    return intrinsic_flux(r) / redshift_factor(r, X, theta0) ** 4


# ---------------------------------------------------------------------------
# Whole-image assembly
# ---------------------------------------------------------------------------

def image_of_disk(theta0, r_inner=R_ISCO, r_outer=30.0,
                  n_radii=360, n_azimuth=1440, order=0, radial_spacing="log"):
    """Compute the lensed image of the accretion disk on the observer's sky.

    Returns a dict of 2-D arrays, all shaped (n_radii, n_azimuth):
    ``X``/``Y`` sky position, ``flux`` bolometric flux seen at infinity,
    ``redshift`` the factor 1 + z, ``b`` the impact parameter, and ``r``/``phi``
    the disk coordinates each sample came from.
    """
    # The disk's brightness and its lensing both vary fastest near the inner
    # edge, and the flux falls off as r^-3, so a logarithmic radial grid spends
    # its samples where the image actually changes.  It matters once the disk
    # is large: a linear grid over 6-120 M leaves the bright inner annulus
    # coarsely sampled.
    if radial_spacing == "log":
        r = np.geomspace(r_inner, r_outer, n_radii)[:, None]
    else:
        r = np.linspace(r_inner, r_outer, n_radii)[:, None]
    phi = np.linspace(0.0, 2.0 * np.pi, n_azimuth)[None, :]

    r_full = np.broadcast_to(r, (n_radii, n_azimuth))
    psi = sweep_angle(phi, theta0, order=order)
    b = solve_impact_parameter(r_full, psi)

    X, Y = sky_coordinates(b, phi, theta0, order=order)
    z1 = redshift_factor(r, X, theta0)
    flux = intrinsic_flux(r) / z1 ** 4

    # Images beyond the direct one have to survive a trip through the disk plane.
    blocked = np.zeros(X.shape, dtype=bool)
    if order > 0:
        cos_gamma = np.sin(theta0) * np.cos(phi)
        gamma = np.broadcast_to(np.arccos(np.clip(cos_gamma, -1.0, 1.0)), X.shape)
        P = solve_periastron(r_full, psi)
        blocked = occulted_by_disk(P, gamma, order, r_inner, r_outer)
        flux = np.where(blocked, 0.0, flux)

    return {
        "X": X, "Y": Y, "flux": flux, "redshift": z1, "b": b, "blocked": blocked,
        "r": r_full.copy(),
        "phi": np.broadcast_to(phi, X.shape).copy(),
    }


def isoradial(r_emit, theta0, n_azimuth=2000, order=0):
    """A single isoradial curve: the image of one circle of constant disk radius.

    These are the curves Luminet computed and inked by hand -- each circle in
    the disk maps to a closed, off-centre, pinched loop on the sky.
    """
    phi = np.linspace(0.0, 2.0 * np.pi, n_azimuth)
    psi = sweep_angle(phi, theta0, order=order)
    b = solve_impact_parameter(np.full_like(phi, float(r_emit)), psi)
    X, Y = sky_coordinates(b, phi, theta0, order=order)
    return X, Y
