"""
Rendering of the Luminet black hole image.

Luminet had no way to print a greyscale photograph from a 1978 mainframe.  He
computed the image as curves and flux values, plotted them, inked the result by
hand as a field of dots whose density tracked the brightness, and then
photographed the drawing as a *negative* -- which is why the famous picture is
a white disk on a black ground made of visible grain.

These renderers reproduce that pipeline digitally: the same computed flux field,
turned into ink-like marks, then inverted.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import luminet_physics as lp


# ---------------------------------------------------------------------------
# Framing and tone mapping
# ---------------------------------------------------------------------------

def frame_for(layers, aspect, margin=0.06, zoom=1.0):
    """Bounding box holding every layer, widened to the requested aspect ratio.

    ``zoom`` above 1 tightens the crop, letting the faint outer disk run off the
    edges of the plate the way it does in the 1979 original.
    """
    xs = np.concatenate([l["X"].ravel() for l in layers])
    ys = np.concatenate([l["Y"].ravel() for l in layers])
    x0, x1 = np.nanmin(xs), np.nanmax(xs)
    y0, y1 = np.nanmin(ys), np.nanmax(ys)

    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half_w = 0.5 * (x1 - x0) * (1.0 + margin)
    half_h = 0.5 * (y1 - y0) * (1.0 + margin)

    # Grow whichever axis is too tight, so nothing is ever cropped.
    if half_w / half_h < aspect:
        half_w = half_h * aspect
    else:
        half_h = half_w / aspect
    half_w, half_h = half_w / zoom, half_h / zoom
    return cx - half_w, cx + half_w, cy - half_h, cy + half_h


def frame_of_radius(half_x, aspect):
    """A frame of an explicit half-width in M, centred on the black hole.

    Preferable to fitting the frame to the data whenever the disk runs past the
    edge of the plate, which is what the 1979 original does.
    """
    return -half_x, half_x, -half_x / aspect, half_x / aspect


def tone_map(flux, scale, gamma=2.4):
    """Compress the flux range into 0..1 for display.

    The disk spans several decades of brightness, so a plain linear map would
    show a bright smear and nothing else.  ``scale`` sets what counts as white
    and ``gamma`` controls how fast the mid-tones roll off.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.clip(np.asarray(flux, dtype=float) / scale, 0.0, 1.0)
        return v ** (1.0 / gamma)


def reference_scale(layers, percentile=99.4):
    """Brightness that maps to pure white, from the direct image's flux."""
    f = layers[-1]["flux"]
    f = f[np.isfinite(f) & (f > 0)]
    return float(np.percentile(f, percentile))


# ---------------------------------------------------------------------------
# Rasterizing the deformed disk mesh into an array
# ---------------------------------------------------------------------------

# Encoding exponent used to push the flux field through the 8-bit canvas.
_TRANSPORT_GAMMA = 4.0


def rasterize(layers, width, height, extent, scale, gamma=None):
    """Paint the lensed disk into a floating-point brightness image.

    Each layer is a curvilinear quad mesh in sky coordinates, so ``pcolormesh``
    with Gouraud shading draws it directly -- no ray tracing per pixel needed.
    Layers are drawn in the order given, so the secondary image must come first
    and be overpainted by the opaque direct image where the two overlap.

    Returns the flux *linearly*, normalized so 1.0 is ``scale``.  The disk spans
    several decades of brightness and the only way out of Matplotlib is an
    8-bit canvas, so the field is encoded with a steep exponent on the way in
    and decoded on the way out.  Written linearly, everything fainter than
    1/255 of ``scale`` would quantize to exactly zero -- which at this
    inclination is most of the outer disk, and it showed up as a hard black
    edge across the bottom of the frame where the disk visibly still had light.

    ``gamma`` is accepted only for backwards compatibility; tone mapping now
    belongs to the caller, on the linear field this returns.
    """
    dpi = 100.0
    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    ax.set_facecolor("black")
    fig.patch.set_facecolor("black")

    x0, x1, y0, y1 = extent
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    for layer in layers:
        v = tone_map(layer["flux"], scale, _TRANSPORT_GAMMA)
        ax.pcolormesh(layer["X"], layer["Y"], v, cmap="gray",
                      vmin=0.0, vmax=1.0, shading="gouraud", rasterized=True)

    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba(), dtype=np.float64) / 255.0
    return rgba[..., 0] ** _TRANSPORT_GAMMA


# ---------------------------------------------------------------------------
# Ink: turning a brightness field into marks on paper
# ---------------------------------------------------------------------------

def halftone(brightness, cell=6, jitter=0.34, max_radius=0.78,
             size_scatter=0.13, floor=0.30, seed=0):
    """Convert brightness into a field of round dots of varying size.

    A dot's *area* tracks the local brightness, which is how ink behaves and how
    Luminet's stipple reads.  Centres are jittered off the lattice and radii are
    scattered a little, so the result looks hand-placed rather than mechanically
    screened; coverage is antialiased over the last pixel so edges stay smooth
    at print size.

    ``floor`` is the radius in pixels below which a dot is simply not drawn.
    Without it the antialiasing pedestal would leave a faint dot at every
    lattice site, speckling what should be clean empty ground.
    """
    height, width = brightness.shape
    cell = int(cell)
    rng = np.random.default_rng(seed)

    n_y = int(np.ceil(height / cell)) + 1
    n_x = int(np.ceil(width / cell)) + 1

    # One jittered dot centre per lattice cell.
    cy = (np.arange(n_y)[:, None] + 0.5) * cell
    cx = (np.arange(n_x)[None, :] + 0.5) * cell
    cy = cy + rng.uniform(-jitter, jitter, (n_y, n_x)) * cell
    cx = cx + rng.uniform(-jitter, jitter, (n_y, n_x)) * cell

    # Sample the brightness field at each centre to size that dot.
    iy = np.clip(cy.astype(int), 0, height - 1)
    ix = np.clip(cx.astype(int), 0, width - 1)
    radius = max_radius * cell * np.sqrt(np.clip(brightness[iy, ix], 0.0, 1.0))
    radius *= 1.0 + size_scatter * rng.standard_normal((n_y, n_x))
    radius[radius < floor] = 0.0

    out = np.zeros((height, width), dtype=np.float64)
    yy = np.arange(height)[:, None]
    xx = np.arange(width)[None, :]
    py = np.clip(yy // cell, 0, n_y - 1)
    px = np.clip(xx // cell, 0, n_x - 1)

    # Each pixel is covered by the dot of its own cell or a neighbouring one,
    # so accumulate over the 3x3 neighbourhood rather than the single cell.
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sy = np.clip(py + dy, 0, n_y - 1)
            sx = np.clip(px + dx, 0, n_x - 1)

            r = radius[sy, sx]
            dist = np.hypot(yy - cy[sy, sx], xx - cx[sy, sx])
            coverage = np.where(r > 0.0, np.clip(r - dist + 0.5, 0.0, 1.0), 0.0)
            np.maximum(out, coverage, out=out)

    return out


def stipple(brightness, spacing=5, density_gamma=1.0,
            r_min=0.30, r_max=0.85, size_scatter=0.22, seed=0):
    """Density-modulated stippling -- how a pen actually builds up a tone.

    Unlike a printer's halftone, which puts a dot in *every* cell and varies
    only its size, a stippling hand varies how many dots it lays down.  Dim
    regions become sparse scatters of isolated dots with bare paper between
    them; only near the top of the range do the dots crowd together and flood
    into solid ink.  That sparseness is what makes the original read as airy
    and hand-made rather than as a mechanical screen.

    Dots are kept with probability ``brightness**density_gamma`` and sized
    between ``r_min`` and ``r_max`` (in units of the lattice spacing), so the
    two effects reinforce: the field thins out *and* fines down as it darkens.
    """
    height, width = brightness.shape
    spacing = int(spacing)
    rng = np.random.default_rng(seed)

    n_y = int(np.ceil(height / spacing)) + 1
    n_x = int(np.ceil(width / spacing)) + 1

    cy = (np.arange(n_y)[:, None] + 0.5) * spacing
    cx = (np.arange(n_x)[None, :] + 0.5) * spacing
    cy = cy + rng.uniform(-0.5, 0.5, (n_y, n_x)) * spacing
    cx = cx + rng.uniform(-0.5, 0.5, (n_y, n_x)) * spacing

    iy = np.clip(cy.astype(int), 0, height - 1)
    ix = np.clip(cx.astype(int), 0, width - 1)
    v = np.clip(brightness[iy, ix], 0.0, 1.0)

    keep = rng.random((n_y, n_x)) < v ** density_gamma
    radius = spacing * (r_min + (r_max - r_min) * v)
    radius = radius * (1.0 + size_scatter * rng.standard_normal((n_y, n_x)))
    radius = np.where(keep, radius, 0.0)
    radius[radius < 0.25] = 0.0

    out = np.zeros((height, width), dtype=np.float64)
    yy = np.arange(height)[:, None]
    xx = np.arange(width)[None, :]
    py = np.clip(yy // spacing, 0, n_y - 1)
    px = np.clip(xx // spacing, 0, n_x - 1)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sy = np.clip(py + dy, 0, n_y - 1)
            sx = np.clip(px + dx, 0, n_x - 1)
            r = radius[sy, sx]
            dist = np.hypot(yy - cy[sy, sx], xx - cx[sy, sx])
            coverage = np.where(r > 0.0, np.clip(r - dist + 0.5, 0.0, 1.0), 0.0)
            np.maximum(out, coverage, out=out)

    return out


def paper_grain(shape, strength=0.05, seed=1):
    """Faint noise standing in for film grain and paper texture."""
    rng = np.random.default_rng(seed)
    return 1.0 + strength * rng.standard_normal(shape)


def save_png(path, image, invert=False):
    """Write a single-channel float image (0..1) out as an 8-bit PNG."""
    import matplotlib.image

    v = np.clip(np.asarray(image, dtype=float), 0.0, 1.0)
    if invert:
        v = 1.0 - v
    matplotlib.image.imsave(path, v, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
    return path
