# Luminet's black hole, recomputed

<table>
  <tr>
    <td><img src="docs/img/luminet_negative.png" alt="Stippled negative render of a Schwarzschild black hole with a thin accretion disk, in the style of Luminet's 1979 plate"></td>
    <td><img src="docs/img/luminet_smooth.jpg" alt="Continuous greyscale render of the same black hole and accretion disk"></td>
  </tr>
  <tr>
    <td align="center"><sub>Stippled negative, as in the 1979 plate</sub></td>
    <td align="center"><sub>Continuous greyscale</sub></td>
  </tr>
</table>

**[Project page, animations and full derivation →](https://ethancave.github.io/Luminet-black-hole/)**

This reproduces Jean-Pierre Luminet's 1979 image of a Schwarzschild black hole
with a thin accretion disk. It uses the same method Luminet used: closed-form
null geodesics and a forward-mapped disk mesh, not backward ray tracing. The
output is a stippled negative that resembles the original plate.

The full derivation is in [luminet_writeup.tex](luminet_writeup.tex), and
[on the web](https://ethancave.github.io/Luminet-black-hole/writeup.html) with
rendered equations.

## Requirements

Python 3 with `numpy`, `scipy` and `matplotlib`. The animation scripts also
need `imageio` with an ffmpeg backend (`imageio-ffmpeg`).

## Usage

```
python3 make_images.py          # still images -> output/
python3 verify_physics.py       # physics checks
python3 animate_disk.py         # 5 s clip of the orbiting disk -> output_anim/
python3 animate_flyaround.py    # 30 s clip with the camera changing inclination
python3 compare_original.py luminet_original.jpg   # register against a scan
```

## Files

| file | contents |
| --- | --- |
| `luminet_physics.py` | geodesics, disk flux, redshift, image mapping |
| `luminet_render.py` | rasterization, tone mapping, stipple and halftone ink |
| `make_images.py` | command-line entry point for the still images |
| `animate_disk.py` | animation: Keplerian tracer dots at fixed inclination |
| `animate_flyaround.py` | animation: tracer dots while the inclination sweeps |
| `compare_original.py` | registers a render against a scan of the 1979 figure |
| `verify_physics.py` | checks the physics against independent calculations |

## Method

Units are `G = c = M = 1`, so the horizon is at `r = 2`, the photon sphere at
`r = 3` and the ISCO at `r = 6`.

- **Geodesics.** Photon orbits satisfy `(du/dψ)² = 1/b² − u² + 2u³` with
  `u = 1/r`. For rays with a periastron outside the photon sphere
  (`b > 3√3`), the solution is written in closed form with Jacobi elliptic
  functions and parametrized by the periastron `P`, as Luminet did. Rays with
  `b < 3√3` hit the near side of the disk before turning around, and are
  handled with Gauss–Legendre quadrature. The two branches agree at `b = 3√3`.
- **Mapping.** Each point `(r, φ)` of a disk mesh is mapped to sky coordinates
  `(X, Y)` by solving for the impact parameter of the ray that connects it to
  the observer. This is done for the direct image and the secondary (order 1)
  image.
- **Occultation.** Secondary-image photons cross the disk plane before they
  arrive. If that crossing lands on the disk, the sample is dropped.
- **Photometry.** Emitted flux is the Page–Thorne thin-disk profile. The
  observed flux is `F / (1+z)⁴`, where `1+z` combines the gravitational and
  Doppler shifts.
- **Rendering.** The mesh is rasterized with Gouraud shading, tone mapped,
  converted to stipple dots and inverted to a negative, matching the hand-inked,
  photographed original.

## Outputs

| file | description |
| --- | --- |
| `output/luminet_negative.png` | stippled and inverted, as in the 1979 figure |
| `output/luminet_as_inked.png` | stippled, not inverted |
| `output/luminet_smooth.png` | continuous greyscale |
| `output/luminet_isoradials.png` | curves of constant disk radius |
| `output/compare_*.png` | registration results from `compare_original.py` |
| `output_anim/*.mp4` | animations |

## Options for `make_images.py`

| option | default | meaning |
| --- | --- | --- |
| `--inclination` | 80 | observer polar angle in degrees (90 = edge-on) |
| `--r-inner` | 6 | inner disk radius (ISCO) |
| `--r-outer` | 200 | outer disk radius |
| `--frame-radius` | 34 | half-width of the plate in M; 0 fits the frame to the disk |
| `--width`, `--height` | 3200, 1900 | output size in pixels |
| `--quality` | standard | `draft`, `standard` or `fine` |
| `--gamma` | 1.0 | tone curve exponent; lower means more contrast |
| `--percentile` | 99.0 | flux percentile mapped to white |
| `--zoom` | 1.15 | crop factor |
| `--ink` | stipple | `stipple` or `halftone` |
| `--density` | 0.55 | stipple density exponent |
| `--dot` | auto | dot spacing in pixels; scales with width by default |
| `--outdir` | output | output directory |

Example high-resolution render:

```
python3 make_images.py --quality fine --width 6400 --height 3400
```

## Verification

`verify_physics.py` checks:

- the elliptic solution against direct numerical integration of `u'' + u = 3u²`
  (agreement ~5×10⁻¹²)
- `b → 3√3` as `P → 3`
- zero flux at the ISCO and `F ∝ r⁻³` at large radius
- the closed-form disk flux against numerical integration of the Page–Thorne
  formula (agreement ~10⁻¹⁶)
- weak-field deflection against the series `4/b + 15π/4b² + 128/3b³`
- convergence of the far-field image to the projected ellipse
- continuity of the two ray branches at `b = 3√3`
- that every mesh sample maps to the sky
- that the approaching side is brighter (by about 5.9×)

## Comparison with the original

`compare_original.py` histogram-matches a render to a scan of the 1979 figure
and fits scale and centre by cross-correlation. Against a 2800×1384 scan, with
the default 200 M disk:

| | scan | render |
| --- | --- | --- |
| correlation | | 0.911 |
| frame half-width | 30.7 M | |
| brightest point | X = −9.74, Y = +0.63 | X = −10.70, Y = +0.49 |
| left/right brightness ratio | 1.445 | 1.483 |
| top of shadow | 5.46 M | 7.13 M |

The correlation is 0.897 for a 30 M disk and about 0.911 for anything from
60 M to 400 M. A small disk leaves a bright secondary-image arc below the
shadow that the original does not show, and a larger disk occults it. The main
disagreement is the shadow: in the render, the shadow and the secondary arc are
larger relative to the disk than in the scan, and the top of the shadow is
about 1.7 M higher.

The scan is not included in the repository.

## References

- J.-P. Luminet, *Image of a spherical black hole with thin accretion disk*,
  A&A 75, 228 (1979).
- D. N. Page and K. S. Thorne, *Disk-accretion onto a black hole*, ApJ 191, 499
  (1974).
