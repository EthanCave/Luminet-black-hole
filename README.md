# Luminet's black hole, recomputed

A reproduction of the first realistic image of a black hole — Jean-Pierre
Luminet's 1979 figure — using his method rather than a modern GPU ray tracer,
rendered at arbitrary resolution.

    python3 make_images.py

## What Luminet did, and what this does

In 1978 Luminet computed the appearance of a Schwarzschild black hole with a
thin accretion disk on an IBM punch-card mainframe, plotted the results, inked
the image by hand as a field of dots whose density tracked the brightness, and
photographed the drawing as a negative. That last step is why the original is a
white disk on a black ground, visibly made of grain.

This repo keeps the physics identical and replaces only the hand-inking:

| Luminet, 1978–79 | Here |
| --- | --- |
| Null geodesics via Jacobi elliptic functions, parametrized by periastron | Same closed form, `inverse_radius()` |
| Page & Thorne thin-disk flux | Same, `intrinsic_flux()` |
| Gravitational + Doppler shift, flux scaled by `(1+z)^-4` | Same, `redshift_factor()` |
| Isoradial and isophote curves plotted, then inked by hand | Same field, stippled by `stipple()` |
| Photographed as a negative | Array inversion |

The ink matters more than it sounds. A printer's halftone puts a dot in *every*
cell and varies only the size, which reads as a mechanical screen. A stippling
hand varies *how many* dots go down: dim regions become sparse scatters with
bare paper between them, and only near the top of the range do the dots crowd
together and flood to solid. That sparseness is most of what makes the original
look airy and hand-made, so `stipple()` is the default and `halftone()` is kept
only as a comparison (`--ink halftone`).

## The physics

Geometric units, `G = c = M = 1`, so lengths are in units of the black hole
mass and the horizon sits at `r = 2`.

Photon orbits obey `(du/dψ)² = 1/b² − u² + 2u³` with `u = 1/r`. Luminet solves
this in closed form,

    1/r = −(Q−P+2)/(4P) + [(Q−P+6)/(4P)] · sn²( ψ/2·√(Q/P) + F(ζ∞,k), k )

with `Q² = (P−2)(P+6)`, parametrized by the orbit's periastron `P` rather than
its impact parameter `b = P^{3/2}/√(P−2)`.

That form covers only rays that round a periastron outside the photon sphere,
`b > 3√3`. The near rim of the disk — the part seen crossing *in front of* the
shadow — is reached by rays with `b < 3√3` that hit the disk on the way in and
would otherwise plunge. Those have no turning point, so their sweep integral is
non-singular and is done by Gauss–Legendre quadrature instead. The two branches
meet continuously at `b = 3√3`, which `verify_physics.py` checks.

The disk radiates from both faces, so the hole also shows a **secondary image**:
light that loops around and shows the disk's underside. Those photons cross the
equatorial plane before arriving, and where that crossing lands on the opaque
disk the light is blocked — which is what squeezes the secondary image down from
a broad annulus into the thin arc hugging the shadow. About a third of it is
hidden this way.

## Calibration against the original

`compare_original.py` registers the render against a scan of the 1979 plate.
The render is histogram-matched to the scan first, so film response, scanner and
paper age drop out and what is compared is geometry.

    python3 compare_original.py luminet_original.jpg

Two things fell out of that fit that changed the model:

**The plate is a crop of a bigger disk.** The registration puts the frame edge
at about 34 M, which at first looks like the disk's outer rim. It
is not — the disk's edge is never visible in the original, because the flux
falls off as `r^-3` and the rim is lost in the background well before it.

**The ghost image's lower arc is real, and the disk's size is what hides it.**
Rendered with a 30 M disk, the secondary image puts a broad bright bowl below
the hole that the original simply does not have; forcing its brightness to zero
fits better, which looks like evidence Luminet left it out. He did not. Those
particular photons cross the disk plane between 30 M and 61 M on their way to
us, so a disk that reaches past ~61 M swallows them — while the arc *above* the
shadow, whose photons thread the ISCO hole at 3.4–5.0 M, survives untouched.
That is exactly the structure of the original. Correlation against the scan:

| model | correlation |
| --- | --- |
| 30 M disk, ghost image included | 0.949 |
| 30 M disk, ghost image deleted | 0.966 |
| 60 M disk, ghost image included and correctly occulted | 0.967 |
| 400 M disk | 0.968 |

It plateaus right where the physics says it should, and the effect does not run
away: a bigger disk casts a bigger ghost, but the two do not chase each other.
Measured as a fraction of the image's peak brightness, the ghost surviving
inside the plate goes 31% at 30 M, 2.7% at 60 M, and exactly zero from 100 M
on. So the defaults are a disk from the ISCO out to 100 M, drawn on a plate
34 M in half-width. Anything past 100 M fits identically — the image cannot
constrain it.

What survives after all that, at 8.49 px per M:

| | original | this render |
| --- | --- | --- |
| brightest point | X = −10.72 M, Y = +0.74 M | X = −10.13 M, Y = +0.62 M |
| left/right brightness ratio | 1.129 | 1.141 |

The one place they still part company is the top of the shadow, where the scan
shows light about 1 M closer in than the render does. It is not inclination and
not the inner radius — both were swept — so it is either the scan's stipple
bleeding into the dark dome under blur, or something not modelled here, such as
a disk of finite thickness.

## A bug the comparison did not catch

The Page-Thorne bracket carries a `sqrt(3)/2` on its logarithm. It sat in this
code as `sqrt(3)/3` for a while, which overstated the disk's emission by 5.1x
just outside the ISCO, 1.6x at r = 10 M, and 6% at r = 100 M — worst exactly
where the disk is brightest.

Both flux checks in `verify_physics.py` passed the whole time. `F(6) = 0` holds
for *any* coefficient, because the logarithm's argument is 1 at the ISCO; and
`F ~ r^-3` holds for any coefficient too, because the log term tends to a
constant. Two tests, both real, both structurally blind to the thing that was
wrong. The registration against the original did not catch it either — it
returned 0.9675 with the bug in place.

What catches it is checking the closed form against the integral it is a
solution *of*, which `check_disk_flux_against_integral` now does. Correcting
the coefficient moved the correlation to **0.9755**, so the original agrees.

## An 8-bit bottleneck

`rasterize()` draws through Matplotlib, and the only way back out is an 8-bit
canvas. Written linearly, every part of the disk fainter than 1/255 of the
white point quantized to *exactly* zero — which at this inclination is most of
the outer disk, since the near side is foreshortened by `cos 80°` and a little
vertical distance on the plate means a lot of disk radius. It showed as a hard
black edge across the bottom of a 16:9 frame, in a region where the smooth
field still plainly had light.

The field now goes through that canvas with a steep encoding exponent and is
decoded on the way out, so the faint end survives; tone mapping moved out of
`rasterize` and onto the linear field it returns. The correlation against the
original is unchanged at 0.9755 — the original's own crop never reached that
far out, so the bug was invisible there.

## Verification

`python3 verify_physics.py` checks the closed form against things derived
independently:

- the elliptic orbit vs. direct numerical integration of `u'' + u = 3u²` — agrees to **5×10⁻¹²**
- `b(P→3) = 3√3`, the photon sphere, zero flux at the ISCO
- the disk flux vs. the Page–Thorne integral it solves — agrees to **1×10⁻¹⁶**
- light deflection vs. `4M/b + 15πM²/4b² + 128M³/3b³`, with the residual falling off as `b⁻³`
- the far-field image converging on the classical projected ellipse as `1/r`
- the two ray branches agreeing at `b = 3√3`
- the approaching side coming out brighter (it is, by about 6×)

## Output

| file | what it is |
| --- | --- |
| `luminet_negative.png` | the 1979 look: inked stipple, photographed as a negative |
| `luminet_as_inked.png` | the same, uninverted — black ink on white paper |
| `luminet_smooth.png` | continuous greyscale, no screening |
| `luminet_isoradials.png` | the line drawing: images of circles of constant disk radius |

## Options

    --inclination   observer polar angle, degrees; 90 is edge-on (default 80)
    --r-inner       inner disk radius (default 6, the ISCO)
    --r-outer       outer disk radius (default 100)
    --width/--height  output pixels; the frame fits the image to this aspect
    --quality       draft | standard | fine  (mesh density, supersampling)
    --gamma         tone curve, lower is more contrast (default 1.4)
    --percentile    flux mapped to white (default 99.5)
    --zoom          crop tightness; >1 lets the disk run off the plate (1.15)
    --ink           stipple | halftone (default stipple)
    --density       stipple density exponent, lower fills dim areas (0.55)
    --dot           dot spacing in pixels (default: ~480 dots across)

The defaults reproduce Luminet's published geometry: an observer 10 degrees
above the disk plane, disk from the ISCO out to 30 M. Those really are the
right numbers — pushing the inclination to 85 degrees thins the disk to a
razor and blows up the lower arc, and widening the disk past ~50 M shrinks the
shadow until it stops being the subject.

For a print-size version:

    python3 make_images.py --quality fine --width 6400 --height 3400

`--dot` scales with the output by default, so the grain stays the same relative
size at any resolution.
