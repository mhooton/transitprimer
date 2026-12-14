# transitprimer

A teaching package for fitting exoplanet transit light curves by MCMC.

You describe the transit in the quantities you can read straight off a light
curve: the mid-transit time `t0`, the period `P`, the depth `delta_F`, the
total duration `t_14` and the flat-bottom duration `t_23`. Two limb-darkening
coefficients, a flux offset and an error-bar scaling are fitted as well. Your
starting values and limits are given in those quantities, and the results
come back in them. Every parameter is sampled; the walkers step in the impact
parameter `b` in place of `t_23` (see below).

```python
import astropy.units as u
from transitprimer import TransitFit

fit = TransitFit.from_csv("lightcurve.csv")       # time, flux, flux_err
fit.plot_data()                                   # look before you fit
fit.set_prior("t0",      value=2460010.2,    lower=2460010.1,    upper=2460010.3)
fit.set_prior("P",       value=4.0,          lower=3.99,         upper=4.01)
fit.set_prior("delta_F", value=0.01,         lower=0.003,        upper=0.03)
fit.set_prior("t_14",    value=3.0 * u.hour, lower=1.5 * u.hour, upper=5.0 * u.hour)
fit.set_prior("t_23",    value=1.5 * u.hour, lower=0.1 * u.hour, upper=4.5 * u.hour)
fit.check()                  # catches the mistakes that would waste a fit
fit.plot_initial_guess()
fit.run()
fit.summary()
fit.plot_fit(); fit.plot_chains(); fit.plot_corner()
```

Also included: `simulated_transit()`, a light curve with known true values,
and `mcmc_walkthrough()`, a step-by-step picture of how one walker accepts
and rejects proposals.

## Graphics

`transitprimer.graphics` holds figures and widgets for learning about
transits and about finding planets with TESS, one module per question:

- `transit`: what does a transiting planet do to the light we see?
- `detection`: how is a transit found in TESS data?
- `observing`: how is the light measured?
- `false_positives`: is it really a planet, and on that star?
- `fitting`: what does a fit tell you, and for how long?

```python
from transitprimer.graphics import interactive_transit, beb_explorer, planck_figure
interactive_transit()        # sliders and a Play button in a notebook
beb_explorer(T_alpha=8000)   # a still anywhere else, or with interactive=False
planck_figure(scale=0.6)     # any graphic, drawn at 60% of its design size
```

The widgets need `pip install "transitprimer[notebook]"`. The TESS numbers
the graphics use (pixel scale, sector length, cadence, bandpass and a
reference noise level) are in `transitprimer.tess`.

## Layout

- `transitprimer/` the package: `model.py` (numpy transit model with quadratic
  limb darkening), `observables.py` (light-curve quantities to and from the
  physical ones, after Seager & Mallén-Ornelas 2003), `fit.py`, `plots.py`,
  `examples.py`, `tess.py`, and `graphics/` (one module per theme, plus
  `_widgets.py`, the machinery the widgets share).
- `docs/` the Sphinx site for Read the Docs (`.readthedocs.yaml`); every
  figure in it is drawn at build time by calling the graphic, and the widgets'
  Play sweeps are replayed as animations.
- `examples/` one notebook per theme, opened in Colab by the buttons on the
  documentation pages so the widgets can be used live. They are written by
  `examples/make_examples.py`; edit that, not the notebooks.
- `tests/` run with `python3 -m pytest -q`. The model tests compare against
  `batman`.
- `validation/` a comparison with an allesfitter fit of HD 209458 b.
- `tools/install_to_course.py` copies the package into a folder on a Google
  Drive for desktop mount in a way Drive reliably uploads, for use from Colab.

## What the walkers step in

`t_23` and the impact parameter `b` describe the same thing: how far from
the star's centre the planet crosses. But a prior that is flat in one is not
flat in the other. Most values of `b` give a flat bottom close to its longest
possible length, so a flat prior on `t_23` crowds its weight near the star's
edge. For a planet one-tenth the star's radius, only about 7% of it lies below
`b = 0.5`. When the light curve cannot pin down the ingress, as for a shallow
transit in noisy data, that prior decides the answer: `b` comes out high,
`a/R*` low, and the planet's distance and temperature follow.

So the walkers step in `b`, with a flat prior: every tilt of the orbit equally
likely, which is how orbits are tilted in nature. You still give your limits
on `t_23`, and they are kept exactly: a step whose `t_23` falls outside them is
rejected. The samples are converted back, so `fit.chain`, `fit.flat_chain`,
`fit.samples` and `fit.summary()` all show `t_23`. To see what the walkers
hold, use `fit.sampled_chain` (b in place of t_23), `fit.plot_chains(sampled=True)`
or `fit.plot_corner(sampled=True)`.

Why not just multiply the old prior by a correction to make it flat in `b`?
Because the walkers then fail to find the region where a flat-in-`b` prior
puts its weight: a narrow strip of `t_23` just below its longest value, where
every low `b` lives.

`orbit_from_b`, `t23_from_b` and `b_from_t23` in `observables.py` do the
conversions.

## Several light curves of one star

```python
fit = TransitFit.from_csvs({"S25": "TESS_S25.csv", "S26": "TESS_S26.csv"})
```

The transit and the limb darkening are shared, because they belong to the
planet and the star. Each light curve gets its own offset and error scale
(`offset_S25`, `error_scale_S25`, ...), because those belong to the
observation. `fit.set_prior("offset", ...)` sets every light curve's at once.
The plots draw one panel per light curve, or fold them together with each
one's own offset taken off.

## Physical values

`fit.derived()` gives the radius ratio, impact parameter, a/R* and inclination
from the exact geometry. Give the star and it adds the planet's radius, its
orbital distance and its equilibrium temperature:

```python
fit.derived_summary(r_star=(0.72, 0.07), t_eff=(4175, 120))   # R_sun, K
```

Each sample is paired with its own randomly drawn star, so the star's
uncertainty is carried through. The equilibrium temperature assumes zero
albedo and heat spread evenly over the planet: `T_eq = T_eff * sqrt(R*/(2a))`.

## Grazing transits

A transit normally needs `t_23` above zero. Give `t_23` a negative lower
bound and the fit also explores grazing transits, where the planet never
moves fully onto the star:

```python
fit.set_prior("t_23", value=0.3 * u.hour, lower=-2.0 * u.hour, upper=2.0 * u.hour)
```

A negative `t_23` is not a time you could measure. It continues the same
formula past the point where the flat bottom shrinks to nothing: zero is the
planet's edge just reaching the star's edge (`b = 1 - k`), and more negative
values are shallower grazes, up to `b = 1 + k`. Because the walkers step in
`b`, the negative lower bound only sets how slight a graze is allowed, and
grazing transits get no more than their share of `b`. `-t_14` reaches roughly
`b = 1`; slighter grazes need a lower bound further below zero, since their
`|t_23|` exceeds `t_14`. One caution: the shape of a grazing transit barely
separates the planet's size from its path across the star, so expect wide,
lopsided results for `delta_F` and `t_23`. `fit.check()` prints a note
whenever grazing transits are allowed.

## Priors from a table

`fit.set_priors_from_csv(path, filled)` reads a table with the columns
`name, value, lower, upper`. Cells holding `<VALUE>`, `<LOWER>` or `<UPPER>`
are blanks, filled from the dictionary you pass; it refuses to go on until you
have supplied exactly the blanks. `fit.check(measured_to={"P": 0.002})` also
warns when a prior is narrower than the measurement it started from.

## Licence

BSD 3-Clause. See `LICENSE`.
