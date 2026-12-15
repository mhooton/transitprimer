---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Your first fit

```{colab} first_fit.ipynb
Run this page yourself, and change the numbers. The output shown here is what the
code gives.
```

This page fits a transit from start to finish. The light curve is simulated, so
the right answer is known and you can check the fit against it at the end.

```{code-cell} ipython3
:tags: [remove-cell]

%config InlineBackend.figure_format = "retina"
import pandas as pd
pd.options.display.max_colwidth = None
```

## Get a light curve

```{code-cell} ipython3
import astropy.units as u
from transitprimer import TransitFit, simulated_transit

time, flux, flux_err = simulated_transit()
fit = TransitFit(time, flux, flux_err)
```

For your own data, use `TransitFit.from_csv("lightcurve.csv")`. The file needs
three columns: time in days, flux divided by its level outside the transits,
and the uncertainty on each flux.

## Look before you fit

```{code-cell} ipython3
---
mystnb:
  image:
    alt: The simulated light curve over twenty days, with five transits about one per cent deep.
---
fit.plot_data();
```

Five transits stand out, four days apart. Zoom in on the one near day 10:

```{code-cell} ipython3
---
mystnb:
  image:
    alt: One transit close up, lasting about two and a half hours, with a flat bottom one per cent down.
---
fit.plot_data(start=10.0, end=10.4);
```

## Say what you can see

A transit is described by five numbers, and all five can be read off those two
plots:

| Name | What it is | Read off the plots |
|---|---|---|
| `t0` | time of mid-transit | day 10.2, so 2460010.2 |
| `P` | period, the time between transits | 4 days |
| `delta_F` | depth | about 1%, so 0.01 |
| `t_14` | duration from first to last contact | about 2.5 hours |
| `t_23` | duration of the flat bottom | about 1.5 hours |

Give each one as a starting value, with the range the fit may explore:

```{code-cell} ipython3
fit.set_prior("t0",      value=2460010.2,    lower=2460010.1,    upper=2460010.3)
fit.set_prior("P",       value=4.0,          lower=3.99,         upper=4.01)
fit.set_prior("delta_F", value=0.01,         lower=0.003,        upper=0.03)
fit.set_prior("t_14",    value=2.5 * u.hour, lower=1.5 * u.hour, upper=5.0 * u.hour)
fit.set_prior("t_23",    value=1.5 * u.hour, lower=0.1 * u.hour, upper=4.5 * u.hour);
```

Four more parameters are fitted as well: two for the star's limb darkening, one
for the light curve's level and one for the size of its error bars. They have
sensible ranges already.

`check` looks for mistakes that would waste a fit, such as a duration in the
wrong unit, and says how to fix them:

```{code-cell} ipython3
fit.check();
```

Then see how your starting values compare with the data:

```{code-cell} ipython3
---
mystnb:
  image:
    alt: The five transits laid on top of one another, with the model for the starting values running through them.
---
fit.plot_initial_guess("folded");
```

## Run it

```{code-cell} ipython3
fit.run(seed=1);
```

The fit is a Markov chain Monte Carlo (MCMC): forty walkers wander through the
possible values, and spend their time where the model matches the data.
{doc}`The walkthrough <graphics/fitting>` shows how one walker decides where to go.
The last lines above say whether the run was long enough to trust.

## Read the result

```{code-cell} ipython3
fit.summary()
```

Each row gives the middle of the values the walkers visited, and how far below
and above it the central 68% of them reach. Here is the truth behind the
simulation, to compare:

```{code-cell} ipython3
from transitprimer import SIMULATED_TRUTH
SIMULATED_TRUTH
```

Not every true value has to lie inside its range. If the uncertainties are
right, about one in three should fall outside. {doc}`That has been tested
<validation>` on many light curves.

```{code-cell} ipython3
---
mystnb:
  image:
    alt: The five transits laid on top of one another, with the fitted model and the scatter left over once it is taken away.
---
fit.plot_fit("folded");
```

Where the walkers went, for a few of the parameters:

```{code-cell} ipython3
---
mystnb:
  image:
    alt: A corner plot of depth, total duration and flat-bottom duration, with a histogram of each and their values plotted in pairs.
---
fit.plot_corner(["delta_F", "t_14", "t_23"]);
```

The slanted clouds show which parameters trade off against each other: the
light curve can be matched almost as well by a slightly deeper transit with a
shorter flat bottom.

## From light curve to planet

The shape of the transit also fixes the geometry of the orbit. Give the star's
radius and temperature, with their uncertainties, and you get the planet:

```{code-cell} ipython3
fit.derived_summary(r_star=(1.05, 0.03), t_eff=(5900, 100))   # solar radii, kelvin
```

## Next

- {doc}`The guide <guide>`: choosing priors, several light curves of one star, grazing
  transits, and what the fit does behind the scenes.
- {doc}`The API reference <api>`: every method and its options.
