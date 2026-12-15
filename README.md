# transitprimer

[![PyPI](https://img.shields.io/pypi/v/transitprimer)](https://pypi.org/project/transitprimer/)
[![Documentation](https://readthedocs.org/projects/transitprimer/badge/?version=latest)](https://transitprimer.readthedocs.io)
[![Tests](https://github.com/mhooton/transitprimer/actions/workflows/tests.yml/badge.svg)](https://github.com/mhooton/transitprimer/actions/workflows/tests.yml)
[![Licence: BSD 3-Clause](https://img.shields.io/badge/licence-BSD%203--Clause-blue)](https://github.com/mhooton/transitprimer/blob/main/LICENSE)

**Learn how exoplanet transits work, and fit your own.** Made for an online research course
in which high-school students discover an exoplanet
([about the course](https://transitprimer.readthedocs.io/en/latest/about.html)).

<p align="center">
  <img src="https://raw.githubusercontent.com/mhooton/transitprimer/main/docs/_static/transit.gif"
       alt="A planet crossing its star, with the light curve drawn beneath it as it goes" width="440">
</p>

```bash
pip install "transitprimer[notebook]"
```

[**Documentation**](https://transitprimer.readthedocs.io) ·
[Your first fit](https://transitprimer.readthedocs.io/en/latest/first_fit.html) ·
[Gallery of graphics](https://transitprimer.readthedocs.io/en/latest/graphics/index.html) ·
[Open in Colab](https://colab.research.google.com/github/mhooton/transitprimer/blob/main/examples/first_fit.ipynb)

## Fit a light curve

You describe the transit in the quantities you can read straight off a light curve: the
time of mid-transit, the period, the depth, the total duration and the flat-bottom
duration. The results come back in the same quantities.

```python
import astropy.units as u
from transitprimer import TransitFit, simulated_transit

fit = TransitFit(*simulated_transit())      # or TransitFit.from_csv("lightcurve.csv")
fit.plot_data()                             # look before you fit

fit.set_prior("t0",      value=2460010.2,    lower=2460010.1,    upper=2460010.3)
fit.set_prior("P",       value=4.0,          lower=3.99,         upper=4.01)
fit.set_prior("delta_F", value=0.01,         lower=0.003,        upper=0.03)
fit.set_prior("t_14",    value=2.5 * u.hour, lower=1.5 * u.hour, upper=5.0 * u.hour)
fit.set_prior("t_23",    value=1.5 * u.hour, lower=0.1 * u.hour, upper=4.5 * u.hour)

fit.check()                                 # catches mistakes that would waste a fit
fit.run()
fit.summary()
fit.plot_fit("folded")
```

<p align="center">
  <img src="https://raw.githubusercontent.com/mhooton/transitprimer/main/docs/_static/first_fit.png"
       alt="Five simulated transits laid on top of one another, with the fitted model" width="620">
</p>

The fit is a Markov chain Monte Carlo (MCMC) run with
[emcee](https://emcee.readthedocs.io). It also handles
[several light curves of one star](https://transitprimer.readthedocs.io/en/latest/guide.html#several-light-curves-of-one-star),
[grazing transits](https://transitprimer.readthedocs.io/en/latest/guide.html#grazing-transits)
and [the planet's radius, distance and temperature](https://transitprimer.readthedocs.io/en/latest/guide.html#physical-values).
The transit model agrees with [batman](https://github.com/lkreidberg/batman) to 0.02 parts
per million, and
[the uncertainties have been tested](https://transitprimer.readthedocs.io/en/latest/validation.html)
on simulated light curves.

## See the ideas

`transitprimer.graphics` has sixteen figures, widgets and animations, one module per
question:

| Module | Question |
|---|---|
| [`transit`](https://transitprimer.readthedocs.io/en/latest/graphics/transit.html) | What does a transiting planet do to the light we see? |
| [`detection`](https://transitprimer.readthedocs.io/en/latest/graphics/detection.html) | How is a transit found in TESS data? |
| [`observing`](https://transitprimer.readthedocs.io/en/latest/graphics/observing.html) | How is the light measured? |
| [`false_positives`](https://transitprimer.readthedocs.io/en/latest/graphics/false_positives.html) | Is it really a planet, and on that star? |
| [`fitting`](https://transitprimer.readthedocs.io/en/latest/graphics/fitting.html) | What does a fit tell you, and for how long? |

```python
from transitprimer.graphics import interactive_transit, planck_figure

interactive_transit()        # sliders and a Play button in a notebook
planck_figure(scale=0.6)     # any graphic, drawn at 60% of its design size
```

## Contributing and citing

Questions, mistakes and ideas are welcome as
[issues](https://github.com/mhooton/transitprimer/issues);
[CONTRIBUTING.md](https://github.com/mhooton/transitprimer/blob/main/CONTRIBUTING.md) says
how to run the tests and build the documentation. If transitprimer helps your teaching or
research, please cite it using *Cite this repository* on GitHub.

transitprimer is released under the
[BSD 3-Clause licence](https://github.com/mhooton/transitprimer/blob/main/LICENSE).
