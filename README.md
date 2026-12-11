# transitprimer

A teaching package for fitting exoplanet transit light curves by MCMC.

The fit works in the quantities you can read straight off a light curve:
the mid-transit time `t0`, the period `P`, the depth `delta_F`, the total
duration `t_14` and the flat-bottom duration `t_23`. Two limb-darkening
coefficients, a flux offset and an error-bar scaling are fitted as well.
Every parameter is sampled; nothing is solved for behind the scenes.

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

## Layout

- `transitprimer/` the package: `model.py` (numpy transit model with quadratic
  limb darkening), `observables.py` (light-curve quantities to and from the
  physical ones, after Seager & Mallén-Ornelas 2003), `fit.py`, `plots.py`,
  `walkthrough.py`, `examples.py`.
- `tests/` run with `python3 -m pytest -q`. The model tests compare against
  `batman`.
- `validation/` a comparison with an allesfitter fit of HD 209458 b.
- `tools/install_to_course.py` copies the package into a folder on a Google
  Drive for desktop mount in a way Drive reliably uploads, for use from Colab.

Grazing transits cannot be represented (`t_23` must be positive).

## Licence

BSD 3-Clause. See `LICENSE`.
