# Fitting

*What does a fit tell you, and for how long?*

```{colab} fitting.ipynb
```

## How an MCMC walker moves

One proposal at a time: where the walker is, where it proposes to go, how
well each fits, the chance of accepting the move, and the random number that
settles it. In a notebook, *Back* and *Next* step through the five moves.

```{eval-rst}
.. plot::
   :filename-prefix: fitting-1

   graphics.mcmc_walkthrough(stage=3)
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.mcmc_walkthrough
```

The plots of your own fit, such as `plot_data`, `plot_fit`, `plot_chains`
and `plot_corner`, are methods of {class}`transitprimer.TransitFit`.

## How fast a prediction goes stale

Transits timed in one sector fix the period only so well, and that
uncertainty grows into every later prediction. A second sector years later
pins the period down far better.

```{eval-rst}
.. plot::
   :filename-prefix: fitting-2

   graphics.ephemeris_forecast_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.ephemeris_forecast_figure
```
