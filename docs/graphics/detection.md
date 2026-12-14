# Finding transits

*How is a transit found in TESS data?*

```{colab} detection.ipynb
```

## Could TESS see it?

One sector of simulated TESS photometry for a bright star and a faint one,
with transits of planets from a hot Jupiter down to Earth. The noise is the
level measured for a bright star, scaled by photon noise to each star's TESS
magnitude; the box gives the signal-to-noise ratio of one transit and of all
of them stacked. Buttons in a notebook switch star, planet and the number of
sectors.

```{plot}
graphics.interactive_injection()
```

```{plot}
graphics.interactive_injection(star="OGLE-TR-56", planet="Neptune", yscale="Zoom to fit")
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.interactive_injection
```

## Folding a light curve

Folding on the period lays every transit on top of the others, so a signal
too faint to see in one transit stands out. Fold on the wrong period and the
transits scatter.

```{plot}
graphics.fold_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.fold_figure
```

```{plot}
graphics.wrong_period_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.wrong_period_figure
```

## A box-least-squares search

A BLS search tries one period after another, fitting a box-shaped dip at each,
and the periodogram records how well each fits. The true period stands out as
a peak.

```{raw} html
:file: ../_generated/bls_animation.html
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.bls_animation
```
