# transitprimer

A teaching package for exoplanet transits. It does two things:

- **fits transit light curves by MCMC**, in the quantities you can read
  straight off a light curve (see {doc}`api`);
- **draws the ideas behind them**: figures and widgets about what a transit
  is, how one is found in TESS data, how the light is measured, how a planet
  is told apart from an impostor, and what a fit tells you.

```bash
pip install transitprimer              # figures and fitting
pip install "transitprimer[notebook]"  # plus the interactive widgets
```

In a Jupyter or Colab notebook the widgets appear with sliders and buttons.
Everywhere else, including these pages, each one is drawn as a still: the
same figure, for the settings given.

Every graphic takes `scale`, which draws it larger or smaller than the size
it was designed at: `planck_figure(scale=0.6)` is 60% of that size. Text,
lines and markers all scale together, so the layout stays the same. It
changes how many pixels the graphic takes on screen, which matters most for
the widgets and for windows opened from a script; a notebook already shrinks
a still that is wider than the page.

```{toctree}
:maxdepth: 1
:caption: Graphics

graphics/transit
graphics/detection
graphics/observing
graphics/false_positives
graphics/fitting
using_tess
```

```{toctree}
:maxdepth: 1
:caption: Reference

api
```
