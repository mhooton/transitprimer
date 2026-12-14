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
