---
myst:
  html_meta:
    description: A Python package for teaching and learning about exoplanet transits. Fit transit light curves by MCMC, and draw the ideas behind them with interactive graphics.
---

# transitprimer

**Learn how exoplanet transits work, and fit your own.** Made for an online research
course in which high-school students discover an exoplanet
({doc}`about the course <about>`).

```bash
pip install "transitprimer[notebook]"
```

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Fit a light curve
:link: first_fit
:link-type: doc

Describe the transit in quantities you can read straight off the plot: depth,
duration, period. The fit returns its answers the same way, and checks for common
mistakes before you wait for it.

```{card-footer}
Start with your first fit →
```
:::

:::{grid-item-card} See the ideas
:link: graphics/index
:link-type: doc

Sixteen figures, widgets and animations: what a transit is, how one is found in
TESS data, how the light is measured, and how a planet is told apart from an
impostor.

```{card-footer}
Browse the graphics →
```
:::
::::

## Watch a transit

```{raw} html
:file: _generated/sweep_transit.html
```

This is `interactive_transit()`. In a notebook it has sliders for the planet's size,
its path across the star and the limb darkening. {doc}`See it with the rest of the
transit graphics <graphics/transit>`.

## Five questions

::::{grid} 2 2 3 3
:gutter: 3
:class-container: gallery

:::{grid-item-card} The transit
:img-top: _generated/thumb_interactive_phasefold.png
:img-alt: Thumbnail of interactive_phasefold
:link: graphics/transit
:link-type: doc

What does a transiting planet do to the light we see?
:::

:::{grid-item-card} Finding transits
:img-top: _generated/thumb_bls_animation.png
:img-alt: Thumbnail of bls_animation
:link: graphics/detection
:link-type: doc

How is a transit found in TESS data?
:::

:::{grid-item-card} Observing
:img-top: _generated/thumb_differential_photometry_figure.png
:img-alt: Thumbnail of differential_photometry_figure
:link: graphics/observing
:link-type: doc

How is the light measured?
:::

:::{grid-item-card} False positives
:img-top: _generated/thumb_planck_figure.png
:img-alt: Thumbnail of planck_figure
:link: graphics/false_positives
:link-type: doc

Is it really a planet, and on that star?
:::

:::{grid-item-card} Fitting
:img-top: _generated/thumb_mcmc_walkthrough.png
:img-alt: Thumbnail of mcmc_walkthrough
:link: graphics/fitting
:link-type: doc

What does a fit tell you, and for how long?
:::

:::{grid-item-card} Your own light curve
:img-top: _static/first_fit.png
:img-alt: A folded transit with its fitted model
:link: first_fit
:link-type: doc

Fit a transit from start to finish.
:::
::::

## Install

```bash
pip install transitprimer              # figures and fitting
pip install "transitprimer[notebook]"  # plus the interactive widgets
```

It needs Python 3.10 or later. If it helps your teaching or research, please
[cite it](https://github.com/mhooton/transitprimer/blob/main/CITATION.cff), and
[say so](https://github.com/mhooton/transitprimer/issues) if something is wrong
or unclear.

```{toctree}
:hidden:

first_fit
Guide <guide>
graphics/index
API <api>
Validation <validation>
changelog
About <about>
```
