# Graphics

Sixteen figures, widgets and animations about transits and how TESS finds them,
in five themes. They are for lectures, notebooks and anyone learning on their
own.

```python
from transitprimer.graphics import interactive_transit, planck_figure

interactive_transit()        # sliders and a Play button in a notebook
planck_figure(scale=0.6)     # any graphic, drawn at 60% of its design size
```

In a Jupyter or Colab notebook, the ones marked {bdg-primary}`widget` appear with
sliders and buttons. Everywhere else, including these pages, each one is drawn as
a still: the same figure, for the settings given. The widgets need
`pip install "transitprimer[notebook]"`, or use the *Open in Colab* button on each
theme's page.

## The transit

*What does a transiting planet do to the light we see?* {doc}`Go to the page <transit>`

::::{grid} 2 2 3 3
:gutter: 3
:class-container: gallery

:::{grid-item-card} A transit, step by step
:img-top: ../_generated/thumb_interactive_transit.png
:img-alt: Thumbnail of interactive_transit
:link: g-transit
:link-type: ref

Move a planet across its star and watch the light curve form. {bdg-primary}`widget`
:::

:::{grid-item-card} Period and epoch
:img-top: ../_generated/thumb_interactive_period.png
:img-alt: Thumbnail of interactive_period
:link: g-period
:link-type: ref

The two timings that predict every transit. {bdg-primary}`widget`
:::

:::{grid-item-card} How a/R⋆ is linked to the light curve
:img-top: ../_generated/thumb_aRs_figure.png
:img-alt: Thumbnail of aRs_figure
:link: g-ars
:link-type: ref

The orbit sets the speed, the chord sets the time.
:::

:::{grid-item-card} A whole orbit
:img-top: ../_generated/thumb_interactive_phasefold.png
:img-alt: Thumbnail of interactive_phasefold
:link: g-phasefold
:link-type: ref

Transit, phases and secondary eclipse in one picture. {bdg-primary}`widget`
:::
::::

## Finding transits

*How is a transit found in TESS data?* {doc}`Go to the page <detection>`

::::{grid} 2 2 3 3
:gutter: 3
:class-container: gallery

:::{grid-item-card} Could TESS see it?
:img-top: ../_generated/thumb_interactive_injection.png
:img-alt: Thumbnail of interactive_injection
:link: g-injection
:link-type: ref

Planets of different sizes, round a bright star and a faint one. {bdg-primary}`widget`
:::

:::{grid-item-card} Folding a light curve
:img-top: ../_generated/thumb_fold_figure.png
:img-alt: Thumbnail of fold_figure
:link: g-fold
:link-type: ref

Lay every transit on top of the others.
:::

:::{grid-item-card} Folding on the wrong period
:img-top: ../_generated/thumb_wrong_period_figure.png
:img-alt: Thumbnail of wrong_period_figure
:link: g-fold
:link-type: ref

What happens when the period is off.
:::

:::{grid-item-card} A box-least-squares search
:img-top: ../_generated/thumb_bls_animation.png
:img-alt: Thumbnail of bls_animation
:link: g-bls
:link-type: ref

Try every period, and watch the peak appear.
:::
::::

## Observing

*How is the light measured?* {doc}`Go to the page <observing>`

::::{grid} 2 2 3 3
:gutter: 3
:class-container: gallery

:::{grid-item-card} The angular ladder
:img-top: ../_generated/thumb_angular_ladder_figure.png
:img-alt: Thumbnail of angular_ladder_figure
:link: g-ladder
:link-type: ref

From a camera pixel to a whole TESS camera.
:::

:::{grid-item-card} Duty cycle
:img-top: ../_generated/thumb_duty_cycle_figure.png
:img-alt: Thumbnail of duty_cycle_figure
:link: g-duty
:link-type: ref

How much of the night is spent collecting light.
:::

:::{grid-item-card} Differential photometry
:img-top: ../_generated/thumb_differential_photometry_figure.png
:img-alt: Thumbnail of differential_photometry_figure
:link: g-diffphot
:link-type: ref

Dividing out the atmosphere with a second star.
:::
::::

## False positives

*Is it really a planet, and on that star?* {doc}`Go to the page <false_positives>`

::::{grid} 2 2 3 3
:gutter: 3
:class-container: gallery

:::{grid-item-card} Where stars give out their light
:img-top: ../_generated/thumb_planck_figure.png
:img-alt: Thumbnail of planck_figure
:link: g-planck
:link-type: ref

Blackbody spectra from hot stars to cool ones.
:::

:::{grid-item-card} Depth against wavelength
:img-top: ../_generated/thumb_depth_vs_wavelength_figure.png
:img-alt: Thumbnail of depth_vs_wavelength_figure
:link: g-depth
:link-type: ref

The test that gives a blend away.
:::

:::{grid-item-card} Change the stars
:img-top: ../_generated/thumb_beb_explorer.png
:img-alt: Thumbnail of beb_explorer
:link: g-beb
:link-type: ref

Build a blend, and see when it looks like a planet. {bdg-primary}`widget`
:::
::::

## Fitting

*What does a fit tell you, and for how long?* {doc}`Go to the page <fitting>`

::::{grid} 2 2 3 3
:gutter: 3
:class-container: gallery

:::{grid-item-card} How an MCMC walker moves
:img-top: ../_generated/thumb_mcmc_walkthrough.png
:img-alt: Thumbnail of mcmc_walkthrough
:link: g-mcmc
:link-type: ref

One proposal at a time, with the arithmetic. {bdg-primary}`widget`
:::

:::{grid-item-card} How fast a prediction goes stale
:img-top: ../_generated/thumb_ephemeris_forecast_figure.png
:img-alt: Thumbnail of ephemeris_forecast_figure
:link: g-ephemeris
:link-type: ref

Why a second TESS sector matters.
:::
::::

## Size

Every graphic takes `scale`, which draws it larger or smaller than the size it was
designed at. Text, lines and markers all scale together, so the layout stays the
same. It changes how many pixels the graphic takes on screen, which matters most
for the widgets and for windows opened from a script; a notebook already shrinks a
still that is wider than the page.

```{toctree}
:hidden:

transit
detection
observing
false_positives
fitting
../using_tess
```
