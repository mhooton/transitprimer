# Observing

*How is the light measured?*

```{colab} observing.ipynb
```

## The angular ladder

The angles that matter when following up a TESS signal, on one logarithmic
scale, from a ground-based camera pixel to a whole TESS camera.

```{eval-rst}
.. plot::
   :filename-prefix: observing-1

   graphics.angular_ladder_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.angular_ladder_figure
```

## Duty cycle

Every exposure is followed by dead time while the detector is read out, so
short exposures spend more of the night not collecting light.

```{eval-rst}
.. plot::
   :filename-prefix: observing-2

   graphics.duty_cycle_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.duty_cycle_figure
```

## Differential photometry

From the ground, the atmosphere dims every star by more than a transit does.
Dividing the target by a comparison star that suffers the same dimming
cancels it, and leaves the transit.

```{eval-rst}
.. plot::
   :filename-prefix: observing-3

   graphics.differential_photometry_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.differential_photometry_figure
```
