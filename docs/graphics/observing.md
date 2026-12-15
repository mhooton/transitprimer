# Observing

*How is the light measured?*

```{colab} observing.ipynb
```

(g-ladder)=
## The angular ladder

The angles that matter when following up a TESS signal, on one logarithmic
scale, from a ground-based camera pixel to a whole TESS camera.

```{eval-rst}
.. plot::
   :filename-prefix: observing-1
   :alt: A logarithmic scale of angles, from a ground-based camera pixel through the TESS pixel and the full Moon to a whole TESS camera.

   graphics.angular_ladder_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.angular_ladder_figure
```

(g-duty)=
## Duty cycle

Every exposure is followed by dead time while the detector is read out, so
short exposures spend more of the night not collecting light.

```{eval-rst}
.. plot::
   :filename-prefix: observing-2
   :alt: The share of the night spent collecting light against exposure time, rising steeply and then levelling off.

   graphics.duty_cycle_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.duty_cycle_figure
```

(g-diffphot)=
## Differential photometry

From the ground, the atmosphere dims every star by more than a transit does.
Dividing the target by a comparison star that suffers the same dimming
cancels it, and leaves the transit.

```{eval-rst}
.. plot::
   :filename-prefix: observing-3
   :alt: Two figures: a target and a comparison star both drifting with the atmosphere, and the target divided by the comparison, which shows the transit.

   graphics.differential_photometry_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.differential_photometry_figure
```
