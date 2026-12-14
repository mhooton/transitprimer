# False positives

*Is it really a planet, and on that star?*

```{colab} false_positives.ipynb
```

A blended eclipsing binary is a pair of stars that eclipse each other, whose
light is mixed with a brighter star's in the same pixel. Its diluted eclipse
can look just like a planet's transit. But the depth of a planet's transit is
much the same at every wavelength, while a blend's changes, because the stars
involved have different temperatures.

## Where stars give out their light

```{plot}
graphics.planck_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.planck_figure
```

## Depth against wavelength

```{plot}
graphics.depth_vs_wavelength_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.depth_vs_wavelength_figure
```

## Change the stars

In a notebook, sliders set the three temperatures and the pair's distance.

```{plot}
graphics.beb_explorer()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.beb_explorer

.. autofunction:: transitprimer.graphics.false_positives.planck_function
```
