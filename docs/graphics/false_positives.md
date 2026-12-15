# False positives

*Is it really a planet, and on that star?*

```{colab} false_positives.ipynb
```

A blended eclipsing binary is a pair of stars that eclipse each other, whose
light is mixed with a brighter star's in the same pixel. Its diluted eclipse
can look just like a planet's transit. But the depth of a planet's transit is
much the same at every wavelength, while a blend's changes, because the stars
involved have different temperatures.

(g-planck)=
## Where stars give out their light

```{eval-rst}
.. plot::
   :filename-prefix: false_positives-1
   :alt: Blackbody spectra of seven types of star, hotter stars peaking at shorter wavelengths, with the g and TESS bands marked.

   graphics.planck_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.planck_figure
```

(g-depth)=
## Depth against wavelength

```{eval-rst}
.. plot::
   :filename-prefix: false_positives-2
   :alt: Eclipse depth against wavelength: a blend's depth changes steeply, while a planet's stays flat.

   graphics.depth_vs_wavelength_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.depth_vs_wavelength_figure
```

(g-beb)=
## Change the stars

In a notebook, sliders set the three temperatures and the pair's distance.

```{eval-rst}
.. plot::
   :filename-prefix: false_positives-3
   :alt: Left, the light each of three stars contributes at each wavelength. Right, the eclipse depth that results.

   graphics.beb_explorer()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.beb_explorer

.. autofunction:: transitprimer.graphics.false_positives.planck_function
```
