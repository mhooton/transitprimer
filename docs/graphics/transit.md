# The transit

*What does a transiting planet do to the light we see?*

```{colab} transit.ipynb
```

(g-transit)=
## A transit, step by step

A planet crosses its star along a straight chord, and the light curve is
traced out beneath it. The depth is set by the planet's size, the shape by
the impact parameter *b* and by limb darkening, and the four contact points
mark where the transit starts, goes flat, stops being flat, and ends. In a
notebook, sliders set Rp/R\*, *b*, the limb darkening *u* and the planet's
position, and Play sweeps it across.

```{eval-rst}
.. plot::
   :filename-prefix: transit-1
   :alt: A planet at the middle of its star, with the light curve beneath it traced as far as mid-transit and the contact points marked.

   graphics.interactive_transit(x=0.0, u=0.5, show_contact_points=True)
```

```{eval-rst}
.. plot::
   :filename-prefix: transit-2
   :alt: The same transit without limb darkening, with the triangles that link the impact parameter to the radii of star and planet.

   graphics.interactive_transit(x=0.3, show_b_derivation=True)
```

The sweep, as Play runs it (with *u* = 0.5 and the contact points shown):

```{raw} html
:file: ../_generated/sweep_transit.html
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.interactive_transit
```

(g-period)=
## Period and epoch

The two timing quantities of a light curve: the epoch *t*₀, the time of a
transit centre, and the period *P*, the gap between successive centres. The
planet dips the light each time it passes in front of the star, and not when
it passes behind.

```{eval-rst}
.. plot::
   :filename-prefix: transit-3
   :alt: A planet on its orbit above a light curve with three dips, marked with the epoch and the period between them.

   graphics.interactive_period()
```

The sweep, as Play runs it:

```{raw} html
:file: ../_generated/sweep_period.html
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.interactive_period
```

(g-ars)=
## How a/R\* is linked to the light curve

The orbit sets how fast the planet moves; the chord it cuts across the star
sets how long the transit lasts. Together they tie the scaled orbital
distance a/R\* to the period and the durations.

```{eval-rst}
.. plot::
   :filename-prefix: transit-4
   :alt: Left, the orbit seen from above, which sets the planet's speed. Right, the chord across the star, which sets how long the transit lasts.

   graphics.aRs_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.aRs_figure
```

(g-phasefold)=
## A whole orbit

Round a full orbit, the planet's own light matters too: its day side swings
into view and out again, and it disappears behind the star at the secondary
eclipse. The light curve is wrapped into the shape of the orbit so that each
point sits beneath the planet that made it.

```{eval-rst}
.. plot::
   :filename-prefix: transit-5
   :alt: The planet at several points round its orbit, above a light curve wrapped into the shape of the orbit, with the transit and secondary eclipse.

   graphics.interactive_phasefold(phase=0.6, show_stages=True)
```

One whole orbit, as Play runs it:

```{raw} html
:file: ../_generated/sweep_phasefold.html
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.interactive_phasefold
```
