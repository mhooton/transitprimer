# The transit

*What does a transiting planet do to the light we see?*

```{colab} transit.ipynb
```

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

   graphics.interactive_transit(x=0.0, u=0.5, show_contact_points=True)
```

```{eval-rst}
.. plot::
   :filename-prefix: transit-2

   graphics.interactive_transit(x=0.3, show_b_derivation=True)
```

The sweep, as Play runs it (with *u* = 0.5 and the contact points shown):

```{raw} html
:file: ../_generated/sweep_transit.html
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.interactive_transit
```

## Period and epoch

The two timing quantities of a light curve: the epoch *t*₀, the time of a
transit centre, and the period *P*, the gap between successive centres. The
planet dips the light each time it passes in front of the star, and not when
it passes behind.

```{eval-rst}
.. plot::
   :filename-prefix: transit-3

   graphics.interactive_period()
```

The sweep, as Play runs it:

```{raw} html
:file: ../_generated/sweep_period.html
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.interactive_period
```

## How a/R\* is linked to the light curve

The orbit sets how fast the planet moves; the chord it cuts across the star
sets how long the transit lasts. Together they tie the scaled orbital
distance a/R\* to the period and the durations.

```{eval-rst}
.. plot::
   :filename-prefix: transit-4

   graphics.aRs_figure()
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.aRs_figure
```

## A whole orbit

Round a full orbit, the planet's own light matters too: its day side swings
into view and out again, and it disappears behind the star at the secondary
eclipse. The light curve is wrapped into the shape of the orbit so that each
point sits beneath the planet that made it.

```{eval-rst}
.. plot::
   :filename-prefix: transit-5

   graphics.interactive_phasefold(phase=0.6, show_stages=True)
```

One whole orbit, as Play runs it:

```{raw} html
:file: ../_generated/sweep_phasefold.html
```

```{eval-rst}
.. autofunction:: transitprimer.graphics.interactive_phasefold
```
