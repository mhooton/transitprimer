# Guide to fitting

{doc}`first_fit` goes through one fit from start to finish. This page covers
what it leaves out.

## What is fitted

| Name | What it is | Unit | Range if you set none |
|---|---|---|---|
| `t0` | time of mid-transit | days | you must set it |
| `P` | orbital period | days | you must set it |
| `delta_F` | depth with no limb darkening, $(R_p/R_\star)^2$ | | you must set it |
| `t_14` | total duration, first to fourth contact | hours | you must set it |
| `t_23` | flat-bottom duration, second to third contact | hours | you must set it |
| `u1`, `u2` | quadratic limb darkening | | 0 to 1, −0.5 to 1 |
| `offset` | how far the level outside the transits is from 1 | | ±0.01 |
| `error_scale` | what to multiply the error bars by | | 0.2 to 5 |

Every one of them is sampled. Durations can also be given as astropy
quantities, such as `90 * u.min`, and are converted for you.

The orbit is taken to be circular, and each flux to be the value at one moment
rather than an average over the exposure.

## Priors from a table

`fit.set_priors_from_csv(path, filled)` reads a table with the columns
`name, value, lower, upper`:

```text
name,value,lower,upper
t0,<VALUE>,<LOWER>,<UPPER>
P,<VALUE>,<LOWER>,<UPPER>
delta_F,0.01,0.003,0.03
t_14,2.5,1.5,5.0
t_23,1.5,0.1,4.5
```

Cells holding `<VALUE>`, `<LOWER>` or `<UPPER>` are blanks, filled from the
dictionary you pass:

```python
fit.set_priors_from_csv("priors.csv", {
    "t0": (2460010.2, 2460010.1, 2460010.3),
    "P":  (4.0, 3.99, 4.01),
})
```

It refuses to go on until you have supplied exactly the blanks, which makes it
useful for teaching: hand out a table with gaps for students to fill.

## Priors that are too narrow

A prior should not claim to know more than the measurement it came from. Tell
`check` how good that measurement was and it warns you:

```python
fit.check(measured_to={"P": 0.002})     # P was only known to 0.002 days
```

## Several light curves of one star

```python
fit = TransitFit.from_csvs({"S25": "TESS_S25.csv", "S26": "TESS_S26.csv"})
```

The transit and the limb darkening are shared, because they belong to the
planet and the star. Each light curve gets its own offset and error scale
(`offset_S25`, `error_scale_S25`, and so on), because those belong to the
observation. `fit.set_prior("offset", ...)` sets every light curve's at once.

The plots draw one panel per light curve, or fold them together with each one's
own offset taken off.

## Physical values

`fit.derived_summary()` gives the radius ratio, impact parameter, $a/R_\star$
and inclination from the exact geometry ([Seager & Mallén-Ornelas
2003](https://doi.org/10.1086/346105)). Give the star and it adds the planet's
radius, its orbital distance and its equilibrium temperature:

```python
fit.derived_summary(r_star=(0.72, 0.07), t_eff=(4175, 120))   # solar radii, kelvin
```

Each sample is paired with its own randomly drawn star, so the star's
uncertainty is carried through. The equilibrium temperature assumes that the
planet reflects nothing and spreads its heat evenly:

$$T_\mathrm{eq} = T_\mathrm{eff} \sqrt{\frac{R_\star}{2a}}$$

`fit.derived()` gives the samples themselves, for your own calculations.

## Grazing transits

A transit normally needs `t_23` above zero. Give `t_23` a negative lower bound
and the fit also explores grazing transits, where the planet never moves fully
onto the star:

```python
fit.set_prior("t_23", value=0.3 * u.hour, lower=-2.0 * u.hour, upper=2.0 * u.hour)
```

A negative `t_23` is not a time you could measure. It continues the same formula
past the point where the flat bottom shrinks to nothing. With
$k = R_p/R_\star$:

- `t_23 = 0` is the planet's edge just reaching the star's edge, at
  $b = 1 - k$;
- more negative values are shallower grazes, up to $b = 1 + k$, where the
  planet misses the star.

The negative lower bound only sets how slight a graze is allowed. `-t_14`
reaches roughly $b = 1$; slighter grazes need a lower bound further below zero,
since their `|t_23|` is longer than `t_14`.

```{admonition} Expect wide, lopsided results
:class: caution

The shape of a grazing transit barely separates the planet's size from its path
across the star, so `delta_F` and `t_23` are poorly measured. `fit.check()`
prints a note whenever grazing transits are allowed.
```

## What the walkers step in

`t_23` and the impact parameter $b$ describe the same thing: how far from the
star's centre the planet crosses. But a prior that is flat in one is not flat in
the other.

Most values of $b$ give a flat bottom close to its longest possible length, so a
flat prior on `t_23` crowds its weight near the star's edge. For a planet
one-tenth the star's radius, only about 7% of it lies below $b = 0.5$. When the
light curve cannot pin down the ingress, as for a shallow transit in noisy data,
that prior decides the answer: $b$ comes out high, $a/R_\star$ low, and the
planet's distance and temperature follow.

So the walkers step in $b$, with a flat prior: every tilt of the orbit equally
likely, which is how orbits are tilted in nature. You still give your limits on
`t_23`, and they are kept exactly, because a step whose `t_23` falls outside them
is rejected. The samples are converted back, so `fit.samples` and
`fit.summary()` show `t_23`.

To see what the walkers hold, use `fit.sampled_chain`,
`fit.plot_chains(sampled=True)` or `fit.plot_corner(sampled=True)`.

```{admonition} Why not correct the old prior instead?
:class: note dropdown

Multiplying a flat prior on `t_23` by a factor that makes it flat in $b$ gives
the same answer on paper. In practice the walkers fail to find the region where
that prior puts its weight: a narrow strip of `t_23` just below its longest
value, where every low $b$ lives.
```
