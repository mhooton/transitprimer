# Is the fit right?

Two questions matter for code that people learn from: does the model draw the
right light curve, and do the uncertainties mean what they say?

## The transit model

`transitprimer` has its own transit model, written to be read. The tests compare it
with [batman](https://github.com/lkreidberg/batman), which is widely used in
research, for 108 combinations of planet size (1% to 30% of the star's radius),
impact parameter (central to grazing) and limb darkening.

**The largest difference anywhere is 0.02 parts per million**, thousands of times
smaller than the noise in any real light curve.

## The uncertainties

A 68% interval should hold the true value 68% of the time. That can only be
checked where the truth is known, so 200 simulated light curves were made, all
with the planet from {doc}`first_fit` but each with its own noise, and each was
fitted with the same priors and default settings as on that page.

```{image} _static/validation_recovery.png
:alt: The share of fits whose interval holds the truth against the size of the interval, for six parameters, beside the diagonal line it should follow.
:width: 560px
```

| | 68% interval holds the truth | 95% interval holds the truth |
|---|---|---|
| Mid-transit time, `t0` | 70.5% | 96% |
| Period, `P` | 62% | 92.5% |
| Depth, `delta_F` | 72% | 95.5% |
| Total duration, `t_14` | 67.5% | 95% |
| Flat-bottom duration, `t_23` | 69% | 90.5% |
| Impact parameter, $b$ | 67% | 90.5% |

With 200 fits, chance alone moves the first column by about 3 percentage points and
the second by about 1.5. **So the 68% intervals can be taken at face value.** The
95% intervals for `t_23` and $b$ are a little too narrow: they miss the truth about
one time in ten instead of one in twenty.

Those two, and the depth, also lean slightly one way. On average `t_23` comes out
about half of its uncertainty too long, and $b$ and the depth a little under half
too low. That is the prior showing through. This planet crosses at $b = 0.75$, and the
prior treats every $b$ from 0 to 0.9 as equally likely. Where noise blurs the start and
end of the transit, the fit leaves room for the more central crossings the light curve
cannot rule out.

This is one planet, with one set of priors and noise that is perfectly random.
Real light curves also have slow drifts from the star and the instrument, which the
fit does not model: remove those first.

## Check it yourself

Both tests are in the
[repository](https://github.com/mhooton/transitprimer):

```bash
python3 -m pytest tests/test_model.py    # against batman
python3 validation/recovery.py           # the simulated light curves (most of an hour)
```

`validation/hd209458_vs_allesfitter.py` compares a fit of HD 209458 b with one you
have made yourself in [allesfitter](https://github.com/MNGuenther/allesfitter).
