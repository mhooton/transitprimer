# Changelog

## 0.5.2

Documentation, and smaller figures in notebooks.

- In a notebook, the fit's plots are stored as 64-colour PNGs instead of full-colour
  ones, with the same size and look. The chains and corner plots take about a third of
  the space they did, so notebooks still save over a slow connection. Outside a
  notebook, figures are shown as before. (Also released for the 0.4 line as 0.4.1.)
- [A worked fit](https://transitprimer.readthedocs.io/en/latest/first_fit.html), from raw
  light curve to planet, whose output is produced by running the page's own code. It
  also opens in Colab.
- A guide to fitting, a gallery of the graphics, and a page on how the fit has been
  tested.
- Every fitting method now lists its parameters and what it returns.
- A new theme, sharper figures that enlarge when clicked, and descriptions of every
  picture for screen readers.
- The tests now run on every pull request.
- [An About page](https://transitprimer.readthedocs.io/en/latest/about.html).

## 0.5.1

14 December 2026

- Every graphic takes `scale`, which draws it larger or smaller than the size it was
  designed at. Text, lines and markers scale together, so the layout stays the same.
- Fixed: after the first click, `interactive_injection` and `beb_explorer` redrew with
  the user's own font size instead of their own.
- `mcmc_walkthrough(stage=n)` raises an error for a stage outside 1 to 12, instead of
  drawing a mislabelled figure.

## 0.5.0

14 December 2026

- Teaching graphics, in `transitprimer.graphics`, with one module per theme: `transit`,
  `detection`, `observing`, `false_positives` and `fitting`. In a notebook the
  interactive ones show their controls; anywhere else, or with `interactive=False`, they
  draw a still.
- `transitprimer.tess`, the TESS numbers the graphics use.
- Documentation on Read the Docs, and an example notebook for each theme.
- `mcmc_walkthrough` lives in `transitprimer.graphics.fitting`. Importing
  `transitprimer.walkthrough` still works.
- The `notebook` extra adds ipympl.

## 0.4.1

21 December 2026

- In a notebook, the fit's plots are stored as 64-colour PNGs instead of full-colour
  ones, with the same size and look, so notebooks pinned to the 0.4 line still save
  over a slow connection.

## 0.4.0

13 December 2026

- The walkers step in the impact parameter `b` in place of `t_23`, so the prior is flat
  in `b`: every tilt of the orbit equally likely. Priors and results stay in the
  light-curve quantities, and limits on `t_23` are kept exactly. Well-measured transits
  are unaffected; shallow transits in noisy data no longer come out with `b` too high.
- `orbit_from_b`, `t23_from_b` and `b_from_t23`.
- `fit.sampled_chain`, `fit.flat_sampled_chain`, `plot_chains(sampled=True)` and
  `plot_corner(sampled=True)`.

## 0.3.0

11 December 2026

- Several light curves of one star, fitted together with `TransitFit.from_csvs`. They
  share the transit and the limb darkening, and each has its own offset and error scale.
- `derived()` and `derived_summary()` take the star's radius and effective temperature,
  and add the planet's radius, orbital distance and equilibrium temperature.

## 0.2.0

11 December 2026

- Grazing transits: give `t_23` a negative lower bound and the fit explores them.
- `set_priors_from_csv` fills the blanks of a priors table from a dictionary.
- `check(measured_to=...)` warns when a prior is narrower than the measurement behind it.
- `check()` warns when the light curve may hold fewer than two transits.

## 0.1.3

11 December 2026

- First release on PyPI.
