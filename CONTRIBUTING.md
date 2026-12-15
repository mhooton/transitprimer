# Contributing

Bug reports, questions and suggestions are welcome as
[issues](https://github.com/mhooton/transitprimer/issues). Teachers and students: if
something on a page or in an error message was confusing, that counts as a bug.

## Setting up

```bash
git clone https://github.com/mhooton/transitprimer
cd transitprimer
pip install -e ".[notebook,test,docs]"
```

## Tests

```bash
python -m pytest -q
```

They take a few minutes, because some of them run whole fits. The model is compared with
[batman](https://github.com/lkreidberg/batman). They also run on every pull request.

## Documentation

```bash
python -m sphinx -W -b html docs docs/_build
```

Every figure is drawn during the build by calling the graphic itself, and
`docs/first_fit.md` is run from top to bottom. `-W` turns warnings into errors, as Read the
Docs does, because Sphinx only warns when a figure cannot be drawn.

Two things are kept as files and need remaking by hand when what they show changes:

- `examples/*.ipynb`, the notebooks behind the *Open in Colab* buttons. Edit
  `examples/make_examples.py` (or `docs/first_fit.md`, for `first_fit.ipynb`), not the
  notebooks, then run `python make_examples.py` in `examples/`.
- The pictures in `docs/_static/`: run `python make_assets.py` in `docs/`.

## Where things are

- `transitprimer/model.py`: the transit model, in numpy.
- `transitprimer/observables.py`: from light-curve quantities to the orbit, and back.
- `transitprimer/fit.py` and `plots.py`: `TransitFit` and its plots.
- `transitprimer/graphics/`: one module per theme, and `_widgets.py`, the machinery the
  widgets share.
- `transitprimer/tess.py`: the TESS numbers the graphics use.
- `validation/`: longer checks, run by hand.

## Releasing

1. Set the version in `transitprimer/__init__.py` and `CITATION.cff`, and date its entry
   in `CHANGELOG.md`.
2. Merge to `main`, then publish a GitHub release tagged `v` and the version. The workflow
   in `.github/workflows/publish.yml` uploads it to PyPI.
