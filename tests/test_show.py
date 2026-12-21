"""How finished figures are shown: a reduced-colour PNG in a notebook,
plt.show() everywhere else."""

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from transitprimer import plots


def _figure():
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.linspace(0, 10, 4000)
    rng = np.random.default_rng(1)
    for k in range(40):  # many translucent lines, like the chains plot
        ax.plot(x, np.cumsum(rng.normal(size=x.size)), color="k",
                alpha=0.25, lw=0.5)
    ax.axvspan(0, 3, color="C1", alpha=0.2, lw=0)
    ax.plot(x, np.sin(x) * 30, color=plots.MODEL)
    ax.set_title("A test figure")
    return fig


def test_outside_a_notebook_it_is_plt_show(monkeypatch):
    calls = []
    monkeypatch.setattr(plots.plt, "show", lambda *a, **k: calls.append(1))
    fig = _figure()
    plots._show(fig)
    assert calls == [1]
    assert fig.number in plt.get_fignums()   # left to matplotlib, as before
    plt.close(fig)


def test_palette_png_keeps_the_size_and_drops_the_bytes():
    fig = _figure()
    full = io.BytesIO()
    fig.savefig(full, format="png", dpi=fig.dpi, bbox_inches="tight")
    small = plots._palette_png(fig)
    a, b = Image.open(full), Image.open(io.BytesIO(small))
    assert b.size == a.size
    assert b.mode == "P"
    assert len(b.getcolors(maxcolors=256)) <= plots._PALETTE_COLOURS
    assert len(small) < 0.7 * len(full.getvalue())
    # same picture: mean difference well under one grey level in a hundred
    diff = np.abs(np.asarray(a.convert("RGB"), float)
                  - np.asarray(b.convert("RGB"), float))
    assert diff.mean() < 2.5
    plt.close(fig)


def test_transparent_figures_keep_their_transparency():
    fig = _figure()
    fig.patch.set_alpha(0.0)
    small = Image.open(io.BytesIO(plots._palette_png(fig)))
    rgba = small.convert("RGBA")
    assert rgba.getchannel("A").getextrema()[0] == 0
    plt.close(fig)


def test_in_a_notebook_it_displays_one_palette_png_and_closes(monkeypatch):
    pytest.importorskip("IPython")
    import IPython.display
    shown = []
    monkeypatch.setattr(plots, "_inline_backend", lambda: True)
    monkeypatch.setattr(IPython.display, "display",
                        lambda obj: shown.append(obj))
    monkeypatch.setattr(plots.plt, "show",
                        lambda *a, **k: pytest.fail("plt.show() was called"))
    fig = _figure()
    plots._show(fig)
    assert len(shown) == 1
    image = Image.open(io.BytesIO(shown[0].data))
    assert image.mode == "P"
    assert fig.number not in plt.get_fignums()   # not drawn a second time


def test_if_anything_goes_wrong_it_falls_back_to_plt_show(monkeypatch):
    calls = []
    monkeypatch.setattr(plots, "_inline_backend", lambda: True)

    def broken(fig):
        raise RuntimeError("no Pillow today")

    monkeypatch.setattr(plots, "_palette_png", broken)
    monkeypatch.setattr(plots.plt, "show", lambda *a, **k: calls.append(1))
    fig = _figure()
    plots._show(fig)
    assert calls == [1]
    plt.close(fig)


def test_every_plot_goes_through_show(monkeypatch):
    from transitprimer import TransitFit, simulated_transit
    import astropy.units as u
    seen = []
    monkeypatch.setattr(plots, "_show", lambda fig: seen.append(fig))
    time, flux, flux_err = simulated_transit()
    fit = TransitFit(time, flux, flux_err)
    fit.set_prior("t0", value=2460010.22, lower=2460010.12, upper=2460010.32)
    fit.set_prior("P", value=4.003, lower=3.993, upper=4.013)
    fit.set_prior("delta_F", value=0.012, lower=0.003, upper=0.030)
    fit.set_prior("t_14", value=3.0 * u.hour, lower=1.5 * u.hour,
                  upper=5.0 * u.hour)
    fit.set_prior("t_23", value=1.5 * u.hour, lower=0.1 * u.hour,
                  upper=4.5 * u.hour)
    fit.plot_data()
    fit.plot_initial_guess()
    assert len(seen) == 4
    assert all(isinstance(f, matplotlib.figure.Figure) for f in seen)
    plt.close("all")


def _capture_display(monkeypatch, formats):
    pytest.importorskip("IPython")
    import IPython.display
    shown = []
    monkeypatch.setattr(plots, "_inline_backend", lambda: True)
    monkeypatch.setattr(plots, "_inline_formats", lambda: set(formats))
    monkeypatch.setattr(IPython.display, "display",
                        lambda obj: shown.append(obj))
    return shown


def test_retina_notebooks_get_a_sharp_palette_png_at_the_same_size(monkeypatch):
    shown = _capture_display(monkeypatch, {"retina"})
    monkeypatch.setattr(plots.plt, "show",
                        lambda *a, **k: pytest.fail("plt.show() was called"))
    fig = _figure()
    single = Image.open(io.BytesIO(plots._palette_png(fig)))
    plots._show(fig)
    assert len(shown) == 1
    image = Image.open(io.BytesIO(shown[0].data))
    assert image.mode == "P"
    assert abs(image.size[0] - 2 * single.size[0]) <= 2   # twice the pixels
    assert shown[0].retina and shown[0].width == image.size[0] // 2


def test_svg_notebooks_are_left_to_matplotlib(monkeypatch):
    shown = _capture_display(monkeypatch, {"svg"})
    calls = []
    monkeypatch.setattr(plots.plt, "show", lambda *a, **k: calls.append(1))
    fig = _figure()
    plots._show(fig)
    assert calls == [1] and shown == []
    plt.close(fig)


def test_the_notebook_format_is_read_from_the_inline_backend():
    pytest.importorskip("matplotlib_inline")
    from matplotlib_inline.config import InlineBackend
    config = InlineBackend.instance()
    before = set(config.figure_formats)
    try:
        config.figure_formats = {"retina"}
        assert plots._inline_formats() == {"retina"}
    finally:
        config.figure_formats = before
