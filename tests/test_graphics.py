"""Tests for transitprimer.graphics and transitprimer.tess.

Run from the project directory with ``python3 -m pytest -q``. Every graphic is
drawn as a still (there is no notebook here), which is also how the
documentation draws them.
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import transitprimer  # noqa: E402
from transitprimer import graphics, tess, quadratic_ld_flux  # noqa: E402
from transitprimer.graphics import (_widgets, transit, detection,  # noqa: E402
                                    observing, fitting)

pytestmark = pytest.mark.filterwarnings(
    "ignore:FigureCanvasAgg is non-interactive:UserWarning")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


STILLS = {
    "interactive_transit": lambda: graphics.interactive_transit(),
    "interactive_transit, mid-transit, everything on":
        lambda: graphics.interactive_transit(u=0.5, x=0.0, show_radii=True,
                                             show_contact_points=True),
    "interactive_transit, b definition":
        lambda: graphics.interactive_transit(x=0.3, show_b_derivation=True),
    "interactive_transit, grazing": lambda: graphics.interactive_transit(b=1.1),
    "interactive_period": lambda: graphics.interactive_period(),
    "interactive_period, part way": lambda: graphics.interactive_period(t=0.45),
    "aRs_figure": graphics.aRs_figure,
    "interactive_phasefold": lambda: graphics.interactive_phasefold(),
    "interactive_phasefold, no dayside, stages":
        lambda: graphics.interactive_phasefold(phase=0.6, show_dayside=False,
                                               show_stages=True),
    "interactive_injection": lambda: graphics.interactive_injection(),
    "interactive_injection, faint star, zoomed":
        lambda: graphics.interactive_injection(
            star="OGLE-TR-56", planet="Earth", double=True,
            yscale="Zoom to fit", xscale="One transit (6 h)"),
    "fold_figure": graphics.fold_figure,
    "wrong_period_figure": graphics.wrong_period_figure,
    "bls_animation, one frame": lambda: graphics.bls_animation(frame=8),
    "angular_ladder_figure": graphics.angular_ladder_figure,
    "duty_cycle_figure": graphics.duty_cycle_figure,
    "planck_figure": graphics.planck_figure,
    "depth_vs_wavelength_figure": graphics.depth_vs_wavelength_figure,
    "beb_explorer": lambda: graphics.beb_explorer(),
    "beb_explorer, nearby pair": lambda: graphics.beb_explorer(log_dist=0.3),
    "ephemeris_forecast_figure": graphics.ephemeris_forecast_figure,
    "mcmc_walkthrough, one stage": lambda: graphics.mcmc_walkthrough(stage=3),
}


@pytest.mark.parametrize("name", list(STILLS))
def test_every_graphic_draws_as_a_still(name):
    assert isinstance(STILLS[name](), Figure)


def test_differential_photometry_draws_two_figures():
    raw, diff = graphics.differential_photometry_figure()
    assert isinstance(raw, Figure) and isinstance(diff, Figure)


def test_differential_photometry_is_reproducible():
    a = observing._differential_photometry_data()["diff_flux_norm"]
    b = observing._differential_photometry_data()["diff_flux_norm"]
    assert np.array_equal(a, b)


def test_bls_animation_gives_html():
    html = graphics.bls_animation()
    text = getattr(html, "data", html)
    assert "<script" in text and "Animation" in text


def test_every_public_name_is_exported():
    for name in graphics.__all__:
        assert hasattr(graphics, name), name
    assert transitprimer.graphics is graphics
    assert transitprimer.tess is tess


def test_walkthrough_still_importable_from_old_places():
    from transitprimer import mcmc_walkthrough
    from transitprimer.walkthrough import mcmc_walkthrough as old
    assert mcmc_walkthrough is old is graphics.mcmc_walkthrough


# --- the interactive switch --------------------------------------------------

def test_no_notebook_means_a_still():
    assert _widgets.use_widgets(None) is False
    assert _widgets.use_widgets(False) is False


def test_asking_for_widgets_outside_a_notebook_draws_a_still(capsys):
    fig = graphics.interactive_transit(interactive=True)
    assert isinstance(fig, Figure)
    assert "drawing a still instead" in capsys.readouterr().out


def test_style_does_not_leak():
    before = plt.rcParams["font.size"]
    graphics.aRs_figure()
    assert plt.rcParams["font.size"] == before


@pytest.mark.parametrize("call", [
    lambda: graphics.interactive_injection(planet="Neptune"),
    lambda: graphics.beb_explorer(T_alpha=8000),
])
def test_button_and_slider_widgets_build_when_live(monkeypatch, call):
    pytest.importorskip("ipywidgets")
    import ipywidgets
    monkeypatch.setattr(_widgets, "use_widgets", lambda interactive: True)
    widget = call()
    assert isinstance(widget, ipywidgets.interactive)


# --- the TESS numbers ----------------------------------------------------------

def test_tess_numbers():
    assert tess.PIXEL_SCALE_ARCSEC == 21.1
    assert tess.CAMERA_FIELD_DEG == 24
    assert tess.NEB_SEARCH_RADIUS_ARCMIN == 2.5
    assert tess.SECTOR_DAYS == 27.4
    assert tess.CADENCE_S == 120
    assert tess.BAND_CENTRE_NM == 786.5
    assert tess.REFERENCE_NOISE_PPM == 300


def test_ladder_labels_come_from_tess():
    fig = graphics.angular_ladder_figure()
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert "TESS pixel\n21″" in labels
    assert "TESS camera\n24°" in labels
    assert "NEB radius\n2.5′" in labels


# --- numbers checked against the figures' original versions ---------------------

def test_injection_noise_and_snr():
    sigmas = detection._star_noise()
    assert sigmas["HD 209458"] == pytest.approx(300e-6)
    # OGLE-TR-56 is about 2037 times fainter: sqrt(2037) ~ 45 times noisier
    assert sigmas["OGLE-TR-56"] == pytest.approx(13540e-6, rel=1e-3)
    snr1, snr_all = detection._transit_snr("HD 209458", "HD 209458 b")
    assert snr1 == pytest.approx(445.5, rel=1e-3)
    assert snr_all == pytest.approx(snr1 * np.sqrt(8))
    snr1, _ = detection._transit_snr("OGLE-TR-56", "Neptune")
    assert snr1 < 3                       # below the noise


@pytest.mark.parametrize("sector_days", [25.0, tess.SECTOR_DAYS])
def test_forecast_precision(sector_days):
    # the figure was first drawn with 25-day sectors; 27.4 gives the same
    # 7 transits at a 4-day period, so the same numbers
    (one, _, s_P_1), (both, _, s_P_2) = fitting._forecast_cases(
        20.0, 2.0, 4.0, sector_days)
    assert one.size == 7
    assert s_P_1 * 24 * 60 == pytest.approx(3.780, abs=5e-4)
    assert s_P_2 * 24 * 60 == pytest.approx(0.058, abs=5e-4)


def test_duty_cycle_default_is_half():
    fig = graphics.duty_cycle_figure()
    assert "→ 50%" in fig.axes[0].get_legend().get_texts()[0].get_text()


# --- the widgets' own flux functions agree with the package model ----------------

@pytest.mark.parametrize("p", [0.01, 0.1, 0.2])
def test_uniform_flux_matches_the_model(p):
    z = np.linspace(0.0, 1.3, 400)
    assert np.allclose(transit._uniform_flux(z, p),
                       quadratic_ld_flux(z, p, 0.0, 0.0), atol=1e-9)


@pytest.mark.parametrize("p,u", [(0.05, 0.3), (0.12, 0.6), (0.2, 0.8)])
def test_linear_ld_flux_matches_the_model(p, u):
    # the widget integrates over 200 rings, so agreement is close, not exact
    z = np.linspace(0.0, 1.3, 400)
    assert np.allclose(transit._ld_flux(z, p, u),
                       quadratic_ld_flux(z, p, u, 0.0), atol=2e-4)


# --- the sweeps and the example notebooks behind the docs ------------------------

def test_still_controls_redraw_when_moved():
    seen = []
    control = _widgets._Control(value=1.0)
    control.observe(lambda change: seen.append(change["new"]), names="value")
    control.value = 1.0                   # no change, no redraw
    control.value = 2.0
    assert seen == [2.0]


@pytest.mark.parametrize("widget,slider", [
    (graphics.interactive_transit, "x/R⋆"),
    (graphics.interactive_period, "time"),
    (graphics.interactive_phasefold, "orbital phase"),
])
def test_sweep_animation(widget, slider):
    html = _widgets.sweep_html(widget, slider, frames=4, interval=100)
    frames = html.count("data:image/jpeg;base64,")
    assert frames == 4
    # the planet moves, so the frames differ
    images = [chunk.split('"')[0] for chunk in
              html.split("data:image/jpeg;base64,")[1:]]
    assert len(set(images)) == 4


EXAMPLES = pathlib.Path(__file__).resolve().parent.parent / "examples"
DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"


def test_example_notebooks_are_up_to_date():
    nbformat = pytest.importorskip("nbformat")
    sys.path.insert(0, str(EXAMPLES))
    try:
        import make_examples
    finally:
        sys.path.remove(str(EXAMPLES))
    for name, nb in make_examples.NOTEBOOKS.items():
        on_disk = nbformat.read(EXAMPLES / f"{name}.ipynb", as_version=4)
        assert on_disk == nb, f"run examples/make_examples.py ({name})"


@pytest.mark.parametrize("name", ["transit", "detection", "observing",
                                  "false_positives", "fitting"])
def test_example_notebook_runs(name):
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(EXAMPLES / f"{name}.ipynb", as_version=4)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    assert code[0].startswith('!pip install -q "transitprimer[notebook]>=0.5,<0.6"')
    namespace = {}
    for source in code[1:]:
        exec(source, namespace)           # no notebook here: stills
        plt.close("all")


def test_every_theme_page_has_a_working_colab_button():
    for page in ["transit", "detection", "observing", "false_positives",
                 "fitting"]:
        text = (DOCS / "graphics" / f"{page}.md").read_text()
        assert f"```{{colab}} {page}.ipynb" in text
        assert (EXAMPLES / f"{page}.ipynb").exists()


def test_docs_plots_go_through_eval_rst_with_their_own_filenames():
    # MyST cannot run matplotlib's plot directive itself (it lacks
    # insert_input), so each plot sits in an eval-rst block. Each such block
    # is parsed as a document of its own, which restarts the plot counter,
    # so every plot needs its own :filename-prefix: or they overwrite one
    # another's images.
    import re
    prefixes = []
    for page in sorted((DOCS / "graphics").glob("*.md")):
        text = page.read_text()
        assert "```{plot}" not in text, page.name
        n_plots = text.count(".. plot::")
        found = re.findall(r"\.\. plot::\n   :filename-prefix: (\S+)\n", text)
        assert len(found) == n_plots, page.name
        prefixes += found
    assert prefixes and len(prefixes) == len(set(prefixes))
