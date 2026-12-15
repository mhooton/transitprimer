"""Sphinx configuration for the transitprimer documentation."""

import os
import re
import sys

sys.path.insert(0, os.path.abspath(".."))
import transitprimer  # noqa: E402

project = "transitprimer"
author = "Matthew Hooton"
copyright = "2026, Matthew Hooton"
release = transitprimer.__version__
version = release

extensions = [
    "myst_nb",                      # MyST pages, and first_fit.md run as a notebook
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "sphinx_design",
    "matplotlib.sphinxext.plot_directive",
    "matplotlib.sphinxext.figmpl_directive",
]
myst_enable_extensions = ["colon_fence", "dollarmath"]
exclude_patterns = ["_build", "_generated/*.md"]
autodoc_member_order = "bysource"
toc_object_entries_show_parents = "hide"
napoleon_numpy_docstring = True

# first_fit.md is run from top to bottom during the build, so its output is
# always what the code on the page gives. An error in it fails the build.
nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_timeout = 600
nb_output_stderr = "remove"

# Where the pages live on GitHub, for the "Edit on GitHub" link.
html_context = {
    "github_user": "mhooton",
    "github_repo": "transitprimer",
    "github_version": "main",
    "doc_path": "docs",
    "default_mode": "auto",         # follow the reader's own light or dark setting
}
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "logo": {"text": "transitprimer", "image_light": "_static/logo.svg",
             "image_dark": "_static/logo.svg", "alt_text": "transitprimer"},
    "github_url": "https://github.com/mhooton/transitprimer",
    "icon_links": [{"name": "PyPI", "icon": "fa-brands fa-python",
                    "url": "https://pypi.org/project/transitprimer/"}],
    "use_edit_page_button": True,
    "header_links_before_dropdown": 7,
    "show_toc_level": 2,
    "footer_start": ["copyright"],
    "footer_end": [],
    "pygments_light_style": "a11y-high-contrast-light",
    "pygments_dark_style": "a11y-high-contrast-dark",
}
html_title = "transitprimer"
html_favicon = "_static/logo.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["enlarge.js"]
html_show_sourcelink = False
html_sidebars = {"first_fit": [], "guide": [], "api": [], "validation": [],
                 "changelog": [], "about": []}
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")

# Every figure is drawn at build time by calling the graphic, which draws a
# still because there is no notebook here.
plot_pre_code = "from transitprimer import graphics"
plot_include_source = True
plot_html_show_source_link = False
plot_html_show_formats = False
plot_formats = [("png", 100)]
plot_srcset = ["2.0x"]              # sharp on high-resolution screens

HERE = os.path.dirname(os.path.abspath(__file__))


def _tess_table():
    """The table on the "Using TESS" page, read from transitprimer/tess.py so
    it can never drift from the code."""
    from transitprimer import tess
    src = open(tess.__file__).read()
    rows = ["| Name | Value | What it is |", "|---|---|---|"]
    for comment, name in re.findall(r"((?:#: .*\n)+)(\w+) = ", src):
        text = " ".join(line[3:].strip() for line in comment.splitlines())
        rows.append(f"| `{name}` | {getattr(tess, name)} | {text} |")
    return "\n".join(rows) + "\n"


def _bls_animation_html():
    from transitprimer.graphics import bls_animation
    result = bls_animation()
    return getattr(result, "data", result)


# The Play sweeps of the widgets, replayed as animations: (file name, widget,
# slider it sweeps, frames, milliseconds per frame, settings, description).
SWEEPS = [
    ("sweep_transit", "interactive_transit", "x/R⋆", 60, 100,
     dict(u=0.5, show_contact_points=True),
     "Animation of a planet crossing its star from left to right, with the "
     "light curve drawn beneath it as it goes."),
    ("sweep_period", "interactive_period", "time", 80, 150, {},
     "Animation of a planet going round its star, with the light curve "
     "beneath dipping each time it passes in front."),
    ("sweep_phasefold", "interactive_phasefold", "orbital phase", 60, 180, {},
     "Animation of a planet going once round its star, showing the transit, "
     "the planet's changing phases and the secondary eclipse."),
]
BLS_DESCRIPTION = ("Animation of a box-least-squares search: the best box for "
                   "each trial period above, and the periodogram growing below.")

# The gallery's small pictures: (graphic, settings). One for each graphic.
THUMBNAILS = [
    ("interactive_transit", dict(x=0.0, u=0.5, show_contact_points=True)),
    ("interactive_period", {}),
    ("aRs_figure", {}),
    ("interactive_phasefold", dict(phase=0.6, show_stages=True)),
    ("interactive_injection", {}),
    ("fold_figure", {}),
    ("wrong_period_figure", {}),
    ("bls_animation", dict(frame=14)),
    ("angular_ladder_figure", {}),
    ("duty_cycle_figure", {}),
    ("differential_photometry_figure", {}),
    ("planck_figure", {}),
    ("depth_vs_wavelength_figure", {}),
    ("beb_explorer", {}),
    ("mcmc_walkthrough", dict(stage=3)),
    ("ephemeris_forecast_figure", {}),
]


def _with_alt(html, text):
    """The animation, with its picture described for screen readers."""
    html, n = re.subn(r"<img id=", f'<img alt="{text}" id=', html)
    assert n == 1, "expected one picture in the animation"
    return html


def _thumbnail(graphic, settings, path):
    import matplotlib.pyplot as plt
    result = graphic(**settings)
    fig = result[-1] if isinstance(result, tuple) else result
    width = fig.get_size_inches()[0]
    fig.savefig(path, dpi=640 / width, bbox_inches="tight")
    plt.close("all")


def _generate(app):
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
    from transitprimer import graphics
    from transitprimer.graphics._widgets import sweep_html
    out = os.path.join(HERE, "_generated")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tess_table.md"), "w") as f:
        f.write(_tess_table())
    with open(os.path.join(out, "bls_animation.html"), "w") as f:
        f.write(_with_alt(_bls_animation_html(), BLS_DESCRIPTION))
    for name, widget, slider, frames, interval, settings, text in SWEEPS:
        html = sweep_html(getattr(graphics, widget), slider, frames=frames,
                          interval=interval, **settings)
        with open(os.path.join(out, name + ".html"), "w") as f:
            f.write(_with_alt(html, text))
    for name, settings in THUMBNAILS:
        _thumbnail(getattr(graphics, name), settings,
                   os.path.join(out, f"thumb_{name}.png"))


# "Open in Colab" buttons. Each opens the theme's example notebook from the
# GitHub repository, at the same branch or tag as the documentation being read.
GIT_REF = os.environ.get("READTHEDOCS_GIT_IDENTIFIER", "main")
COLAB = ("https://colab.research.google.com/github/mhooton/transitprimer/"
         "blob/{ref}/examples/{notebook}")
BADGE = "https://colab.research.google.com/assets/colab-badge.svg"


def _colab_directive():
    from docutils import nodes
    from docutils.parsers.rst import Directive

    class Colab(Directive):
        """``{colab} transit.ipynb``: a button that opens that example
        notebook in Colab, where the widgets run live. Text in the block
        replaces the sentence beside the button."""
        required_arguments = 1
        has_content = True

        def run(self):
            url = COLAB.format(ref=GIT_REF, notebook=self.arguments[0])
            text = " ".join(self.content) or (
                "The widgets on this page run live in this notebook, with "
                "their sliders and buttons.")
            html = (f'<p class="colab-button"><a href="{url}" target="_blank" '
                    f'rel="noopener"><img src="{BADGE}" alt="Open in Colab"></a>'
                    f'<span>{text}</span></p>')
            return [nodes.raw("", html, format="html")]

    return Colab


def setup(app):
    app.connect("builder-inited", _generate)
    app.add_directive("colab", _colab_directive())
