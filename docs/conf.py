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
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "matplotlib.sphinxext.plot_directive",
]
myst_enable_extensions = ["colon_fence", "dollarmath"]
exclude_patterns = ["_build", "_generated/*.md"]
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
autodoc_member_order = "bysource"
napoleon_numpy_docstring = True

# Every figure is drawn at build time by calling the graphic, which draws a
# still because there is no notebook here.
plot_pre_code = "from transitprimer import graphics"
plot_include_source = True
plot_html_show_source_link = False
plot_html_show_formats = False
plot_formats = [("png", 100)]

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
# slider it sweeps, frames, milliseconds per frame, settings).
SWEEPS = [
    ("sweep_transit", "interactive_transit", "x/R⋆", 60, 100,
     dict(u=0.5, show_contact_points=True)),
    ("sweep_period", "interactive_period", "time", 80, 150, {}),
    ("sweep_phasefold", "interactive_phasefold", "orbital phase", 60, 180, {}),
]


def _generate(app):
    from transitprimer import graphics
    from transitprimer.graphics._widgets import sweep_html
    out = os.path.join(HERE, "_generated")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tess_table.md"), "w") as f:
        f.write(_tess_table())
    with open(os.path.join(out, "bls_animation.html"), "w") as f:
        f.write(_bls_animation_html())
    for name, widget, slider, frames, interval, settings in SWEEPS:
        html = sweep_html(getattr(graphics, widget), slider, frames=frames,
                          interval=interval, **settings)
        with open(os.path.join(out, name + ".html"), "w") as f:
            f.write(html)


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
        notebook in Colab, where the widgets run live."""
        required_arguments = 1

        def run(self):
            url = COLAB.format(ref=GIT_REF, notebook=self.arguments[0])
            html = (f'<p class="colab-button"><a href="{url}" target="_blank" '
                    f'rel="noopener"><img src="{BADGE}" alt="Open in Colab"></a>'
                    f'&nbsp; The widgets on this page run live in this '
                    f'notebook, with their sliders and buttons.</p>')
            return [nodes.raw("", html, format="html")]

    return Colab


def setup(app):
    app.connect("builder-inited", _generate)
    app.add_directive("colab", _colab_directive())
