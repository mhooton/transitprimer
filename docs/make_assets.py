"""Draw the pictures that are kept in the repository rather than drawn when the
documentation is built, because the README and GitHub need them as files:

    _static/transit.gif         the README's animation
    _static/first_fit.png       the README's fit, and its card on the front page
    _static/social_preview.png  for GitHub: Settings > General > Social preview

Run from this folder: python3 make_assets.py"""

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402
from PIL import Image                                            # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from transitprimer import (TransitFit, simulated_transit,        # noqa: E402
                           quadratic_ld_flux)
from transitprimer.graphics import _widgets, interactive_transit  # noqa: E402

STATIC = HERE / "_static"


def animation(frames=60, width=520, milliseconds=70):
    """The sweep that Play runs, as a GIF."""
    with plt.rc_context({"font.size": interactive_transit.font_size}):
        with _widgets._recording() as made:
            fig = interactive_transit(interactive=False, u=0.5,
                                      show_contact_points=True)
        position = next(c for c in made if c.description == "x/R⋆")
        pictures = []
        for x in np.linspace(position.min, position.max, frames):
            position.value = float(x)
            buffer = io.BytesIO()
            fig.savefig(buffer, dpi=2 * width / fig.get_size_inches()[0])
            picture = Image.open(buffer).convert("RGB")
            height = round(width * picture.height / picture.width)
            pictures.append(picture.resize((width, height), Image.LANCZOS))
    plt.close(fig)
    # one set of colours for every frame, so nothing flickers
    palette = pictures[frames // 2].quantize(96, dither=Image.Dither.NONE)
    pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE)
                for p in pictures]
    pictures[0].save(STATIC / "transit.gif", save_all=True, loop=0,
                     append_images=pictures[1:], optimize=True,
                     duration=[milliseconds] * (frames - 1) + [1500])


def first_fit():
    """The fit on the documentation's first page."""
    fit = TransitFit(*simulated_transit())
    fit.set_prior("t0", 2460010.2, 2460010.1, 2460010.3)
    fit.set_prior("P", 4.0, 3.99, 4.01)
    fit.set_prior("delta_F", 0.01, 0.003, 0.03)
    fit.set_prior("t_14", 2.5, 1.5, 5.0)
    fit.set_prior("t_23", 1.5, 0.1, 4.5)
    fit.run(seed=1, progress=False)
    fit.plot_fit("folded").savefig(STATIC / "first_fit.png", dpi=110)
    plt.close("all")


def social_preview():
    """1280 x 640 pixels, the size GitHub asks for."""
    ink, star, paper = "#14213d", "#fbaa4f", "#ffffff"
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=ink)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1280), ylim=(0, 640))
    ax.axis("off")
    # a limb-darkened star with a planet on it
    cx, cy, radius = 980, 400, 165
    for r in np.linspace(1, 0, 120):
        mu = np.sqrt(1 - r ** 2)
        shade = 1 - 0.35 * (1 - mu) - 0.2 * (1 - mu) ** 2
        colour = np.array(matplotlib.colors.to_rgb(star)) * shade
        ax.add_patch(plt.Circle((cx, cy), radius * r, color=colour, lw=0))
    ax.add_patch(plt.Circle((cx - 30, cy + 45), 0.13 * radius, color=ink, lw=0))
    # the light curve it makes, from the package's own model
    x = np.linspace(-1.5, 1.5, 600)
    flux = quadratic_ld_flux(np.hypot(x, 0.27), 0.13, 0.35, 0.2)
    depth = 1 - flux.min()
    ax.plot(cx + radius * x, 165 - 90 * (1 - flux) / depth, color=paper, lw=4,
            solid_capstyle="round")
    ax.text(90, 385, "transitprimer", color=paper, fontsize=58, weight="bold",
            va="center")
    ax.text(93, 285, "Learn how exoplanet transits work,\nand fit your own.",
            color=paper, fontsize=26, va="center", linespacing=1.5)
    ax.text(93, 165, "pip install transitprimer", color=star, fontsize=20,
            family="monospace", va="center")
    fig.savefig(STATIC / "social_preview.png", dpi=100, facecolor=ink)
    plt.close(fig)


if __name__ == "__main__":
    animation()
    social_preview()
    first_fit()
    for name in ("transit.gif", "first_fit.png", "social_preview.png"):
        print(f"{name:20s} {(STATIC / name).stat().st_size / 1e3:6.0f} kB")
