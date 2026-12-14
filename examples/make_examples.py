"""Write the example notebooks behind the documentation's "Open in Colab"
buttons, one per theme. Run from this folder: python3 make_examples.py"""

import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

PIN = "transitprimer[notebook]>=0.5,<0.6"
DOCS = "https://transitprimer.readthedocs.io"

INSTALL = new_code_cell(f'!pip install -q "{PIN}"')


PLAY_NOTE = ("\n\nEach widget with a Play button closes the previous one when "
             "it starts, to save memory, so if an earlier one stops "
             "responding, run its cell again.")


def intro(title, question, page, note=""):
    text = (f"# {title}\n\n*{question}*\n\n"
            f"The graphics from [this page of the `transitprimer` "
            f"documentation]({DOCS}/en/latest/graphics/{page}.html), live. "
            f"Run the cell below first: it installs the package, which takes "
            f"about half a minute." + note)
    return new_markdown_cell(text)


def notebook(title, question, page, note, cells):
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                 "language": "python"}
    nb.metadata["colab"] = {"provenance": []}
    nb.cells = [intro(title, question, page, note), INSTALL]
    for markdown, code in cells:
        nb.cells += [new_markdown_cell(markdown), new_code_cell(code)]
    for i, cell in enumerate(nb.cells):   # fixed ids: regenerating changes nothing
        cell.id = f"cell-{i}"
    return nb


NOTEBOOKS = {
    "transit": notebook(
        "The transit", "What does a transiting planet do to the light we see?",
        "transit", PLAY_NOTE, [
            ("## A transit, step by step\n\nSet the planet's size, the impact "
             "parameter *b* and the limb darkening *u*, then press Play.",
             "from transitprimer.graphics import interactive_transit\n"
             "interactive_transit()"),
            ("## Period and epoch",
             "from transitprimer.graphics import interactive_period\n"
             "interactive_period()"),
            ("## How a/R\\* is linked to the light curve",
             "from transitprimer.graphics import aRs_figure\n"
             "aRs_figure();"),
            ("## A whole orbit\n\nTry switching the day side off, and "
             "showing the stages.",
             "from transitprimer.graphics import interactive_phasefold\n"
             "interactive_phasefold()"),
        ]),
    "detection": notebook(
        "Finding transits", "How is a transit found in TESS data?",
        "detection", "", [
            ("## Could TESS see it?\n\nSwitch star and planet, and double the "
             "observing time. Which planets does the faint star hide?",
             "from transitprimer.graphics import interactive_injection\n"
             "interactive_injection()"),
            ("## Folding a light curve",
             "from transitprimer.graphics import fold_figure, wrong_period_figure\n"
             "fold_figure();\n"
             "wrong_period_figure(wrong_period=3.0);"),
            ("## A box-least-squares search",
             "from transitprimer.graphics import bls_animation\n"
             "bls_animation()"),
        ]),
    "observing": notebook(
        "Observing", "How is the light measured?", "observing", "", [
            ("## The angular ladder",
             "from transitprimer.graphics import angular_ladder_figure\n"
             "angular_ladder_figure();"),
            ("## Duty cycle\n\nTry a camera with less dead time per frame.",
             "from transitprimer.graphics import duty_cycle_figure\n"
             "duty_cycle_figure(exposure=26.0, dead_time=25.6);"),
            ("## Differential photometry",
             "from transitprimer.graphics import differential_photometry_figure\n"
             "differential_photometry_figure();"),
        ]),
    "false_positives": notebook(
        "False positives", "Is it really a planet, and on that star?",
        "false_positives", "", [
            ("## Where stars give out their light",
             "from transitprimer.graphics import planck_figure\n"
             "planck_figure();"),
            ("## Depth against wavelength",
             "from transitprimer.graphics import depth_vs_wavelength_figure\n"
             "depth_vs_wavelength_figure();"),
            ("## Change the stars\n\nWhen does the blend stop looking "
             "chromatic?",
             "from transitprimer.graphics import beb_explorer\n"
             "beb_explorer()"),
        ]),
    "fitting": notebook(
        "Fitting", "What does a fit tell you, and for how long?", "fitting",
        "", [
            ("## How an MCMC walker moves\n\nStep through with *Next* and "
             "*Back*.",
             "from transitprimer.graphics import mcmc_walkthrough\n"
             "mcmc_walkthrough()"),
            ("## How fast a prediction goes stale\n\nTry a longer gap between "
             "sectors, or a less precise transit time.",
             "from transitprimer.graphics import ephemeris_forecast_figure\n"
             "ephemeris_forecast_figure(sigma_t_minutes=20.0, gap_years=2.0);"),
        ]),
}

if __name__ == "__main__":
    for name, nb in NOTEBOOKS.items():
        nbformat.validate(nb)
        nbformat.write(nb, f"{name}.ipynb")
        print("wrote", f"{name}.ipynb")
