"""Teaching graphics: figures and widgets about transits and about finding
planets with TESS, grouped by the question each one answers.

- :mod:`~transitprimer.graphics.transit`: what does a transiting planet do to
  the light we see?
- :mod:`~transitprimer.graphics.detection`: how is a transit found in TESS data?
- :mod:`~transitprimer.graphics.observing`: how is the light measured?
- :mod:`~transitprimer.graphics.false_positives`: is it really a planet, and on
  that star?
- :mod:`~transitprimer.graphics.fitting`: what does a fit tell you, and for how
  long?

Every widget shows its controls in a notebook and draws a still anywhere else
(pass ``interactive=False`` for the still). Every graphic is also importable
from here directly, e.g. ``from transitprimer.graphics import
interactive_transit``. The TESS numbers they use are in
:mod:`transitprimer.tess`.
"""

from . import transit, detection, observing, false_positives, fitting
from .transit import (interactive_transit, interactive_period, aRs_figure,
                      interactive_phasefold)
from .detection import (interactive_injection, fold_figure,
                        wrong_period_figure, bls_animation)
from .observing import (angular_ladder_figure, duty_cycle_figure,
                        differential_photometry_figure)
from .false_positives import (planck_figure, depth_vs_wavelength_figure,
                              beb_explorer)
from .fitting import mcmc_walkthrough, ephemeris_forecast_figure

__all__ = ["transit", "detection", "observing", "false_positives", "fitting",
           "interactive_transit", "interactive_period", "aRs_figure",
           "interactive_phasefold",
           "interactive_injection", "fold_figure", "wrong_period_figure",
           "bls_animation",
           "angular_ladder_figure", "duty_cycle_figure",
           "differential_photometry_figure",
           "planck_figure", "depth_vs_wavelength_figure", "beb_explorer",
           "mcmc_walkthrough", "ephemeris_forecast_figure"]
