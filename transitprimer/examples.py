"""A simulated light curve with a known answer, for a first fit."""

import numpy as np

from .model import transit_flux
from .observables import observables_to_physical

__all__ = ["simulated_transit", "SIMULATED_TRUTH"]

# The true values behind simulated_transit(). The transit has the same shape
# as the one in mcmc_walkthrough(). Durations in hours, times in days.
SIMULATED_TRUTH = {"t0": 2460010.2, "P": 4.0, "delta_F": 0.0100,
                   "t_14": 2.6, "t_23": 1.6, "u1": 0.35, "u2": 0.20}
_SIGMA = 1200e-6
_START, _DAYS, _CADENCE_MIN = 2460000.0, 20.0, 5.0


def simulated_transit(seed=7):
    """A made-up star with a made-up planet: (time, flux, flux_err).

    Twenty days of measurements every five minutes, containing five transits,
    with noise added. Because the planet is invented, the true value of every
    parameter is known (SIMULATED_TRUTH), which is what makes this a good
    first test of a fit: you can check the answer.
    """
    truth = SIMULATED_TRUTH
    time = _START + np.arange(0.0, _DAYS, _CADENCE_MIN / 1440.0)
    k, _, a_rs, inc = observables_to_physical(
        truth["delta_F"], truth["t_14"] / 24.0, truth["t_23"] / 24.0, truth["P"])
    flux = transit_flux(time, truth["t0"], truth["P"], k, a_rs, inc,
                        truth["u1"], truth["u2"])
    rng = np.random.default_rng(seed)
    flux = flux + _SIGMA * rng.standard_normal(time.size)
    return time, flux, np.full(time.size, _SIGMA)
