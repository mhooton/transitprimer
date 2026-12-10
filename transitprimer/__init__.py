"""transitprimer: transit light-curve fitting for people doing it for the
first time."""

__version__ = "0.1.3"

from .model import orbit_separation, quadratic_ld_flux, transit_flux
from .observables import (observables_to_physical, physical_to_observables,
                          max_flat_duration)
from .examples import simulated_transit, SIMULATED_TRUTH

__all__ = ["orbit_separation", "quadratic_ld_flux", "transit_flux",
           "observables_to_physical", "physical_to_observables",
           "max_flat_duration", "TransitFit", "mcmc_walkthrough",
           "simulated_transit", "SIMULATED_TRUTH"]


def __getattr__(name):
    # TransitFit needs astropy and emcee; the model functions need only numpy.
    if name == "TransitFit":
        from .fit import TransitFit
        return TransitFit
    if name == "mcmc_walkthrough":
        from .walkthrough import mcmc_walkthrough
        return mcmc_walkthrough
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
