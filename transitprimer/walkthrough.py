"""Moved to :mod:`transitprimer.graphics.fitting` in 0.5.0; kept so that
``from transitprimer.walkthrough import mcmc_walkthrough`` still works."""

from .graphics.fitting import mcmc_walkthrough, n_stages  # noqa: F401

__all__ = ["mcmc_walkthrough", "n_stages"]
