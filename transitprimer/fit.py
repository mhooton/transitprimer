"""TransitFit: fit a transit light curve by MCMC.

You describe the transit in the quantities you can read off a light curve
(depth, total duration, flat-bottom duration, period and mid-transit time),
together with two limb-darkening coefficients and two terms that describe the
data rather than the planet (a flux offset and a scaling of the error bars).
Your starting values and limits are given in those quantities, and the
results come back in them.

One thing happens behind the scenes. The walkers do not step in the
flat-bottom duration t_23 but in the impact parameter b, which describes the
same thing: how far from the star's centre the planet crosses. They are
equivalent descriptions, but a prior that is flat in one is not flat in the
other, and a flat prior on t_23 quietly prefers transits near the star's
edge (high b) whenever the data cannot tell. A flat prior on b says that
every tilt of the orbit is equally likely, which is how orbits are tilted in
nature. Your limits on t_23 still apply exactly: a step whose t_23 falls
outside them is rejected.
"""

import csv

import numpy as np
import astropy.units as u

from .model import transit_flux
from .observables import (observables_to_physical, max_flat_duration,
                          b_from_t23, t23_from_b, orbit_from_b)

__all__ = ["TransitFit"]

# name, unit, plot label, one-line description
_PARAMS = [
    ("t0", u.day, r"$t_0$", "mid-transit time (BJD)"),
    ("P", u.day, r"$P$", "orbital period"),
    ("delta_F", u.dimensionless_unscaled, r"$\Delta F$",
     "transit depth without limb darkening, (Rp/R*)^2"),
    ("t_14", u.hour, r"$t_{14}$", "total duration, first to fourth contact"),
    ("t_23", u.hour, r"$t_{23}$", "flat-bottom duration, second to third contact"),
    ("u1", u.dimensionless_unscaled, r"$u_1$", "limb darkening, linear term"),
    ("u2", u.dimensionless_unscaled, r"$u_2$", "limb darkening, quadratic term"),
    ("offset", u.dimensionless_unscaled, "offset",
     "flux offset of the out-of-transit level from 1"),
    ("error_scale", u.dimensionless_unscaled, "error scale",
     "factor multiplying every error bar"),
]
NAMES = [p[0] for p in _PARAMS]
UNITS = {p[0]: p[1] for p in _PARAMS}
LABELS = {p[0]: p[2] for p in _PARAMS}
DESCRIPTIONS = {p[0]: p[3] for p in _PARAMS}

# Priors you must set yourself, and the ones that come with defaults.
REQUIRED = ["t0", "P", "delta_F", "t_14", "t_23"]
_DEFAULTS = {
    "u1": (0.3, 0.0, 1.0),
    "u2": (0.2, -0.5, 1.0),
    "offset": (0.0, -0.01, 0.01),
    "error_scale": (1.0, 0.2, 5.0),
}
_HOURS = 24.0
# Where t_23 sits in the parameter vector. The walkers hold b in this place.
_B = 4
_B_PARAM = ("b", u.dimensionless_unscaled, r"$b$",
            "impact parameter (what the walkers step in, in place of t_23)")
# What a priors table shows in the cells left for you to fill in.
PLACEHOLDERS = ("<VALUE>", "<LOWER>", "<UPPER>")


def _as_number(name, value, unit=None):
    """Turn a number, astropy Quantity or astropy Time into a plain float in
    the parameter's own unit."""
    if value is None:
        return None
    unit = UNITS[name] if unit is None else unit
    if hasattr(value, "jd") and not hasattr(value, "unit"):
        return float(value.jd)                       # astropy Time
    if hasattr(value, "unit"):
        try:
            return float(value.to_value(unit))
        except u.UnitConversionError:
            raise ValueError(
                f"{name} needs a value in {unit or 'no unit'}; "
                f"you gave one in {value.unit}.") from None
    return float(value)


def _draw(spec, size, rng, unit, what):
    """Random values for a measured quantity given as a single value,
    (value, uncertainty) or (value, minus, plus). Draws are Gaussian (two
    half-Gaussians if the uncertainties differ) and always positive."""
    if isinstance(spec, u.Quantity):
        spec = tuple(spec) if spec.shape else (spec,)
    elif not isinstance(spec, (tuple, list, np.ndarray)):
        spec = (spec,)
    numbers = [float(x.to_value(unit)) if hasattr(x, "unit") else float(x)
               for x in spec]
    if len(numbers) == 1:
        return np.full(size, numbers[0])
    if len(numbers) == 2:
        value, minus, plus = numbers[0], numbers[1], numbers[1]
    elif len(numbers) == 3:
        value, minus, plus = numbers
    else:
        raise ValueError(f"{what} takes a value, (value, uncertainty) or "
                         f"(value, minus, plus).")
    if value <= 0 or minus < 0 or plus < 0:
        raise ValueError(f"{what} must be positive, with uncertainties that "
                         f"are not negative.")
    out = np.empty(size)
    todo = np.ones(size, dtype=bool)
    while todo.any():
        z = rng.standard_normal(int(todo.sum()))
        out[todo] = value + np.where(z < 0, minus, plus) * z
        todo = out <= 0
    return out


def _rounded(median, minus, plus):
    """Median and its two uncertainties as text, to two significant figures
    of the smaller uncertainty, so a table never hides the digits that
    matter (a mid-transit time, say) or prints ones that do not."""
    smallest = min(abs(minus), abs(plus))
    if not np.isfinite(smallest) or smallest <= 0:
        return f"{median:.6g}", f"{minus:.2g}", f"{plus:.2g}"
    decimals = max(0, 1 - int(np.floor(np.log10(smallest))))
    return (f"{median:.{decimals}f}", f"{minus:.{decimals}f}",
            f"{plus:.{decimals}f}")


class TransitFit:
    """A transit fit for one light curve, or for several light curves of
    the same star.

    Typical use::

        fit = TransitFit.from_csv("lightcurve.csv")
        fit.set_prior("delta_F", value=0.015, lower=0.005, upper=0.03)
        ...                                  # t0, P, t_14, t_23 likewise
        fit.check()
        fit.run()
        fit.summary()

    Several light curves (``TransitFit.from_csvs``, or the ``sector``
    argument) share the transit and the limb darkening, because those belong
    to the planet and the star. Each light curve gets its own ``offset`` and
    ``error_scale``, because those belong to the observation: they are named
    ``offset_<name>`` and ``error_scale_<name>``.

    Parameters
    ----------
    time : array
        Times of the measurements, in days (usually BJD).
    flux : array
        Brightness of the star, normalised to about 1 outside the transits.
    flux_err : array
        Uncertainty of each flux. Points where any of the three is missing or
        not a number are left out.
    sector : array of str, optional
        Which light curve each point belongs to, when there are several.
    """

    def __init__(self, time, flux, flux_err, sector=None):
        time = np.asarray(getattr(time, "value", time), dtype=float)
        flux = np.asarray(getattr(flux, "value", flux), dtype=float)
        flux_err = np.asarray(getattr(flux_err, "value", flux_err), dtype=float)
        if not (time.shape == flux.shape == flux_err.shape) or time.ndim != 1:
            raise ValueError("time, flux and flux_err must be 1-D arrays of "
                             "the same length.")
        good = np.isfinite(time) & np.isfinite(flux) & np.isfinite(flux_err) \
            & (flux_err > 0)
        order = np.argsort(time[good])
        self.time = time[good][order]
        self.flux = flux[good][order]
        self.flux_err = flux_err[good][order]
        self.n_dropped = int(time.size - good.sum())

        # Which light curve each point belongs to. One light curve is the
        # usual case, and then the parameter names are exactly NAMES.
        if sector is None:
            self.sector_names = [None]
            self.sector_index = np.zeros(self.time.size, dtype=int)
        else:
            sector = np.asarray(sector).astype(str)
            if sector.shape != time.shape:
                raise ValueError("sector must give one name per data point.")
            sector = sector[good][order]
            names = list(dict.fromkeys(sector))          # in time order
            if len(names) == 1:
                self.sector_names = [None]
                self.sector_index = np.zeros(self.time.size, dtype=int)
            else:
                self.sector_names = names
                self.sector_index = np.array([names.index(x) for x in sector])
        self.n_sectors = len(self.sector_names)

        shared = [p for p in _PARAMS if p[0] not in ("offset", "error_scale")]
        own = {p[0]: p for p in _PARAMS if p[0] in ("offset", "error_scale")}
        params = list(shared)
        for name in self.sector_names:
            for key in ("offset", "error_scale"):
                _, unit, label, text = own[key]
                if name is None:
                    params.append((key, unit, label, text))
                else:
                    params.append((f"{key}_{name}", unit, f"{label} {name}",
                                   f"{text} ({name})"))
        self.names = [p[0] for p in params]
        # what the walkers step in: the same, with b in place of t_23
        self.sampled_names = list(self.names)
        self.sampled_names[_B] = _B_PARAM[0]
        self.units = {p[0]: p[1] for p in params + [_B_PARAM]}
        self.labels = {p[0]: p[2] for p in params + [_B_PARAM]}
        self.descriptions = {p[0]: p[3] for p in params + [_B_PARAM]}
        self._i_offset = np.array([i for i, n in enumerate(self.names)
                                   if n.startswith("offset")])
        self._i_scale = np.array([i for i, n in enumerate(self.names)
                                  if n.startswith("error_scale")])

        self._priors = {name: None for name in REQUIRED}
        for name in self.names[5:]:
            key = "offset" if name.startswith("offset") else \
                "error_scale" if name.startswith("error_scale") else name
            self._priors[name] = tuple(_DEFAULTS[key])
        self._fit_mask = np.ones(self.time.size, dtype=bool)   # points the fit uses
        self._fit_sector = self.sector_index
        self.chain = None        # (steps, walkers, parameters), set by run()
        self.sampled_chain = None    # the same steps, with b in place of t_23
        self.log_prob_chain = None
        self.burn = None

    # ------------------------------------------------------------------ data
    @classmethod
    def from_csv(cls, path):
        """Read a light curve from a file.

        Parameters
        ----------
        path : str or path
            A comma-separated file with the columns time, flux, flux_err. A
            header line is fine, with or without a leading ``#``.

        Returns
        -------
        TransitFit
        """
        try:
            data = np.loadtxt(path, delimiter=",", comments="#")
        except ValueError:
            data = np.loadtxt(path, delimiter=",", comments="#", skiprows=1)
        if data.ndim != 2 or data.shape[1] < 3:
            raise ValueError(f"{path} needs three columns: time, flux, flux_err.")
        return cls(data[:, 0], data[:, 1], data[:, 2])

    @classmethod
    def from_csvs(cls, paths):
        """Read several light curves of the same star.

        Parameters
        ----------
        paths : dict or list
            ``{name: path}``, each path a file like the one :meth:`from_csv`
            reads. With a list of paths, each file's name without its
            extension is used as its name. The names appear in the parameter
            names, as ``offset_<name>`` and ``error_scale_<name>``.

        Returns
        -------
        TransitFit
        """
        import os
        if not isinstance(paths, dict):
            paths = {os.path.splitext(os.path.basename(str(p)))[0]: p
                     for p in paths}
        if not paths:
            raise ValueError("Give at least one light curve.")
        parts, names = [], []
        for name, path in paths.items():
            one = cls.from_csv(path)
            parts.append((one.time, one.flux, one.flux_err))
            names.append(np.full(one.time.size, str(name)))
        time, flux, flux_err = (np.concatenate(x) for x in zip(*parts))
        return cls(time, flux, flux_err, sector=np.concatenate(names))

    # ---------------------------------------------------------------- priors
    def set_prior(self, name, value, lower, upper):
        """Set the starting value and the allowed range of one parameter.

        Parameters
        ----------
        name : str
            One of ``t0``, ``P``, ``delta_F``, ``t_14``, ``t_23``, ``u1``,
            ``u2``, ``offset`` and ``error_scale``. The first five have no
            default, so you must set them.
        value : float or astropy Quantity
            Where the fit starts.
        lower, upper : float or astropy Quantity
            The range the fit may explore.

        Notes
        -----
        Plain numbers are in days for ``t0`` and ``P`` and in hours for
        ``t_14`` and ``t_23``. astropy Quantities are converted for you.

        Your limits on ``t_23`` are kept exactly, but between them the fit
        treats every impact parameter b as equally likely, not every value of
        ``t_23``.

        A transit normally needs ``t_23`` above zero. Give ``t_23`` a negative
        lower bound and the fit also explores grazing transits, where the
        planet never moves fully onto the star: those are the negative values.
        The further below zero the bound, the slighter the grazes it allows.
        """
        if name in ("offset", "error_scale") and name not in self.names:
            # several light curves: the same prior for each one's own term
            for own in self.names:
                if own.startswith(name + "_"):
                    self.set_prior(own, value, lower, upper)
            return self
        if name not in self.names:
            raise KeyError(f"'{name}' is not a parameter. Choose from: "
                           + ", ".join(self.names))
        self._priors[name] = tuple(_as_number(name, x, self.units[name])
                                   for x in (value, lower, upper))
        return self

    def set_priors_from_csv(self, path, filled=None):
        """Set priors from a table, with your own numbers for its blanks.

        Parameters
        ----------
        path : str or path
            A comma-separated file with the columns name, value, lower, upper
            and one row per parameter. A cell holds a number or a placeholder:
            ``<VALUE>``, ``<LOWER>`` or ``<UPPER>``.
        filled : dict, optional
            The rows that have placeholders, as
            ``{name: {"value": ..., "lower": ..., "upper": ...}}`` or
            ``{name: (value, lower, upper)}``. Entries left as None are
            ignored.

        Returns
        -------
        list of str
            The names of the rows you were asked to set.

        Raises
        ------
        ValueError
            If ``filled`` does not cover exactly the rows the file leaves
            open. The message lists what is missing and what should have been
            left alone, and nothing is set.
        """
        with open(path, newline="") as handle:
            rows = [{(k or "").strip().lstrip("#").strip(): (v or "").strip()
                     for k, v in row.items()} for row in csv.DictReader(handle)]
        fields = ("value", "lower", "upper")
        if not rows or any(f not in rows[0] for f in ("name",) + fields):
            raise ValueError(f"{path} needs the columns name, value, lower, "
                             f"upper.")
        table = {row["name"]: [row[f] for f in fields] for row in rows}
        unknown = [name for name in table if name not in self.names
                   and name not in ("offset", "error_scale")]
        if unknown:
            raise ValueError(f"{path} has rows that are not parameters: "
                             + ", ".join(unknown))
        needed = [name for name, cells in table.items()
                  if any(c in PLACEHOLDERS or c == "" for c in cells)]

        supplied = {}
        for name, entry in (filled or {}).items():
            if isinstance(entry, dict):
                entry = [entry.get(f) for f in fields]
            entry = list(entry)
            if any(x is not None for x in entry):
                supplied[name] = entry
        problems = []
        for name in needed:
            entry = supplied.get(name, [None, None, None])
            missing = [f for f, x in zip(fields, entry) if x is None]
            if missing:
                problems.append(f"   - {name}: still needs {', '.join(missing)}")
        for name in sorted(set(supplied) - set(needed)):
            problems.append(f"   - {name}: is already set in your file, so "
                            f"leave it as None")
        if problems:
            raise ValueError("\n".join(problems))

        for name, cells in table.items():
            if name in needed:
                self.set_prior(name, *supplied[name])
            else:
                self.set_prior(name, *(float(c) for c in cells))
        return needed

    @property
    def priors(self):
        """The current priors, as ``{name: (value, lower, upper)}``."""
        return dict(self._priors)

    @property
    def grazing(self):
        """True if the priors let ``t_23`` go negative, so that grazing
        transits are explored."""
        prior = self._priors["t_23"]
        return bool(prior is not None and prior[1] is not None
                    and prior[1] < 0.0)

    def _prior_arrays(self):
        missing = [n for n in self.names if self._priors[n] is None
                   or any(x is None for x in self._priors[n])]
        if missing:
            raise ValueError("Set a prior for: " + ", ".join(missing)
                             + "  (use fit.set_prior)")
        table = np.array([self._priors[n] for n in self.names], dtype=float)
        return table[:, 0], table[:, 1], table[:, 2]

    # ----------------------------------------------------------------- model
    def _physical(self, theta):
        """(k, b, a_rs, inc_deg) for a parameter vector, or None if the
        observables do not describe a real transit."""
        k, b, a_rs, inc = observables_to_physical(
            theta[2], theta[3] / _HOURS, theta[4] / _HOURS, theta[1],
            grazing=self.grazing)
        if not np.isfinite(a_rs):
            return None
        return k, b, a_rs, inc

    def _sector_of(self, time):
        """Which light curve each time belongs to: that of the nearest
        data point."""
        if self.n_sectors == 1:
            return np.zeros(np.shape(time), dtype=int)
        time = np.asarray(time, dtype=float)
        right = np.clip(np.searchsorted(self.time, time), 1, self.time.size - 1)
        nearer_left = time - self.time[right - 1] < self.time[right] - time
        return self.sector_index[np.where(nearer_left, right - 1, right)]

    def transit_only(self, theta, time=None):
        """The model transit with no offset: flux 1 outside the transits.

        Parameters
        ----------
        theta : array
            One value per parameter, in the order of ``fit.names``.
        time : array, optional
            Times to evaluate it at; your data's own if not given.

        Returns
        -------
        ndarray
        """
        physical = self._physical(theta)
        if physical is None:
            raise ValueError("These values do not describe a real transit.")
        k, _, a_rs, inc = physical
        time = self.time if time is None else np.asarray(time, dtype=float)
        return transit_flux(time, theta[0], theta[1], k, a_rs, inc,
                            theta[5], theta[6])

    def offsets(self, theta, time=None):
        """The flux offset that applies at each time (each light curve has
        its own).

        Parameters
        ----------
        theta : array
            One value per parameter, in the order of ``fit.names``.
        time : array, optional
            Times to evaluate it at; your data's own if not given.

        Returns
        -------
        ndarray
        """
        theta = np.asarray(theta, dtype=float)
        sector = self.sector_index if time is None else self._sector_of(time)
        return theta[self._i_offset][sector]

    def model_flux(self, theta, time=None):
        """The model light curve, each light curve's own offset included.

        Parameters
        ----------
        theta : array
            One value per parameter, in the order of ``fit.names``.
        time : array, optional
            Times to evaluate it at; your data's own if not given.

        Returns
        -------
        ndarray
        """
        return self.transit_only(theta, time) + self.offsets(theta, time)

    def log_prior(self, theta, lower, upper):
        """0 if your priors allow this parameter vector, -inf if not.

        This is the "where" of the prior: your limits, a star that is bright
        everywhere, and a real transit. Its "how likely" is flat in what the
        walkers step in, ``b`` rather than ``t_23``.

        Parameters
        ----------
        theta, lower, upper : array
            The parameter values and their limits, in the order of
            ``fit.names``.
        """
        if np.any(theta < lower) or np.any(theta > upper):
            return -np.inf
        u1, u2 = theta[5], theta[6]
        # the star must be bright everywhere and brightest at the centre
        if u1 < 0.0 or u1 + u2 > 1.0 or u1 + 2.0 * u2 < 0.0:
            return -np.inf
        if self._physical(theta) is None:
            return -np.inf
        return 0.0

    def _log_likelihood(self, theta, physical):
        """How well the model with these parameters matches the data, for
        Gaussian errors scaled by ``error_scale``."""
        k, _, a_rs, inc = physical
        use, sector = self._fit_mask, self._fit_sector
        sigma = theta[self._i_scale][sector] * self.flux_err[use]
        model = transit_flux(self.time[use], theta[0], theta[1], k, a_rs, inc,
                             theta[5], theta[6]) + theta[self._i_offset][sector]
        resid = self.flux[use] - model
        return -0.5 * np.sum((resid / sigma) ** 2
                             + np.log(2.0 * np.pi * sigma ** 2))

    def log_probability(self, theta, lower, upper):
        """Log-likelihood of a parameter vector where your priors allow it,
        -inf where they do not.

        Parameters
        ----------
        theta, lower, upper : array
            The parameter values and their limits, in the order of
            ``fit.names`` (with ``t_23``).
        """
        if not np.isfinite(self.log_prior(theta, lower, upper)):
            return -np.inf
        return self._log_likelihood(theta, self._physical(theta))

    # ------------------------------------------- what the walkers step in
    def _to_sampled(self, theta):
        """Parameter vectors with t_23 replaced by b (works on a whole
        chain too). NaN where t_23 describes no transit."""
        x = np.array(theta, dtype=float)
        x[..., _B] = b_from_t23(x[..., 2], x[..., 3] / _HOURS,
                                x[..., _B] / _HOURS, x[..., 1],
                                grazing=self.grazing)
        return x

    def _to_observables(self, x):
        """The reverse: b replaced by t_23, in hours."""
        theta = np.array(x, dtype=float)
        theta[..., _B] = t23_from_b(theta[..., 2], theta[..., 3] / _HOURS,
                                    theta[..., _B], theta[..., 1],
                                    grazing=self.grazing) * _HOURS
        return theta

    def _from_sampled(self, x, lower, upper):
        """(theta, physical) for a point the walkers visit, or None if your
        priors rule it out. theta has t_23 in place of b, so your limits on
        t_23 are checked exactly."""
        P, dF, t14, b = x[1], x[2], x[3] / _HOURS, x[_B]
        k, a_rs, inc = orbit_from_b(dF, t14, b, P)
        if not np.isfinite(a_rs):
            return None
        theta = np.array(x, dtype=float)
        theta[_B] = t23_from_b(dF, t14, b, P, grazing=self.grazing) * _HOURS
        if not np.isfinite(theta[_B]) \
                or not np.isfinite(self.log_prior(theta, lower, upper)):
            return None
        return theta, (k, b, a_rs, inc)

    def _log_probability_sampled(self, x, lower, upper):
        """What the walkers climb: the log-likelihood, with a prior that is
        flat in b (and in every other parameter) inside your limits."""
        point = self._from_sampled(x, lower, upper)
        if point is None:
            return -np.inf
        return self._log_likelihood(*point)

    # ---------------------------------------------------------------- checks
    def _dip_report(self, start, shift=0.0):
        """Does the data actually dip where these values put the transits?

        Compares the flux in the middle of each predicted transit with the flux
        just outside it. Returns (folded_dip, folded_error, hit, missed), the
        last two being lists of transit numbers; a transit is only judged when
        one transit on its own is clear enough to judge.
        """
        t0, P, t14 = start[0] + shift, start[1], start[3] / _HOURS
        orbit = np.round((self.time - t0) / P).astype(int)
        dt = np.abs(self.time - t0 - orbit * P)
        core = dt < 0.3 * t14
        flank = (dt > 0.75 * t14) & (dt < 1.75 * t14)
        if core.sum() < 5 or flank.sum() < 5:
            return None

        def dip(c, f):
            depth = self.flux[f].mean() - self.flux[c].mean()
            error = np.hypot(self.flux[c].std(ddof=1) / np.sqrt(c.sum()),
                             self.flux[f].std(ddof=1) / np.sqrt(f.sum()))
            return depth, error

        folded, folded_error = dip(core, flank)
        single = {}
        for n in np.unique(orbit[core]):
            c, f = core & (orbit == n), flank & (orbit == n)
            if c.sum() >= 5 and f.sum() >= 5:
                single[int(n)] = dip(c, f)
        # transits that clearly dip on their own
        hit = [n for n, (depth, error) in single.items() if depth > 4 * error]
        missed = []
        if hit:
            typical = float(np.median([single[n][0] for n in hit]))
            missed = [n for n, (depth, error) in single.items()
                      if n not in hit and error < typical / 5
                      and depth < typical / 3]
        return folded, folded_error, hit, missed

    def check(self, verbose=True, measured_to=None):
        """Look for mistakes that would waste a fit, and say how to fix them.

        Parameters
        ----------
        verbose : bool
            Print what was found.
        measured_to : dict, optional
            ``{name: precision}``: how well the measurement behind a starting
            value is known, in the parameter's own unit or as an astropy
            Quantity. A prior narrower than that on either side of its middle
            gets a warning, because the data you started from cannot justify
            it.

        Returns
        -------
        bool
            True if there are no problems. Warnings do not count.
        """
        problems, warnings, notes = [], [], []
        pri = self._priors
        for name in self.names:
            if pri[name] is None:
                problems.append(f"{name}: no prior set yet. Use "
                                f"fit.set_prior(\"{name}\", value, lower, upper).")
                continue
            if any(x is None for x in pri[name]):
                empty = [label for label, x in
                         zip(("value", "lower", "upper"), pri[name]) if x is None]
                problems.append(f"{name}: {', '.join(empty)} still "
                                f"{'says' if len(empty) == 1 else 'say'} None. "
                                f"Replace each None with your own number.")
                continue
            value, lower, upper = pri[name]
            if not lower < upper:
                problems.append(f"{name}: the lower bound ({lower:g}) must be "
                                f"below the upper bound ({upper:g}). Swap them.")
            elif not lower <= value <= upper:
                problems.append(f"{name}: the starting value ({value:g}) is "
                                f"outside its own bounds ({lower:g} to {upper:g}). "
                                f"Move the value inside, or widen the bounds.")

        if not problems:
            start, lower, upper = self._prior_arrays()
            t0, P, dF, t14, t23 = start[:5]
            first, last = self.time[0], self.time[-1]
            span = last - first
            if not first <= t0 <= last:
                text = (f"t0 = {t0:.4f} is not inside your light curve, which "
                        f"runs from {first:.4f} to {last:.4f}. Use the time of a "
                        f"transit you can see in your own data.")
                for shift in (float(np.floor(first)), 2457000.0, 2400000.0,
                              2400000.5):
                    if first <= t0 + shift <= last:
                        text += (f" Your light curve uses full BJD: did you "
                                 f"mean {t0 + shift:.4f}?")
                        break
                problems.append(text)
            if upper[2] >= 1 or dF >= 1:
                problems.append(
                    f"delta_F is a fraction of the star's light, so it must be "
                    f"well below 1. If your depth is {dF:g} per cent, enter "
                    f"{dF / 100:g}.")
            elif lower[2] <= 0:
                problems.append("delta_F: the lower bound must be above zero "
                                "(a transit has to block some light).")
            if t14 >= 0.5 * P * _HOURS:
                problems.append(
                    f"t_14 = {t14:g} h is longer than half the orbit "
                    f"({0.5 * P * _HOURS:.1f} h). Check the units: durations "
                    f"are in hours, the period in days.")
            elif self.grazing and abs(lower[4]) >= 0.5 * P * _HOURS:
                problems.append(
                    f"t_23: the lower bound ({lower[4]:g} h) reaches further "
                    f"below zero than half the orbit ({0.5 * P * _HOURS:.1f} "
                    f"h). Bring it closer to zero.")
            elif t23 >= t14:
                problems.append(
                    f"t_23 ({t23:g} h) must be shorter than t_14 ({t14:g} h): "
                    f"the flat bottom is only part of the transit. Lower t_23.")
            elif 0 < dF < 1:
                longest = float(max_flat_duration(dF, t14 / _HOURS, P)) * _HOURS
                if t23 > longest:
                    problems.append(
                        f"t_23 = {t23:g} h is too long for this depth and "
                        f"duration. A transit of depth {dF:g} lasting {t14:g} h "
                        f"has a flat bottom of at most {longest:.2f} h (a "
                        f"planet crossing the centre of the star). Lower t_23 "
                        f"below {longest:.2f} h, or raise t_14.")
            if start[5] < 0 or start[5] + start[6] > 1 \
                    or start[5] + 2 * start[6] < 0:
                problems.append("u1 and u2 start at values no real star could "
                                "have. The defaults (0.3 and 0.2) are safe.")
            if not problems and t23 <= 0 and self._physical(start) is None:
                problems.append(
                    f"t_23 = {t23:g} h is too far below zero for a transit "
                    f"lasting {t14:g} h: a graze that slight would put the "
                    f"planet's orbit inside the star. Move t_23 towards zero.")
            if self.grazing:
                notes.append(
                    f"t_23 may go as low as {lower[4]:g} h. Negative values "
                    f"are grazing transits, where the planet never moves "
                    f"fully onto the star. If you did not mean to allow "
                    f"them, set the lower bound of t_23 just above zero.")
            if not problems:
                if t14 < 0.25:
                    warnings.append(
                        f"t_14 = {t14:g} h is only {t14 * 60:.0f} minutes. "
                        f"Durations are in hours: if you measured {t14:g} days, "
                        f"enter {t14 * _HOURS:g}.")
                if 2 * P > span:
                    warnings.append(
                        f"A period of {P:g} d is long for a light curve "
                        f"lasting {span:.1f} d: it may hold fewer than two "
                        f"transits, and one transit cannot measure a period.")
                for name, precision in (measured_to or {}).items():
                    if name not in self.names:
                        raise KeyError(f"'{name}' is not a parameter. Choose "
                                       "from: " + ", ".join(self.names))
                    precision = abs(_as_number(name, precision,
                                               self.units[name]))
                    i = self.names.index(name)
                    half = 0.5 * (upper[i] - lower[i])
                    if half < precision:
                        unit = self.units[name].to_string()
                        unit = f" {unit}" if unit else ""
                        warnings.append(
                            f"{name}: your prior is {half:.3g}{unit} wide "
                            f"either side of its middle, but the measurement "
                            f"you started from is only good to about "
                            f"{precision:.3g}{unit}. That measurement cannot "
                            f"justify a prior this narrow: widen it.")
                drift = 0.5 * (upper[1] - lower[1]) * span / P
                if t14 >= 0.25 and drift > 0.5 * t14 / _HOURS:
                    warnings.append(
                        "The period range is wide enough that the model transit "
                        f"could drift by {drift * _HOURS:.1f} h across your light "
                        f"curve, more than half the transit duration. Narrow "
                        f"the bounds on P.")
                report = self._dip_report(start)
                halfway = self._dip_report(start, shift=0.5 * P)
                if t14 < 0.25:
                    pass                       # the duration warning says it all
                elif report is None:
                    problems.append(
                        "Too few data points fall in or around the transits "
                        "these values predict. Check t0 and P against the plot "
                        "of your whole light curve.")
                else:
                    folded, folded_error, hit, missed = report
                    if not hit and folded < 3 * folded_error:
                        warnings.append(
                            "Your data do not dip where these values put the "
                            "transits. Look at fit.plot_initial_guess(): t0 is "
                            "probably off, so move it to the middle of a "
                            "transit you can see.")
                    elif missed:
                        listed = ", ".join(f"{n:+d}" if n else "0" for n in missed)
                        warnings.append(
                            f"Your data dip where the model puts some transits "
                            f"but not at transit {listed}. That is what a wrong "
                            f"period looks like: the model drifts out of step "
                            f"with the data. Look at the transit-by-transit "
                            f"plot and correct P. If you worked P out from two "
                            f"transits, check how many orbits lie between them.")
                    if halfway is not None and folded > 3 * folded_error \
                            and halfway[0] > 0.5 * folded \
                            and halfway[0] > 3 * halfway[1]:
                        warnings.append(
                            f"Your data also dip halfway between the transits "
                            f"these values predict. The real period may be half "
                            f"of yours: try P = {0.5 * P:g}.")

        if verbose:
            for text in problems:
                print("PROBLEM  " + text)
            for text in warnings:
                print("WARNING  " + text)
            for text in notes:
                print("NOTE     " + text)
            if not problems and not warnings:
                print("All checks passed.")
            elif not problems:
                print("No problems; read the warnings before you run.")
        return not problems

    # ------------------------------------------------------------------- run
    def _near_transit_mask(self, start, lower, upper):
        """Points close enough to a transit to matter, and the half-width of
        the window in hours. The window is 1.5 times the longest duration the
        priors allow, widened by however far the priors let a transit move."""
        t0, period = start[0], start[1]
        orbits = np.round((self.time - t0) / period)
        phase = self.time - t0 - orbits * period
        slack = max(upper[0] - t0, t0 - lower[0]) + \
            max(upper[1] - period, period - lower[1]) * np.max(np.abs(orbits))
        half = 1.5 * upper[3] / _HOURS + slack
        return np.abs(phase) < half, half * _HOURS

    def _ball(self, rng, centre, scale, lower, upper, walkers):
        """Walker starting positions scattered around ``centre`` (with b in
        place of t_23), every one of them allowed by the priors."""
        positions = np.empty((walkers, centre.size))
        for i in range(walkers):
            for _ in range(2000):
                trial = centre + scale * rng.standard_normal(centre.size)
                if self._from_sampled(trial, lower, upper) is not None:
                    positions[i] = trial
                    break
            else:
                raise RuntimeError(
                    "Could not place the walkers inside your priors. "
                    "Run fit.check() and look at the starting values.")
        return positions

    def run(self, steps=4000, burn=None, walkers=None, warmup=500, seed=None,
            progress=True, near_transit=True):
        """Run the MCMC.

        A warm-up comes first, so the walkers find the transit. Then the
        steps are recorded, and the first part of those is left out of the
        results.

        Parameters
        ----------
        steps : int
            How many steps to record.
        burn : int, optional
            How many of the recorded steps to leave out of the results. A
            third of them by default.
        walkers : int, optional
            40 by default, or two more than twice the number of parameters
            when several light curves make that larger.
        warmup : int
            Length of each of the two warm-up rounds, which are not kept.
        seed : int, optional
            Give a number to get the same result every time.
        progress : bool
            Print what is happening, with progress bars.
        near_transit : bool
            Fit only the data within a few hours of each transit, so the
            out-of-transit level is measured next to the transits rather than
            averaged over the whole light curve.

        Returns
        -------
        TransitFit
            The fit itself, now holding the results.
        """
        import emcee

        if not self.check(verbose=False):
            self.check(verbose=True)
            raise ValueError("Fix the problems above, then run again.")
        start, lower, upper = self._prior_arrays()
        ndim = start.size
        if walkers is None:
            walkers = max(40, 2 * (ndim + 1))
        if near_transit:
            self._fit_mask, half = self._near_transit_mask(start, lower, upper)
            if progress:
                print(f"Fitting the {int(self._fit_mask.sum())} data points within "
                      f"{half:.1f} h of a transit (of {self.time.size}).")
        else:
            self._fit_mask = np.ones(self.time.size, dtype=bool)
        self._fit_sector = self.sector_index[self._fit_mask]
        rng = np.random.default_rng(seed)
        # The walkers step in b where your priors say t_23 (see the top of
        # this module); your limits on t_23 are checked at every step.
        sampler = emcee.EnsembleSampler(walkers, ndim,
                                        self._log_probability_sampled,
                                        args=(lower, upper))
        if seed is not None:
            sampler._random.seed(seed)

        width = upper - lower
        width[_B] = 1.0 + np.sqrt(upper[2])           # b runs from 0 to 1 + k
        start = self._to_sampled(start)
        positions = self._ball(rng, start, 0.01 * width, lower, upper, walkers)
        if warmup:
            if progress:
                print(f"Warm-up: 2 x {warmup} steps to find the transit (not kept)")
            state = sampler.run_mcmc(positions, warmup, progress=progress)
            log_prob = sampler.get_log_prob()
            chain = sampler.get_chain()
            step, walker = np.unravel_index(np.argmax(log_prob), log_prob.shape)
            best = chain[step, walker]
            good = state.log_prob >= np.median(state.log_prob)
            scale = np.maximum(np.std(state.coords[good], axis=0), 1e-9 * width)
            sampler.reset()
            positions = self._ball(rng, best, scale, lower, upper, walkers)
            state = sampler.run_mcmc(positions, warmup, progress=progress)
            positions = state.coords
            sampler.reset()

        if progress:
            print(f"Sampling: {steps} steps with {walkers} walkers")
        sampler.run_mcmc(positions, steps, progress=progress)
        self.sampled_chain = sampler.get_chain()
        self.chain = self._to_observables(self.sampled_chain)
        self.log_prob_chain = sampler.get_log_prob()
        self.burn = steps // 3 if burn is None else int(burn)
        self.acceptance = float(np.mean(sampler.acceptance_fraction))
        # Walkers that have settled all sample the same region, so their
        # average log-probabilities agree to within a few. A large spread
        # means some walkers are still on their way in.
        per_walker = self.log_prob_chain[self.burn:].mean(axis=0)
        self.walker_spread = float(per_walker.max() - per_walker.min())
        try:
            tau = emcee.autocorr.integrated_time(self.sampled_chain[self.burn:],
                                                 tol=0)
            self.autocorr_steps = float(np.nanmax(tau))
        except Exception:
            self.autocorr_steps = float("nan")
        if progress:
            kept = steps - self.burn
            print(f"Done. Kept {kept} steps x {walkers} walkers = "
                  f"{kept * walkers} samples.")
            if np.isfinite(self.autocorr_steps):
                # walkers take about `autocorr_steps` steps to forget where
                # they were, so that many samples in a row count as one
                independent = kept * walkers / self.autocorr_steps
                verdict = ("enough" if independent >= 400 else
                           "too few: run more steps before trusting the widths")
                print(f"Those are worth about {independent:.0f} independent "
                      f"samples (a walker takes about {self.autocorr_steps:.0f} "
                      f"steps to forget where it was): {verdict}.")
            if self.walker_spread > 10.0:
                print("WARNING  The walkers do not agree with each other yet "
                      f"(their average fit quality differs by {self.walker_spread:.0f}). "
                      "Some are still finding the transit, which makes every "
                      "uncertainty too wide. Run more steps.")
            else:
                print("The walkers agree with each other.")
        return self

    # --------------------------------------------------------------- results
    def _need_run(self):
        if self.chain is None:
            raise RuntimeError("Nothing to show yet: call fit.run() first.")

    @property
    def flat_chain(self):
        """Kept samples as a plain array, shape (samples, parameters), in the
        order of ``fit.names`` (with t_23)."""
        self._need_run()
        return self.chain[self.burn:].reshape(-1, self.chain.shape[-1])

    @property
    def flat_sampled_chain(self):
        """The same samples as the walkers hold them, in the order of
        ``fit.sampled_names`` (with b in place of t_23)."""
        self._need_run()
        return self.sampled_chain[self.burn:].reshape(
            -1, self.sampled_chain.shape[-1])

    @property
    def samples(self):
        """The posterior of each parameter, ready for your own calculations:
        a dictionary ``{name: astropy Quantity array}`` of the kept samples."""
        flat = self.flat_chain
        return {name: flat[:, i] * self.units[name]
                for i, name in enumerate(self.names)}

    @property
    def median(self):
        """Median parameter vector of the kept samples."""
        return np.median(self.flat_chain, axis=0)

    @staticmethod
    def _table(rows, columns):
        try:
            import pandas as pd
            return pd.DataFrame(rows, columns=columns).set_index(columns[0])
        except ImportError:
            return rows

    def summary(self):
        """Median and 68% interval of every fitted parameter.

        Returns
        -------
        pandas.DataFrame
            One row per parameter. The ``prior edge`` column says if the
            result is pressed against one of your limits.
        """
        flat = self.flat_chain
        _, lower, upper = self._prior_arrays()
        rows = []
        for i, name in enumerate(self.names):
            lo, med, hi = np.percentile(flat[:, i], [15.87, 50.0, 84.13])
            margin = 0.02 * (upper[i] - lower[i])
            edge = ""
            if lo - lower[i] < margin:
                edge = "against lower bound"
            elif upper[i] - hi < margin:
                edge = "against upper bound"
            unit = self.units[name].to_string() or "-"
            meaning = self.descriptions[name]
            if name == "t_23" and self.grazing:
                meaning += " (negative: a grazing transit)"
            rows.append([name, *_rounded(med, med - lo, hi - med), unit, edge,
                         meaning])
        return self._table(rows, ["parameter", "median", "minus", "plus",
                                  "unit", "prior edge", "meaning"])

    def derived(self, r_star=None, t_eff=None, seed=0):
        """Posterior of the physical parameters, from the exact geometry.

        The radius ratio ``k``, impact parameter ``b``, scaled semi-major axis
        ``a_rs`` and inclination ``inc`` need nothing but the light curve. The
        star's radius adds the planet's radius ``Rp`` and orbital distance
        ``a``, and its temperature adds the equilibrium temperature ``T_eq``.

        Parameters
        ----------
        r_star : float or tuple, optional
            The star's radius in solar radii: a value, ``(value,
            uncertainty)`` or ``(value, minus, plus)``. astropy Quantities
            work too. With an uncertainty, every sample gets its own randomly
            drawn star, so the star's uncertainty is carried into the results.
        t_eff : float or tuple, optional
            The star's effective temperature in kelvin, given the same way.
            It needs ``r_star`` as well.
        seed : int
            Picks the random stars.

        Returns
        -------
        dict
            ``{name: astropy Quantity array}``, one value per kept sample.

        Notes
        -----
        ``T_eq`` assumes the planet reflects nothing (zero albedo) and spreads
        its heat evenly over its whole surface:
        ``T_eq = T_eff * sqrt(R* / (2 a))``.
        """
        flat = self.flat_sampled_chain                  # b is sampled directly
        b = flat[:, _B]
        k, a_rs, inc = orbit_from_b(flat[:, 2], flat[:, 3] / _HOURS, b,
                                    flat[:, 1])
        none = u.dimensionless_unscaled
        out = {"k": k * none, "b": b * none, "a_rs": a_rs * none,
               "inc": inc * u.deg}
        if t_eff is not None and r_star is None:
            raise ValueError("T_eq needs the star's radius as well: give "
                             "r_star.")
        if r_star is not None:
            rng = np.random.default_rng(seed)
            radius = _draw(r_star, k.size, rng, u.R_sun, "r_star") * u.R_sun
            out["Rp"] = (k * radius).to(u.R_earth)
            out["a"] = (a_rs * radius).to(u.AU)
            if t_eff is not None:
                temperature = _draw(t_eff, k.size, rng, u.K, "t_eff") * u.K
                out["T_eq"] = temperature * np.sqrt(1.0 / (2.0 * a_rs))
        return out

    def derived_summary(self, r_star=None, t_eff=None, seed=0):
        """Median and 68% interval of the derived physical parameters.

        Parameters
        ----------
        r_star, t_eff, seed
            As for :meth:`derived`.

        Returns
        -------
        pandas.DataFrame
            One row per parameter.
        """
        meaning = {"k": "radius ratio Rp/R*", "b": "impact parameter",
                   "a_rs": "scaled semi-major axis a/R*",
                   "inc": "orbital inclination",
                   "Rp": "planet radius", "a": "orbital distance",
                   "T_eq": "equilibrium temperature (zero albedo, heat "
                           "spread evenly)"}
        rows = []
        for name, values in self.derived(r_star, t_eff, seed).items():
            lo, med, hi = np.nanpercentile(values.value, [15.87, 50.0, 84.13])
            rows.append([name, *_rounded(med, med - lo, hi - med),
                         values.unit.to_string() or "-", meaning[name]])
        return self._table(rows, ["parameter", "median", "minus", "plus",
                                  "unit", "meaning"])

    # ----------------------------------------------------------------- plots
    # Three views of the same thing, from closest to the raw data to furthest:
    # the whole light curve, each transit in its own panel, all transits folded.
    def _start(self):
        return self._prior_arrays()[0]

    def _views(self, theta, draws, title, view):
        from . import plots
        makers = {
            "lightcurve": lambda: plots.plot_lightcurve(
                self, theta, draws=draws, title=title),
            "transits": lambda: plots.plot_per_transit(
                self, theta, draws=draws, title=title + ", transit by transit"),
            "folded": lambda: plots.plot_folded(
                self, theta, draws=draws, title=title),
        }
        if view == "all":
            return [make() for make in makers.values()]
        if view not in makers:
            raise ValueError('view must be "all", "lightcurve", "transits" '
                             'or "folded".')
        return makers[view]()

    def plot_data(self, start=None, end=None):
        """Your light curve as observed, with no model: the plot to read your
        starting values from. Several light curves are drawn one above the
        other.

        Parameters
        ----------
        start, end : float, optional
            Zoom in on this stretch, in the numbers on the time axis.

        Returns
        -------
        matplotlib.figure.Figure
        """
        from . import plots
        return plots.plot_data(self, start=start, end=end)

    def plot_initial_guess(self, view="all"):
        """Your starting values against the data.

        Parameters
        ----------
        view : str
            ``"lightcurve"``, ``"transits"`` or ``"folded"``, or ``"all"`` for
            all three.

        Returns
        -------
        matplotlib.figure.Figure or list of them
        """
        return self._views(self._start(), 0, "Initial guess", view)

    def plot_fit(self, view="all", draws=30):
        """The fitted model against the data.

        Parameters
        ----------
        view : str
            As for :meth:`plot_initial_guess`.
        draws : int
            How many faint lines to draw, each a model picked at random from
            your samples.

        Returns
        -------
        matplotlib.figure.Figure or list of them
        """
        self._need_run()
        return self._views(self.median, draws, "Fitted model", view)

    def plot_chains(self, sampled=False):
        """Every walker's path through each parameter.

        Parameters
        ----------
        sampled : bool
            Show what the walkers step in: ``b`` in place of ``t_23``.

        Returns
        -------
        matplotlib.figure.Figure
        """
        from . import plots
        self._need_run()
        return plots.plot_chains(self, sampled=sampled)

    def plot_corner(self, parameters=None, sampled=False):
        """Every pair of parameters against each other.

        Parameters
        ----------
        parameters : list of str, optional
            Show only these, by name.
        sampled : bool
            Show what the walkers step in: ``b`` in place of ``t_23``.

        Returns
        -------
        matplotlib.figure.Figure
        """
        from . import plots
        self._need_run()
        return plots.plot_corner(self, parameters=parameters, sampled=sampled)
