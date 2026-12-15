"""Light-curve observables <-> physical transit parameters.

The observables are the ones read straight off a transit light curve:

    delta_F   transit depth with no limb darkening, (Rp/R*)**2
    t_14      total duration, first to fourth contact
    t_23      flat-bottom duration, second to third contact

The physical parameters are the ones a transit model needs:

    k         radius ratio Rp/R*
    b         impact parameter
    a_rs      scaled semi-major axis a/R*
    inc_deg   orbital inclination in degrees

The mapping is exact for a circular orbit (Seager & Mallen-Ornelas 2003,
equations 7 and 8). Durations and the period must share one time unit.

Grazing transits, where the planet never fully enters the disc, have no
second and third contact, so they have no flat bottom to time. With
``grazing=True`` they are described by a NEGATIVE ``t_23``. The mapping uses
the square of sin(pi t_23 / P), which is proportional to (1 - k)**2 - b**2;
that quantity passes smoothly through zero as the planet's limb reaches the
star's limb (b = 1 - k) and goes negative beyond it. A negative ``t_23`` is
the duration with the same magnitude and the opposite sign of that square. It
is a label for how far past the limb the planet's path lies, not a time you
could measure with a ruler: -0 is b = 1 - k, and more negative means a
shallower graze, up to b = 1 + k where the planet misses the star.

The fit describes the transit's shape with the impact parameter ``b`` in
place of ``t_23`` (see ``TransitFit``), so this module also converts between
the two: ``b_from_t23``, ``t23_from_b`` and ``orbit_from_b``.

Only numpy is imported.
"""

import numpy as np

__all__ = ["observables_to_physical", "physical_to_observables",
           "max_flat_duration", "b_from_t23", "t23_from_b", "orbit_from_b"]


def _plain(value):
    """A 0-d array as a float, anything bigger as it is."""
    return value if value.ndim else float(value)


def observables_to_physical(delta_F, t_14, t_23, period, grazing=False):
    """Turn what you read off a light curve into the planet's geometry.

    The mapping is exact for a circular orbit (Seager & Mallén-Ornelas 2003,
    equations 7 and 8).

    Parameters
    ----------
    delta_F : float or array
        Transit depth with no limb darkening, ``(Rp/R*)**2``.
    t_14 : float or array
        Total duration, first to fourth contact.
    t_23 : float or array
        Flat-bottom duration, second to third contact.
    period : float or array
        Orbital period, in the same unit as the durations.
    grazing : bool
        With ``False``, ``t_23`` must be positive, so a grazing transit gives
        NaN. With ``True``, a zero or negative ``t_23`` describes a grazing
        transit, and ``delta_F`` is still ``(Rp/R*)**2`` even though the dip
        is shallower than that.

    Returns
    -------
    k : float or array
        Radius ratio, Rp/R*.
    b : float or array
        Impact parameter.
    a_rs : float or array
        Scaled semi-major axis, a/R*.
    inc_deg : float or array
        Orbital inclination in degrees.

    Notes
    -----
    All four are NaN where the observables do not describe a real transit: a
    negative depth, ``t_23 >= t_14``, a flat bottom longer than a central
    crossing of that depth allows, or a duration longer than half the orbit.
    """
    delta_F, t_14, t_23, period = np.broadcast_arrays(
        np.asarray(delta_F, dtype=float), np.asarray(t_14, dtype=float),
        np.asarray(t_23, dtype=float), np.asarray(period, dtype=float))

    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.sqrt(delta_F)
        sin14 = np.sin(np.pi * t_14 / period)
        sin23 = np.sin(np.pi * np.abs(t_23) / period)
        # the sign of t_23 is the sign of (1 - k)^2 - b^2: negative if grazing
        ratio2 = np.sign(t_23) * (sin23 / sin14) ** 2

        b2 = ((1.0 - k) ** 2 - ratio2 * (1.0 + k) ** 2) / (1.0 - ratio2)
        # a central transit (b = 0) can come out as -1e-17 through rounding
        b2 = np.where((b2 < 0.0) & (b2 > -1e-12), 0.0, b2)
        b = np.sqrt(b2)
        a_sin_i = np.sqrt((1.0 + k) ** 2 - b2) / sin14
        a_rs = np.sqrt(a_sin_i ** 2 + b2)
        inc_deg = np.degrees(np.arccos(b / a_rs))

        ok = ((delta_F > 0.0) & (delta_F < 1.0)
              & (t_23 < t_14) & (t_14 > 0.0) & (t_14 < 0.5 * period)
              & (b2 >= 0.0) & (a_rs > 1.0 + k))
        if grazing:
            ok = ok & (np.abs(t_23) < 0.5 * period)
        else:
            ok = ok & (t_23 > 0.0)

    out = []
    for value in (k, b, a_rs, inc_deg):
        value = np.where(ok, value, np.nan)
        out.append(value if value.ndim else float(value))
    return tuple(out)


def physical_to_observables(k, b, a_rs, period, grazing=False):
    """Turn the planet's geometry into what you would read off a light curve.

    Parameters
    ----------
    k : float or array
        Radius ratio, Rp/R*.
    b : float or array
        Impact parameter.
    a_rs : float or array
        Scaled semi-major axis, a/R*.
    period : float or array
        Orbital period.
    grazing : bool
        What ``t_23`` is for a grazing transit (``b > 1 - k``): NaN, or with
        ``True`` a negative value.

    Returns
    -------
    delta_F : float or array
        Transit depth with no limb darkening.
    t_14, t_23 : float or array
        Total and flat-bottom durations, in the unit of ``period``. Both are
        NaN where the planet does not transit at all (``b >= 1 + k``).
    """
    k, b, a_rs, period = np.broadcast_arrays(
        np.asarray(k, dtype=float), np.asarray(b, dtype=float),
        np.asarray(a_rs, dtype=float), np.asarray(period, dtype=float))

    with np.errstate(invalid="ignore", divide="ignore"):
        sin_i = np.sqrt(1.0 - (b / a_rs) ** 2)
        t_14 = period / np.pi * np.arcsin(
            np.sqrt((1.0 + k) ** 2 - b ** 2) / (a_rs * sin_i))
        inside = (1.0 - k) ** 2 - b ** 2          # negative if grazing
        if grazing:
            t_23 = np.sign(inside) * period / np.pi * np.arcsin(
                np.sqrt(np.abs(inside)) / (a_rs * sin_i))
            t_23 = np.where(np.isfinite(t_14), t_23, np.nan)
        else:
            t_23 = period / np.pi * np.arcsin(
                np.sqrt(inside) / (a_rs * sin_i))
        delta_F = k ** 2

    out = []
    for value in (delta_F, t_14, t_23):
        out.append(value if value.ndim else float(value))
    return tuple(out)


def max_flat_duration(delta_F, t_14, period):
    """Longest t_23 a transit of this depth and total duration can have.

    This is the central-crossing case (``b = 0``): any real transit has a flat
    bottom at most this long.

    Parameters
    ----------
    delta_F : float or array
        Transit depth with no limb darkening, ``(Rp/R*)**2``.
    t_14 : float or array
        Total duration, first to fourth contact.
    period : float or array
        Orbital period, in the same unit as the durations.

    Returns
    -------
    float or array
        In the unit of ``t_14`` and ``period``.
    """
    k = np.sqrt(delta_F)
    sin14 = np.sin(np.pi * np.asarray(t_14, dtype=float) / period)
    return period / np.pi * np.arcsin(sin14 * (1.0 - k) / (1.0 + k))


def b_from_t23(delta_F, t_14, t_23, period, grazing=False):
    """Impact parameter for these observables.

    Parameters
    ----------
    delta_F : float or array
        Transit depth with no limb darkening, ``(Rp/R*)**2``.
    t_14 : float or array
        Total duration, first to fourth contact.
    t_23 : float or array
        Flat-bottom duration, second to third contact.
    period : float or array
        Orbital period, in the same unit as the durations.
    grazing : bool
        Allow a zero or negative ``t_23``, as in
        :func:`observables_to_physical`.

    Returns
    -------
    float or array
        The impact parameter, or NaN where they describe no transit.
    """
    return observables_to_physical(delta_F, t_14, t_23, period, grazing)[1]


def orbit_from_b(delta_F, t_14, b, period):
    """Turn a depth, total duration and impact parameter into the orbit.

    Parameters
    ----------
    delta_F : float or array
        Transit depth with no limb darkening, ``(Rp/R*)**2``.
    t_14 : float or array
        Total duration, first to fourth contact.
    b : float or array
        Impact parameter.
    period : float or array
        Orbital period, in the same unit as the durations.

    Returns
    -------
    k : float or array
        Radius ratio, Rp/R*.
    a_rs : float or array
        Scaled semi-major axis, a/R*.
    inc_deg : float or array
        Orbital inclination in degrees.

    Notes
    -----
    These are the steps the fit takes at every sample, because it uses ``b``
    in place of ``t_23``::

        k        = sqrt(delta_F)
        a sin i  = sqrt((1 + k)**2 - b**2) / sin(pi * t_14 / P)
        a_rs     = sqrt((a sin i)**2 + b**2)
        cos i    = b / a_rs

    The second line is the total duration of a circular orbit (Seager &
    Mallén-Ornelas 2003), solved for the orbit's size; the third uses
    ``b = a_rs cos i``. A grazing transit (``1 - k < b < 1 + k``) needs
    nothing special. All three are NaN where the values describe no transit:
    ``b`` outside 0 to ``1 + k``, a depth outside 0 to 1, or a duration longer
    than half the orbit.
    """
    delta_F, t_14, b, period = np.broadcast_arrays(
        np.asarray(delta_F, dtype=float), np.asarray(t_14, dtype=float),
        np.asarray(b, dtype=float), np.asarray(period, dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.sqrt(delta_F)
        a_sin_i = np.sqrt((1.0 + k) ** 2 - b ** 2) / np.sin(np.pi * t_14 / period)
        a_rs = np.sqrt(a_sin_i ** 2 + b ** 2)
        inc_deg = np.degrees(np.arccos(b / a_rs))
        ok = ((delta_F > 0.0) & (delta_F < 1.0) & (b >= 0.0) & (b < 1.0 + k)
              & (t_14 > 0.0) & (t_14 < 0.5 * period) & (a_rs > 1.0 + k))
    return tuple(_plain(np.where(ok, value, np.nan))
                 for value in (k, a_rs, inc_deg))


def t23_from_b(delta_F, t_14, b, period, grazing=False):
    """Flat-bottom duration for a depth, total duration and impact parameter.

    Parameters
    ----------
    delta_F : float or array
        Transit depth with no limb darkening, ``(Rp/R*)**2``.
    t_14 : float or array
        Total duration, first to fourth contact.
    b : float or array
        Impact parameter.
    period : float or array
        Orbital period, in the same unit as the durations.
    grazing : bool
        What to give for a grazing transit (``b > 1 - k``), which has no flat
        bottom: NaN, or with ``True`` a negative duration.

    Returns
    -------
    float or array
        In the unit of ``t_14`` and ``period``.

    Notes
    -----
    Second and third contact are where the planet's centre is ``1 - k`` from
    the star's centre, so (with ``a sin i`` from :func:`orbit_from_b`)::

        sin(pi * t_23 / P) = sqrt((1 - k)**2 - b**2) / (a sin i)
    """
    delta_F, t_14, b, period = np.broadcast_arrays(
        np.asarray(delta_F, dtype=float), np.asarray(t_14, dtype=float),
        np.asarray(b, dtype=float), np.asarray(period, dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.sqrt(delta_F)
        sin14 = np.sin(np.pi * t_14 / period)
        inside = (1.0 - k) ** 2 - b ** 2              # negative if grazing
        sin23 = sin14 * np.sqrt(np.abs(inside) / ((1.0 + k) ** 2 - b ** 2))
        t_23 = np.sign(inside) * period / np.pi * np.arcsin(sin23)
        ok = ((delta_F > 0.0) & (delta_F < 1.0) & (b >= 0.0) & (b < 1.0 + k)
              & (t_14 > 0.0) & (t_14 < 0.5 * period) & (sin23 <= 1.0))
        if not grazing:
            ok = ok & (inside >= 0.0)
    return _plain(np.where(ok, t_23, np.nan))
