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

Only numpy is imported.
"""

import numpy as np

__all__ = ["observables_to_physical", "physical_to_observables",
           "max_flat_duration"]


def observables_to_physical(delta_F, t_14, t_23, period, grazing=False):
    """Convert (delta_F, t_14, t_23, period) to (k, b, a_rs, inc_deg).

    Returns NaN in all four outputs wherever the observables do not describe
    a real transit: a negative depth, t_23 >= t_14, a flat bottom longer than
    a central crossing of that depth allows, or a duration longer than half
    the orbit.

    With ``grazing=False`` (the default) ``t_23`` must be positive, so a
    grazing transit gives NaN. With ``grazing=True`` a zero or negative
    ``t_23`` describes a grazing transit (see the module docstring), and
    ``delta_F`` is still (Rp/R*)**2 even though the dip is shallower than
    that.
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
    """Convert (k, b, a_rs, period) to (delta_F, t_14, t_23).

    Durations come back in the unit of ``period``; both are NaN where the
    planet does not transit at all (b >= 1 + k). Where the transit is grazing
    (b > 1 - k), ``t_23`` is NaN, or with ``grazing=True`` the negative value
    described in the module docstring.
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

    This is the central-crossing case (b = 0): any real transit has a flat
    bottom at most this long. Same time unit as ``t_14`` and ``period``.
    """
    k = np.sqrt(delta_F)
    sin14 = np.sin(np.pi * np.asarray(t_14, dtype=float) / period)
    return period / np.pi * np.arcsin(sin14 * (1.0 - k) / (1.0 + k))
