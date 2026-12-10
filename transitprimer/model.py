"""Transit light-curve forward model in pure numpy.

Plain physical parameters in, normalised flux out. Assumptions throughout:

* circular orbit;
* opaque, dark, spherical planet in front of a spherical star;
* quadratic limb darkening;
* instantaneous flux (no integration over the exposure time).

Lengths are in units of the stellar radius; times are in whatever unit the
caller uses for ``t``, ``t0`` and ``period`` (they only need to agree).
"""

import numpy as np

__all__ = ["orbit_separation", "quadratic_ld_flux", "transit_flux"]

# Number of Gauss-Legendre nodes used for the integral over the stellar disc.
N_NODES = 40


def _quadrature_rule(n_nodes):
    """Nodes and weights for an integral with square-root end points.

    An integral over ``s`` from ``lo`` to ``hi`` is rewritten with the
    substitution ``s = lo + half * (1 - cos(theta))``, ``half = (hi - lo)/2``,
    ``theta`` from 0 to pi. An integrand that behaves like a square root at
    either end point becomes smooth in ``theta``, so Gauss-Legendre quadrature
    in ``theta`` converges quickly. Then

        integral of f(s) ds  ~=  half * sum(weights * f(lo + half * steps))

    Returns ``(steps, weights)``, where ``steps = 1 - cos(theta)`` and
    ``weights`` already include the ``sin(theta)`` from ``ds``.
    """
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    theta = 0.5 * np.pi * (x + 1.0)
    steps = 2.0 * np.sin(0.5 * theta) ** 2  # = 1 - cos(theta), without round-off
    weights = 0.5 * np.pi * w * np.sin(theta)
    return steps, weights


_STEPS, _WEIGHTS = _quadrature_rule(N_NODES)


def orbit_separation(t, t0, period, a_rs, inc_deg):
    """Sky-projected planet-star separation for a circular orbit.

    Parameters
    ----------
    t : float or array
        Times of observation.
    t0 : float
        Time of mid-transit (same unit as ``t``).
    period : float
        Orbital period (same unit as ``t``).
    a_rs : float
        Orbital radius in stellar radii, a/R*.
    inc_deg : float
        Orbital inclination in degrees (90 = edge-on).

    Returns
    -------
    z : ndarray
        Separation of the planet and star centres on the sky, in stellar radii.
    in_front : ndarray of bool
        True where the planet is on the near side of the star. Half an orbit
        after a transit the planet passes behind the star at the same ``z``;
        ``in_front`` is False there, so it is not mistaken for a transit.
    """
    phase = 2.0 * np.pi * (np.asarray(t, dtype=float) - t0) / period
    cos_phase = np.cos(phase)
    cos_inc = np.cos(np.radians(inc_deg))
    z = a_rs * np.sqrt(np.sin(phase) ** 2 + (cos_inc * cos_phase) ** 2)
    return z, cos_phase > 0.0


def _intensity(s, u1, u2):
    """Limb-darkened surface brightness I/I(centre) at squared radius s = r**2."""
    one_minus_mu = 1.0 - np.sqrt(np.maximum(1.0 - s, 0.0))
    return 1.0 - u1 * one_minus_mu - u2 * one_minus_mu**2


def _disc_flux(s, u1, u2):
    """Flux from the central part of the star, out to squared radius s = r**2.

    This is the integral of ``I(r) * 2*pi*r dr`` from 0 to ``sqrt(s)``;
    ``s = 1`` gives the flux of the whole star.
    """
    return np.pi * (
        (1.0 - u1 - u2) * s
        + (u1 + 2.0 * u2) * (2.0 / 3.0) * (1.0 - (1.0 - s) ** 1.5)
        - u2 * (s - 0.5 * s**2)
    )


def _overlap_area(z, k):
    """Area shared by the stellar disc (radius 1) and the planet disc (radius k).

    The standard two-circle "lens" formula, written with ``arctan2`` so that
    it needs no special cases: it gives 0 for separate discs and the area of
    the smaller disc when one lies inside the other. (One exception: for two
    identical, concentric discs, ``k = 1`` and ``z = 0`` exactly, it returns 0
    instead of pi.)
    """
    kite = np.sqrt(
        np.maximum((1.0 + k - z) * (z + k - 1.0) * (z - k + 1.0) * (z + k + 1.0), 0.0)
    )
    return (
        k**2 * np.arctan2(kite, z**2 + k**2 - 1.0)
        + np.arctan2(kite, z**2 + 1.0 - k**2)
        - 0.5 * kite
    )


def quadratic_ld_flux(z, k, u1, u2):
    """Flux of a quadratically limb-darkened star occulted by an opaque disc.

    The stellar surface brightness is

        I(mu) / I(1) = 1 - u1*(1 - mu) - u2*(1 - mu)**2,   mu = sqrt(1 - r**2),

    where ``r`` is the distance from the centre of the stellar disc in stellar
    radii.

    Parameters
    ----------
    z : float or array
        Separation of the planet and star centres, in stellar radii.
    k : float
        Planet-to-star radius ratio, Rp/R* (>= 0).
    u1, u2 : float
        Quadratic limb-darkening coefficients.

    Returns
    -------
    flux : ndarray, same shape as ``z``
        Flux normalised so that the unocculted star gives exactly 1.

    Notes
    -----
    The star is divided into rings of radius ``r``. Of each ring, an arc of
    half-angle ``phi(r)`` lies behind the planet, so the blocked flux is the
    integral of ``I(r) * 2*r*phi(r) dr``. With ``s = r**2`` this is the
    integral of ``I(s) * phi(s) ds``, and

        phi(s) = arctan2(sqrt((s - (z-k)**2) * ((z+k)**2 - s)), s + z**2 - k**2)

    Rings with ``r < k - z`` are completely covered (``phi = pi``) and their
    flux is known analytically. For the partly covered rings,
    ``|z - k| < r < min(1, z + k)``, the brightness is split into its value
    ``I_lo`` on the innermost of those rings plus the remainder:

        blocked = I_lo * (area of those rings behind the planet)
                  + integral of (I(s) - I_lo) * phi(s) ds

    The area is exact (two-circle overlap formula), so only the change in
    brightness across the planet is integrated numerically, with a fixed
    ``N_NODES``-point Gauss-Legendre rule (see ``_quadrature_rule``). With no
    limb darkening the result is exactly the uniform-disc one. With 40 nodes
    the numerical error is below 1e-9 of the stellar flux; it is largest when
    the planet's edge is just inside the stellar limb (second and third
    contact).
    """
    if k < 0:
        raise ValueError("radius ratio k must be non-negative")

    z = np.abs(np.asarray(z, dtype=float))
    flux = np.ones(z.shape)

    # Only points where the two discs overlap need any work. Written as
    # "not (z >= 1 + k)" so that a NaN separation gives a NaN flux, not 1.
    overlap = ~(z >= 1.0 + k)
    if not overlap.any():
        return flux
    z = z[overlap]

    # Rings completely covered by the planet: s = r**2 from 0 to (k - z)**2.
    s_full = np.clip(k - z, 0.0, 1.0) ** 2
    blocked = _disc_flux(s_full, u1, u2)

    # Partly covered rings: s from (z - k)**2 to (z + k)**2, or to the limb.
    s_inner = (z - k) ** 2
    s_outer = (z + k) ** 2
    s_lo = np.minimum(s_inner, 1.0)
    s_hi = np.minimum(s_outer, 1.0)
    half = 0.5 * (s_hi - s_lo)

    # Uniform part: brightness I_lo times the area of these rings behind the
    # planet. The area cannot be negative; the maximum guards against
    # round-off, and against the k = 1, z = 0 exception of _overlap_area.
    intensity_lo = _intensity(s_lo, u1, u2)
    area = np.maximum(_overlap_area(z, k) - np.pi * s_full, 0.0)
    blocked += intensity_lo * area

    # Limb-darkening part, by quadrature: one row per separation, one column
    # per node.
    s = s_lo[:, None] + half[:, None] * _STEPS
    arc = (s - s_inner[:, None]) * (s_outer[:, None] - s)
    phi = np.arctan2(np.sqrt(np.maximum(arc, 0.0)), s + (z**2 - k**2)[:, None])
    excess = _intensity(s, u1, u2) - intensity_lo[:, None]
    blocked += half * ((excess * phi) @ _WEIGHTS)

    flux[overlap] = 1.0 - blocked / _disc_flux(1.0, u1, u2)
    return flux


def transit_flux(t, t0, period, rp_rs, a_rs, inc_deg, u1, u2):
    """Normalised transit light curve for a planet on a circular orbit.

    Parameters
    ----------
    t : float or array
        Times of observation.
    t0 : float
        Time of mid-transit (same unit as ``t``).
    period : float
        Orbital period (same unit as ``t``).
    rp_rs : float
        Planet-to-star radius ratio, Rp/R*.
    a_rs : float
        Orbital radius in stellar radii, a/R*.
    inc_deg : float
        Orbital inclination in degrees (90 = edge-on).
    u1, u2 : float
        Quadratic limb-darkening coefficients.

    Returns
    -------
    flux : ndarray, same shape as ``t``
        Flux normalised to 1 out of transit. The planet is treated as dark
        and opaque, and the flux is the instantaneous value at each time
        (no averaging over the exposure).
    """
    z, in_front = orbit_separation(t, t0, period, a_rs, inc_deg)
    # Behind the star the planet blocks nothing: move it out of the way.
    # (A NaN separation is kept, so that NaN inputs give NaN flux.)
    z = np.where(in_front | np.isnan(z), z, np.inf)
    return quadratic_ld_flux(z, rp_rs, u1, u2)
