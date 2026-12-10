"""Tests for transitprimer.model, with batman as the reference implementation.

Run from the project directory with ``python3 -m pytest -q``.

batman evaluates the quadratic and uniform limb-darkening laws analytically:
its ``max_err`` / ``fac`` settings only apply to the laws it integrates
numerically (nonlinear, logarithmic, ...), so there is nothing to tighten
for the comparisons made here.
"""

import itertools

import batman
import numpy as np
import pytest

from transitprimer import model, orbit_separation, quadratic_ld_flux, transit_flux

TOLERANCE = 1e-6  # maximum allowed |flux difference| from batman

PERIOD = 3.5
A_RS = 8.8
RADIUS_RATIOS = [0.01, 0.05, 0.1, 0.15, 0.3]
IMPACT_PARAMETERS = [0.0, 0.3, 0.6, 0.9, 1.0, 1.1]  # 1.0 and 1.1 are grazing
LIMB_DARKENING = [(0.0, 0.0), (0.3, 0.2), (0.6, -0.1), (0.1, 0.5)]

# Geometries that actually transit (b < 1 + k).
GEOMETRIES = [
    (k, b) for k, b in itertools.product(RADIUS_RATIOS, IMPACT_PARAMETERS) if b < 1 + k
]

# Dense sampling through the transit; the longest one here lasts +-0.083 d.
T_GRID = np.linspace(-0.12, 0.12, 4001)


def batman_flux(t, t0, period, rp_rs, a_rs, inc_deg, u, limb_dark="quadratic"):
    params = batman.TransitParams()
    params.t0 = t0
    params.per = period
    params.rp = rp_rs
    params.a = a_rs
    params.inc = inc_deg
    params.ecc = 0.0
    params.w = 90.0
    params.u = list(u)
    params.limb_dark = limb_dark
    return batman.TransitModel(params, np.ascontiguousarray(t)).light_curve(params)


def inclination(b, a_rs=A_RS):
    return np.degrees(np.arccos(b / a_rs))


def lens_flux(z, k):
    """Uniform-disc flux from the textbook two-circle overlap area."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    area = np.zeros_like(z)
    inside = z <= abs(1 - k)
    area[inside] = np.pi * min(k, 1.0) ** 2
    partial = (z > abs(1 - k)) & (z < 1 + k)
    zp = z[partial]
    area[partial] = (
        k**2 * np.arccos((zp**2 + k**2 - 1) / (2 * zp * k))
        + np.arccos((zp**2 + 1 - k**2) / (2 * zp))
        - 0.5 * np.sqrt((1 + k - zp) * (zp + k - 1) * (zp - k + 1) * (zp + k + 1))
    )
    return 1 - area / np.pi


# --------------------------------------------------------------------------
# Comparison with batman
# --------------------------------------------------------------------------


@pytest.mark.parametrize("u", LIMB_DARKENING)
@pytest.mark.parametrize("k,b", GEOMETRIES)
def test_matches_batman_quadratic(k, b, u):
    inc = inclination(b)
    expected = batman_flux(T_GRID, 0.0, PERIOD, k, A_RS, inc, u)
    assert expected.min() < 1.0  # the reference really does show a transit
    flux = transit_flux(T_GRID, 0.0, PERIOD, k, A_RS, inc, *u)
    assert np.max(np.abs(flux - expected)) < TOLERANCE


@pytest.mark.parametrize("k,b", GEOMETRIES)
def test_matches_batman_uniform(k, b):
    inc = inclination(b)
    expected = batman_flux(T_GRID, 0.0, PERIOD, k, A_RS, inc, [], limb_dark="uniform")
    assert expected.min() < 1.0
    flux = transit_flux(T_GRID, 0.0, PERIOD, k, A_RS, inc, 0.0, 0.0)
    assert np.max(np.abs(flux - expected)) < TOLERANCE


def test_grid_covers_grazing_and_full_transits():
    assert len(GEOMETRIES) == 27
    assert any(b > 1 for _, b in GEOMETRIES)  # grazing from start to finish
    assert any(b < 1 - k for k, b in GEOMETRIES)  # planet fully inside the disc


# A realistic light curve: HD 209458 b-like, 2-minute cadence for 26 days.
HD209 = dict(t0=2.0, period=3.52475, rp_rs=0.1209, a_rs=8.76, inc_deg=86.71, u1=0.3, u2=0.2)
T_HD209 = np.arange(0.0, 26.0, 2.0 / 1440.0)


def test_realistic_light_curve_matches_batman():
    p = HD209
    expected = batman_flux(
        T_HD209, p["t0"], p["period"], p["rp_rs"], p["a_rs"], p["inc_deg"], (p["u1"], p["u2"])
    )
    flux = transit_flux(T_HD209, **p)
    assert flux.shape == T_HD209.shape
    assert np.max(np.abs(flux - expected)) < TOLERANCE

    # Seven complete transits in 26 days, each about 1.6 per cent deep.
    in_transit = flux < 1.0
    starts = np.flatnonzero(np.diff(in_transit.astype(int)) == 1)
    assert len(starts) == 7
    np.testing.assert_allclose(np.diff(T_HD209[starts]), p["period"], atol=2.0 / 1440.0)
    assert 0.983 < flux.min() < 0.985


def test_no_dip_when_planet_is_behind_the_star():
    p = HD209
    z, in_front = orbit_separation(T_HD209, p["t0"], p["period"], p["a_rs"], p["inc_deg"])
    behind_star = (z < 1 + p["rp_rs"]) & ~in_front
    in_transit = (z < 1 + p["rp_rs"]) & in_front
    # The far-side crossings are sampled just as well as the transits ...
    assert in_transit.sum() > 500
    assert behind_star.sum() > 500
    # ... but leave the flux untouched.
    flux = transit_flux(T_HD209, **p)
    assert np.all(flux[behind_star] == 1.0)
    assert np.all(flux[in_transit] < 1.0)
    assert np.all(flux[~in_transit] == 1.0)


# --------------------------------------------------------------------------
# orbit_separation
# --------------------------------------------------------------------------


def test_orbit_separation_geometry():
    t0, period, a_rs, inc = 2.0, 4.0, 10.0, 87.0
    b = a_rs * np.cos(np.radians(inc))
    t = np.array([t0, t0 + period / 4, t0 + period / 2, t0 + 3 * period / 4, t0 + period])
    z, in_front = orbit_separation(t, t0, period, a_rs, inc)
    np.testing.assert_allclose(z, [b, a_rs, b, a_rs, b], rtol=1e-12)
    assert in_front[0] and in_front[4]
    assert not in_front[2]


def test_orbit_separation_matches_formula():
    t = np.linspace(-3.0, 9.0, 1001)
    t0, period, a_rs, inc = 0.4, 2.7, 6.3, 84.0
    z, in_front = orbit_separation(t, t0, period, a_rs, inc)
    phi = 2 * np.pi * (t - t0) / period
    expected = a_rs * np.sqrt(np.sin(phi) ** 2 + np.cos(np.radians(inc)) ** 2 * np.cos(phi) ** 2)
    np.testing.assert_allclose(z, expected, rtol=1e-13)
    assert in_front.dtype == bool
    assert np.array_equal(in_front, np.cos(phi) > 0)


def test_orbit_separation_scalar_time():
    z, in_front = orbit_separation(1.0, 1.0, 3.0, 9.0, 90.0)
    assert z == pytest.approx(0.0, abs=1e-12)
    assert bool(in_front)


# --------------------------------------------------------------------------
# quadratic_ld_flux: special cases
# --------------------------------------------------------------------------


@pytest.mark.parametrize("k", [0.01, 0.1, 0.3, 0.7, 1.0, 1.5])
def test_no_limb_darkening_gives_lens_area(k):
    z = np.concatenate(
        [
            np.linspace(0.0, 1.2 + k, 2001),
            [k, abs(1 - k), 1 + k],
            abs(1 - k) + np.array([-1e-6, 1e-6]),
            1 + k - np.array([1e-3, 1e-6, 1e-9]),
        ]
    )
    z = z[z >= 0]
    # (The arccos form used in lens_flux is itself only good to about 1e-12
    # close to first contact, hence the tolerance.)
    np.testing.assert_allclose(quadratic_ld_flux(z, k, 0.0, 0.0), lens_flux(z, k), rtol=0, atol=1e-11)


@pytest.mark.parametrize("u1,u2", LIMB_DARKENING)
@pytest.mark.parametrize("k", [0.05, 0.3, 1.0, 1.5])
def test_no_overlap_is_exactly_one(k, u1, u2):
    z = 1 + k + np.array([0.0, 1e-12, 0.5, 10.0, 1e6, np.inf])
    assert np.all(quadratic_ld_flux(z, k, u1, u2) == 1.0)


@pytest.mark.parametrize("u1,u2", LIMB_DARKENING)
@pytest.mark.parametrize("k", [0.01, 0.1, 0.3, 0.9])
def test_central_transit_analytic(k, u1, u2):
    # At z = 0 the planet hides the disc r < k:
    # blocked = integral of I(r) 2 pi r dr from 0 to k.
    mu_k = np.sqrt(1 - k**2)
    blocked = np.pi * (
        (1 - u1 - u2) * k**2 + (u1 + 2 * u2) * (2 / 3) * (1 - mu_k**3) - u2 * (k**2 - k**4 / 2)
    )
    expected = 1 - blocked / (np.pi * (1 - u1 / 3 - u2 / 6))
    assert quadratic_ld_flux(0.0, k, u1, u2) == pytest.approx(expected, abs=1e-14)
    # ... and the flux is continuous there.
    assert quadratic_ld_flux(1e-9, k, u1, u2) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("u1,u2", LIMB_DARKENING)
def test_planet_covering_the_whole_star(u1, u2):
    flux = quadratic_ld_flux(np.array([0.0, 0.1, 0.2]), 1.2, u1, u2)
    np.testing.assert_allclose(flux, 0.0, atol=1e-14)
    assert quadratic_ld_flux(0.0, 1.0, u1, u2) == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("u1,u2", LIMB_DARKENING)
def test_zero_radius_planet_blocks_nothing(u1, u2):
    z = np.linspace(0.0, 1.5, 31)
    assert np.all(quadratic_ld_flux(z, 0.0, u1, u2) == 1.0)


@pytest.mark.parametrize("u1,u2", LIMB_DARKENING)
@pytest.mark.parametrize("k", [0.05, 0.15, 0.3])
def test_flux_is_continuous_across_contact_points(k, u1, u2):
    # First/fourth contact (z = 1 + k), second/third contact (z = 1 - k) and
    # the planet's edge crossing the centre of the star (z = k).
    for z_contact in (1 + k, 1 - k, k):
        z = z_contact + np.array([-1e-10, 0.0, 1e-10])
        flux = quadratic_ld_flux(z, k, u1, u2)
        assert np.all(np.isfinite(flux))
        assert np.ptp(flux) < 1e-8


@pytest.mark.parametrize("u1,u2", LIMB_DARKENING + [(1.0, 0.0), (0.0, 1.0)])
@pytest.mark.parametrize("k", [0.01, 0.1, 0.3, 0.5])
def test_quadrature_is_converged(monkeypatch, k, u1, u2):
    # The fixed rule must agree with a much finer one, including right next to
    # the contact points, where the integrand is hardest.
    offsets = 10.0 ** np.linspace(-12, -1, 300)
    z = np.concatenate(
        [np.linspace(0.0, 1 + k, 501)]
        + [c + sign * offsets for c in (k, 1 - k, 1 + k) for sign in (1, -1)]
    )
    z = z[z >= 0]
    flux = quadratic_ld_flux(z, k, u1, u2)
    steps, weights = model._quadrature_rule(400)
    monkeypatch.setattr(model, "_STEPS", steps)
    monkeypatch.setattr(model, "_WEIGHTS", weights)
    assert np.max(np.abs(flux - quadratic_ld_flux(z, k, u1, u2))) < 1e-9


def test_limb_darkening_moves_flux_towards_the_centre():
    k = 0.1
    # Deeper than the uniform disc at mid-transit, shallower near the limb.
    assert quadratic_ld_flux(0.0, k, 0.4, 0.2) < quadratic_ld_flux(0.0, k, 0.0, 0.0)
    assert quadratic_ld_flux(0.95, k, 0.4, 0.2) > quadratic_ld_flux(0.95, k, 0.0, 0.0)


def test_shapes_and_scalar_input():
    z = np.linspace(0.0, 1.4, 24).reshape(2, 3, 4)
    flux = quadratic_ld_flux(z, 0.1, 0.3, 0.2)
    assert flux.shape == z.shape
    assert flux.dtype == np.float64
    for index in [(0, 0, 0), (1, 1, 2), (1, 2, 3)]:
        assert float(quadratic_ld_flux(z[index], 0.1, 0.3, 0.2)) == flux[index]
    assert np.shape(quadratic_ld_flux(0.5, 0.1, 0.3, 0.2)) == ()
    # Lists and negative separations are accepted (z is a distance).
    np.testing.assert_array_equal(
        quadratic_ld_flux([-0.5, 0.5], 0.1, 0.3, 0.2), quadratic_ld_flux(0.5, 0.1, 0.3, 0.2)
    )


def test_input_is_not_modified():
    z = np.linspace(0.0, 1.5, 50)
    z_before = z.copy()
    quadratic_ld_flux(z, 0.1, 0.3, 0.2)
    np.testing.assert_array_equal(z, z_before)


def test_nan_propagates_instead_of_becoming_one():
    flux = quadratic_ld_flux(np.array([0.2, np.nan, 3.0]), 0.1, 0.3, 0.2)
    assert np.isnan(flux[1])
    assert flux[0] < 1.0 and flux[2] == 1.0
    lc = transit_flux(np.array([0.0, np.nan, 1.0]), 0.0, 3.0, 0.1, 9.0, 88.0, 0.3, 0.2)
    assert np.isnan(lc[1])
    assert lc[0] < 1.0 and lc[2] == 1.0
    assert np.all(np.isnan(transit_flux(np.array([0.0, 1.0]), np.nan, 3.0, 0.1, 9.0, 88.0, 0.3, 0.2)))


def test_negative_radius_ratio_is_rejected():
    with pytest.raises(ValueError):
        quadratic_ld_flux(np.array([0.0, 0.5]), -0.1, 0.3, 0.2)


# --------------------------------------------------------------------------
# transit_flux
# --------------------------------------------------------------------------


def test_transit_flux_is_symmetric_and_periodic():
    args = (0.1, 8.8, 87.5, 0.3, 0.2)
    dt = np.linspace(0.0, 0.2, 401)
    before = transit_flux(5.0 - dt, 5.0, PERIOD, *args)
    after = transit_flux(5.0 + dt, 5.0, PERIOD, *args)
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-12)
    later = transit_flux(5.0 + 10 * PERIOD + dt, 5.0, PERIOD, *args)
    np.testing.assert_allclose(later, after, rtol=0, atol=1e-10)


def test_transit_flux_combines_the_two_functions():
    t = np.linspace(-1.0, 5.0, 3001)
    t0, period, k, a_rs, inc, u1, u2 = 0.2, 3.0, 0.12, 7.5, 86.0, 0.35, 0.15
    z, in_front = orbit_separation(t, t0, period, a_rs, inc)
    expected = np.where(in_front, quadratic_ld_flux(z, k, u1, u2), 1.0)
    np.testing.assert_array_equal(transit_flux(t, t0, period, k, a_rs, inc, u1, u2), expected)
    assert np.shape(transit_flux(t0, t0, period, k, a_rs, inc, u1, u2)) == ()


def test_non_transiting_orbit_is_flat():
    t = np.linspace(0.0, 10.0, 2001)
    flux = transit_flux(t, 0.0, 3.0, 0.1, 8.8, inclination(1.2), 0.3, 0.2)
    assert np.all(flux == 1.0)
