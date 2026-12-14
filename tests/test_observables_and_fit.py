"""Tests for the observables mapping and the TransitFit class."""

import numpy as np
import pytest
import astropy.units as u

from transitprimer import (transit_flux, observables_to_physical,
                          physical_to_observables, max_flat_duration,
                          b_from_t23, t23_from_b, orbit_from_b, TransitFit)

CASES = [  # k, b, a_rs, period [d]
    (0.1209, 0.50, 8.76, 3.52475),
    (0.05, 0.0, 15.0, 6.2),
    (0.03, 0.90, 11.0, 9.5),
    (0.15, 0.30, 3.2, 0.9),
    (0.30, 0.65, 5.0, 2.0),
]


@pytest.mark.parametrize("k,b,a_rs,period", CASES)
def test_round_trip(k, b, a_rs, period):
    delta_F, t_14, t_23 = physical_to_observables(k, b, a_rs, period)
    k2, b2, a2, inc2 = observables_to_physical(delta_F, t_14, t_23, period)
    assert k2 == pytest.approx(k, rel=1e-10)
    assert b2 == pytest.approx(b, abs=1e-7)
    assert a2 == pytest.approx(a_rs, rel=1e-9)
    # near b = 0 the inclination is ill-conditioned (b comes from a square
    # root of a rounding-level number), hence the looser tolerance
    assert inc2 == pytest.approx(np.degrees(np.arccos(b / a_rs)), abs=1e-5)


@pytest.mark.parametrize("k,b,a_rs,period", CASES)
def test_durations_are_the_model_contact_times(k, b, a_rs, period):
    """t_14 and t_23 must be where the model light curve actually starts to
    dip and where the planet is first fully on the disc."""
    delta_F, t_14, t_23 = physical_to_observables(k, b, a_rs, period)
    inc = np.degrees(np.arccos(b / a_rs))
    eps = 2e-6 * period
    for sign in (-1, 1):
        outside = transit_flux(sign * (0.5 * t_14 + eps), 0.0, period, k,
                               a_rs, inc, 0.0, 0.0)
        inside = transit_flux(sign * (0.5 * t_14 - eps), 0.0, period, k,
                              a_rs, inc, 0.0, 0.0)
        assert outside == 1.0 and inside < 1.0
        # with a uniform disc the flux is exactly 1 - k^2 between 2nd and 3rd
        full = transit_flux(sign * (0.5 * t_23 - eps), 0.0, period, k,
                            a_rs, inc, 0.0, 0.0)
        partial = transit_flux(sign * (0.5 * t_23 + eps), 0.0, period, k,
                               a_rs, inc, 0.0, 0.0)
        assert full == pytest.approx(1.0 - k ** 2, abs=1e-12)
        assert partial > 1.0 - k ** 2


def test_invalid_observables_give_nan():
    assert np.isnan(observables_to_physical(0.01, 3.0, 3.5, 80.0)[2])   # t23 > t14
    assert np.isnan(observables_to_physical(-0.01, 3.0, 2.0, 80.0)[2])  # depth < 0
    longest = max_flat_duration(0.0146, 3.0, 84.0)
    assert np.isnan(observables_to_physical(0.0146, 3.0, longest * 1.01, 84.0)[2])
    assert np.isfinite(observables_to_physical(0.0146, 3.0, longest * 0.99, 84.0)[2])


def test_central_transit_has_the_longest_flat_bottom():
    k, a_rs, period = 0.1, 9.0, 4.0
    _, t_14, t_23 = physical_to_observables(k, 0.0, a_rs, period)
    assert max_flat_duration(k ** 2, t_14, period) == pytest.approx(t_23, rel=1e-10)


def _synthetic(seed=3, sigma=4e-4):
    rng = np.random.default_rng(seed)
    truth = dict(t0=2459000.3, P=4.1, k=0.08, b=0.35, a_rs=10.5, u1=0.35, u2=0.2)
    time = 2458995.0 + np.arange(0, 26.0, 2.0 / 1440.0)
    inc = np.degrees(np.arccos(truth["b"] / truth["a_rs"]))
    flux = transit_flux(time, truth["t0"], truth["P"], truth["k"],
                        truth["a_rs"], inc, truth["u1"], truth["u2"])
    flux = flux + sigma * rng.standard_normal(time.size)
    delta_F, t_14, t_23 = physical_to_observables(
        truth["k"], truth["b"], truth["a_rs"], truth["P"])
    truth.update(delta_F=delta_F, t_14=t_14 * 24, t_23=t_23 * 24)
    return time, flux, np.full(time.size, sigma), truth


def _with_priors(fit, truth):
    fit.set_prior("t0", truth["t0"] + 0.004, truth["t0"] - 0.05, truth["t0"] + 0.05)
    fit.set_prior("P", truth["P"] * 1.0002, truth["P"] * 0.998, truth["P"] * 1.002)
    fit.set_prior("delta_F", 0.008, 0.002, 0.02)
    fit.set_prior("t_14", 3.0 * u.hour, 1.5 * u.hour, 5.0 * u.hour)
    fit.set_prior("t_23", 2.0, 0.2, 4.5)
    return fit


def test_quantities_are_converted():
    time, flux, err, truth = _synthetic()
    fit = TransitFit(time, flux, err)
    fit.set_prior("t_14", 180 * u.min, 0.0625 * u.day, 5 * u.hour)
    assert fit.priors["t_14"] == pytest.approx((3.0, 1.5, 5.0))
    fit.set_prior("delta_F", 1.5 * u.percent, 0.5 * u.percent, 3 * u.percent)
    assert fit.priors["delta_F"] == pytest.approx((0.015, 0.005, 0.03))
    with pytest.raises(ValueError):
        fit.set_prior("t_14", 3 * u.m, 1 * u.m, 5 * u.m)


def test_check_catches_mistakes(capsys):
    time, flux, err, truth = _synthetic()
    fit = TransitFit(time, flux, err)
    assert fit.check() is False                      # nothing set yet
    _with_priors(fit, truth)
    assert fit.check() is True
    fit.set_prior("t_23", 3.5, 0.2, 4.5)             # longer than t_14 = 3
    assert fit.check() is False
    fit.set_prior("t_23", 2.95, 0.2, 4.5)            # shorter, but impossible
    assert fit.check() is False
    assert "at most" in capsys.readouterr().out
    fit.set_prior("t_23", 2.0, 0.2, 4.5)
    fit.set_prior("t0", truth["t0"] + 400, truth["t0"] + 399, truth["t0"] + 401)
    assert fit.check() is False
    fit.set_prior("t0", truth["t0"], truth["t0"] + 0.1, truth["t0"] - 0.1)
    assert fit.check() is False                      # bounds the wrong way round


def test_injection_recovery():
    time, flux, err, truth = _synthetic()
    fit = _with_priors(TransitFit(time, flux, err), truth)
    fit.run(steps=600, warmup=300, walkers=32, seed=11, progress=False)
    flat = fit.flat_chain
    names = ["t0", "P", "delta_F", "t_14", "t_23"]
    for i, name in enumerate(names):
        lo, med, hi = np.percentile(flat[:, i], [15.87, 50, 84.13])
        sigma = 0.5 * (hi - lo)
        assert abs(med - truth[name]) < 4 * sigma, name
    scale = np.median(flat[:, 8])
    assert scale == pytest.approx(1.0, abs=0.05)
    derived = fit.derived()
    for name in ("k", "b", "a_rs"):
        lo, med, hi = np.percentile(derived[name].value, [15.87, 50, 84.13])
        assert abs(med - truth[name]) < 4 * 0.5 * (hi - lo), name
    assert fit.samples["t_14"].unit == u.hour


def test_check_notices_a_wrong_period_and_a_wrong_t0(capsys):
    time, flux, err, truth = _synthetic()
    fit = _with_priors(TransitFit(time, flux, err), truth)
    assert fit.check() is True
    assert "All checks passed" in capsys.readouterr().out
    # a period 0.03 d out: the model drifts off the transits far from t0
    fit.set_prior("P", truth["P"] + 0.03, truth["P"] + 0.02, truth["P"] + 0.04)
    assert fit.check() is True                  # a warning, not a problem
    assert "wrong period" in capsys.readouterr().out
    # t0 half an orbit out: no dip where the model puts the transits
    fit = _with_priors(TransitFit(time, flux, err), truth)
    late = truth["t0"] + 0.5 * truth["P"]
    fit.set_prior("t0", late, late - 0.05, late + 0.05)
    assert fit.check() is True
    assert "do not dip" in capsys.readouterr().out
    # double the period: the data also dip halfway between predicted transits
    fit = _with_priors(TransitFit(time, flux, err), truth)
    fit.set_prior("P", 2 * truth["P"], 2 * truth["P"] - 0.01, 2 * truth["P"] + 0.01)
    fit.check()
    assert "half" in capsys.readouterr().out


def test_impossible_values_still_plot(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    time, flux, err, truth = _synthetic()
    fit = _with_priors(TransitFit(time, flux, err), truth)
    fit.set_prior("t_23", 2.95, 0.2, 4.5)       # longer than a central transit allows
    assert fit.check(verbose=False) is False
    figures = fit.plot_initial_guess()          # must draw the data, not crash
    assert len(figures) == 3
    plt.close("all")


def test_walkthrough_story():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from transitprimer.graphics import fitting as walkthrough
    steps = walkthrough._story()[4]
    assert [s["accepted"] for s in steps] == [True, False, True, False, True]
    assert steps[3]["alpha"] == pytest.approx(0.35, abs=0.005)
    assert steps[4]["alpha"] == pytest.approx(0.60, abs=0.005)
    assert all(np.isfinite(s["chi2_proposed"]) for s in steps)
    for stage in range(walkthrough.n_stages()):
        plt.close(walkthrough._draw_stage(stage))


def test_simulated_transit_is_recovered(capsys):
    from transitprimer import simulated_transit, SIMULATED_TRUTH
    time, flux, err = simulated_transit()
    assert time.shape == flux.shape == err.shape
    fit = TransitFit(time, flux, err)
    fit.set_prior("t0", 2460010.22, 2460010.12, 2460010.32)
    fit.set_prior("P", 4.003, 3.993, 4.013)
    fit.set_prior("delta_F", 0.012, 0.003, 0.03)
    fit.set_prior("t_14", 3.0, 1.5, 5.0)
    fit.set_prior("t_23", 1.5, 0.1, 4.5)
    assert fit.check() is True
    assert "All checks passed" in capsys.readouterr().out
    fit.run(steps=1200, warmup=300, seed=2, progress=False)
    flat = fit.flat_chain
    for i, name in enumerate(["t0", "P", "delta_F", "t_14", "t_23"]):
        lo, med, hi = np.percentile(flat[:, i], [15.87, 50, 84.13])
        assert abs(med - SIMULATED_TRUTH[name]) < 4 * 0.5 * (hi - lo), name
    # the deliberately bad period used in the notebook must be flagged
    fit.set_prior("t0", 2460010.2, 2460010.1, 2460010.3)
    fit.set_prior("P", 4.07, 4.05, 4.09)
    fit.check()
    assert "wrong period" in capsys.readouterr().out


def test_plot_data_and_unfinished_priors(monkeypatch, capsys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    time, flux, err, truth = _synthetic()
    fit = TransitFit(time, flux, err)            # no priors needed to look
    assert fit.plot_data() is not None
    first = float(np.floor(time[0]))
    zoom = fit.plot_data(start=1.0, end=2.0)     # numbers on the time axis
    same = fit.plot_data(start=first + 1.0, end=first + 2.0)   # or full BJD
    assert zoom.axes[0].get_xlim() == same.axes[0].get_xlim() == (1.0, 2.0)
    with pytest.raises(ValueError, match="no data"):
        fit.plot_data(start=5000.0, end=5001.0)
    with pytest.raises(ValueError, match="before"):
        fit.plot_data(start=2.0, end=1.0)
    plt.close("all")
    # a prior left half filled in is reported, not a crash
    fit = _with_priors(TransitFit(time, flux, err), truth)
    fit.set_prior("P", None, None, None)
    fit.set_prior("t0", truth["t0"], None, truth["t0"] + 0.1)
    assert fit.check() is False
    out = capsys.readouterr().out
    assert "P: value, lower, upper still say None" in out
    assert "t0: lower still says None" in out
    # t0 typed as the number on the time axis
    fit = _with_priors(TransitFit(time, flux, err), truth)
    on_axis = truth["t0"] - first
    fit.set_prior("t0", on_axis, on_axis - 0.05, on_axis + 0.05)
    assert fit.check() is False
    assert f"did you mean {truth['t0']:.4f}" in capsys.readouterr().out


# ------------------------------------------------------------------ grazing
GRAZING = [  # k, b, a_rs, period [d]: all with 1 - k < b < 1 + k
    (0.10, 0.95, 9.0, 4.0),
    (0.10, 1.05, 9.0, 4.0),
    (0.30, 1.20, 5.0, 2.0),
    (0.05, 0.951, 15.0, 6.2),
    (0.15, 1.00, 8.0, 3.0),
]


@pytest.mark.parametrize("k,b,a_rs,period", GRAZING)
def test_grazing_round_trip(k, b, a_rs, period):
    # without the switch a grazing transit has no t_23, as before
    _, t_14, t_23 = physical_to_observables(k, b, a_rs, period)
    assert np.isfinite(t_14) and np.isnan(t_23)
    delta_F, t_14, t_23 = physical_to_observables(k, b, a_rs, period,
                                                  grazing=True)
    assert t_23 < 0.0
    assert np.isnan(observables_to_physical(delta_F, t_14, t_23, period)[1])
    k2, b2, a2, inc2 = observables_to_physical(delta_F, t_14, t_23, period,
                                               grazing=True)
    assert k2 == pytest.approx(k, rel=1e-10)
    assert b2 == pytest.approx(b, rel=1e-9)
    assert a2 == pytest.approx(a_rs, rel=1e-9)
    assert inc2 == pytest.approx(np.degrees(np.arccos(b / a_rs)), abs=1e-7)


def test_grazing_joins_on_at_zero():
    """t_23 = 0 is the planet's limb touching the star's limb, b = 1 - k, and
    the mapping is continuous through it."""
    k, period, t_14 = 0.1, 4.0, 0.08
    b = [observables_to_physical(k ** 2, t_14, t_23, period, grazing=True)[1]
         for t_23 in (1e-7, 0.0, -1e-7)]
    assert b[1] == pytest.approx(1.0 - k, abs=1e-12)
    assert b[0] < b[1] < b[2]
    assert b[2] - b[0] < 1e-6
    # non-grazing values are unchanged by the switch
    for k_, b_, a_, p_ in CASES:
        obs = physical_to_observables(k_, b_, a_, p_)
        assert physical_to_observables(k_, b_, a_, p_, grazing=True) == \
            pytest.approx(obs)
        assert observables_to_physical(*obs, p_, grazing=True) == \
            pytest.approx(observables_to_physical(*obs, p_))
    # a planet that misses the star has no durations at all
    assert np.isnan(physical_to_observables(0.1, 1.2, 9.0, 4.0, grazing=True)[1])
    assert np.isnan(physical_to_observables(0.1, 1.2, 9.0, 4.0, grazing=True)[2])


def test_grazing_needs_a_negative_lower_bound(capsys):
    time, flux, err, truth = _synthetic()
    fit = _with_priors(TransitFit(time, flux, err), truth)
    start, lower, upper = fit._prior_arrays()
    grazing_point = start.copy()
    grazing_point[4] = -0.5
    assert fit.grazing is False
    assert fit.log_prior(start, lower, upper) == 0.0
    fit.set_prior("t_23", 2.0, -1.0, 4.5)
    assert fit.grazing is True
    start, lower, upper = fit._prior_arrays()
    assert fit.log_prior(grazing_point, lower, upper) == 0.0
    assert np.isfinite(fit.log_probability(grazing_point, lower, upper))
    assert fit.check() is True
    assert "NOTE" in capsys.readouterr().out
    fit.set_prior("t_23", -0.5, -1.0, 4.5)           # may start grazing too
    assert fit.check() is True
    fit.set_prior("t_23", 2.0, -60.0, 4.5)           # beyond half the orbit
    assert fit.check() is False


def test_grazing_transit_is_recovered():
    rng = np.random.default_rng(11)
    k, b, a_rs, period, t0, sigma = 0.15, 1.0, 8.0, 3.0, 2459001.1, 3e-4
    inc = np.degrees(np.arccos(b / a_rs))
    time = 2458999.0 + np.arange(0, 13.0, 2.0 / 1440.0)
    flux = transit_flux(time, t0, period, k, a_rs, inc, 0.3, 0.2)
    flux = flux + sigma * rng.standard_normal(time.size)
    _, t_14, t_23 = physical_to_observables(k, b, a_rs, period, grazing=True)
    fit = TransitFit(time, flux, np.full(time.size, sigma))
    fit.set_prior("t0", t0 + 0.002, t0 - 0.03, t0 + 0.03)
    fit.set_prior("P", period, period * 0.999, period * 1.001)
    fit.set_prior("delta_F", 0.02, 0.004, 0.09)
    fit.set_prior("t_14", t_14 * 24 * 1.05, 0.5 * t_14 * 24, 2 * t_14 * 24)
    fit.set_prior("t_23", 0.2, -2.0, 2.0)
    fit.run(steps=1500, warmup=300, seed=5, progress=False)
    samples = fit.samples
    assert np.median(samples["t_23"].value) < 0.0
    assert np.median(samples["t_14"].value) == pytest.approx(t_14 * 24, rel=0.05)
    derived = fit.derived()
    assert np.all(np.isfinite(derived["b"].value))
    # b and k trade off in a grazing transit, so only b is checked, loosely
    assert np.median(derived["b"].value) == pytest.approx(b, abs=0.12)
    assert "grazing" in fit.summary().loc["t_23", "meaning"]


# ------------------------------------------- the walkers step in b (0.4.0)
@pytest.mark.parametrize("k,b,a_rs,period", CASES + GRAZING)
def test_b_conversions_agree_with_the_exact_mapping(k, b, a_rs, period):
    delta_F, t_14, t_23 = physical_to_observables(k, b, a_rs, period,
                                                  grazing=True)
    assert t23_from_b(delta_F, t_14, b, period, grazing=True) == \
        pytest.approx(t_23, rel=1e-9, abs=1e-12)
    assert b_from_t23(delta_F, t_14, t_23, period, grazing=True) == \
        pytest.approx(b, abs=1e-7)
    k2, a2, inc2 = orbit_from_b(delta_F, t_14, b, period)
    assert k2 == pytest.approx(k, rel=1e-12)
    assert a2 == pytest.approx(a_rs, rel=1e-9)
    assert inc2 == pytest.approx(np.degrees(np.arccos(b / a_rs)), abs=1e-9)


def test_t23_from_b_at_the_edges():
    k, period, t_14 = 0.1, 4.0, 0.08
    # a central crossing has the longest flat bottom
    assert t23_from_b(k ** 2, t_14, 0.0, period) == \
        pytest.approx(max_flat_duration(k ** 2, t_14, period), rel=1e-12)
    # b = 1 - k: the planet's limb touches the star's, no flat bottom left
    assert t23_from_b(k ** 2, t_14, 1.0 - k, period) == pytest.approx(0.0, abs=1e-12)
    # grazing: NaN unless switched on, then negative
    assert np.isnan(t23_from_b(k ** 2, t_14, 0.95, period))
    assert t23_from_b(k ** 2, t_14, 0.95, period, grazing=True) < 0.0
    # a planet that misses the star, or a negative b, describes no transit
    assert np.isnan(t23_from_b(k ** 2, t_14, 1.1, period, grazing=True))
    assert np.all(np.isnan(orbit_from_b(k ** 2, t_14, -0.1, period)))
    # arrays keep their shape
    assert t23_from_b(np.full((3, 2), k ** 2), t_14, np.zeros((3, 2)),
                      period).shape == (3, 2)


def test_prior_is_flat_in_b_when_the_data_cannot_tell():
    """With error bars so large that the light curve says nothing about the
    transit's shape, the samples follow the prior: flat in b, not piled up
    near the star's edge as a flat prior on t_23 would put them."""
    time, flux, err, truth = _synthetic()
    fit = _with_priors(TransitFit(time[::20], flux[::20], err[::20] * 1e4),
                       truth)
    fit.set_prior("t_23", 2.0, 0.01, 4.5)
    fit.run(steps=2500, warmup=200, seed=1, progress=False)
    b = fit.flat_sampled_chain[:, 4]
    k = np.sqrt(fit.flat_chain[:, 2])
    assert 0.4 < np.mean(b < 0.5 * (1.0 - k)) < 0.6
    # a flat prior on t_23 would have put about 7% there; the samples, read
    # as t_23, still keep to the limits given
    t_23 = fit.flat_chain[:, 4]
    assert t_23.min() >= 0.01 and t_23.max() <= 4.5


def test_t23_limits_are_kept_and_both_chains_agree(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    time, flux, err, truth = _synthetic()
    fit = _with_priors(TransitFit(time, flux, err), truth)
    fit.set_prior("delta_F", truth["delta_F"], 0.002, 0.02)
    fit.set_prior("t_14", truth["t_14"], 1.5, 5.0)
    lo, hi = truth["t_23"] - 0.1, truth["t_23"] + 0.3
    fit.set_prior("t_23", truth["t_23"], lo, hi)
    fit.run(steps=600, warmup=150, seed=4, progress=False)
    assert fit.names[4] == "t_23" and fit.sampled_names[4] == "b"
    t_23 = fit.chain[..., 4]
    assert t_23.min() >= lo and t_23.max() <= hi
    back = t23_from_b(fit.chain[..., 2], fit.chain[..., 3] / 24,
                      fit.sampled_chain[..., 4], fit.chain[..., 1]) * 24
    assert back == pytest.approx(t_23, rel=1e-10)
    assert fit.derived()["b"].value == pytest.approx(fit.flat_sampled_chain[:, 4])
    # every column other than t_23 / b is the same in the two chains
    others = [i for i in range(len(fit.names)) if i != 4]
    assert np.array_equal(fit.chain[..., others], fit.sampled_chain[..., others])
    assert fit.plot_chains(sampled=True) is not None
    assert fit.plot_corner(parameters=["delta_F", "t_14", "b"],
                           sampled=True) is not None
    with pytest.raises(ValueError, match="sampled=True"):
        fit.plot_corner(parameters=["b"])
    plt.close("all")


# ------------------------------------------------- priors table and checks
def _priors_file(tmp_path, truth, open_rows=("t0", "P", "delta_F")):
    rows = {"t0": (truth["t0"], truth["t0"] - 0.05, truth["t0"] + 0.05),
            "P": (truth["P"], truth["P"] * 0.998, truth["P"] * 1.002),
            "delta_F": (0.008, 0.002, 0.02), "t_14": (3.0, 1.5, 5.0),
            "t_23": (2.0, 0.2, 4.5), "u1": (0.3, 0.0, 1.0)}
    lines = ["name,value,lower,upper"]
    for name, numbers in rows.items():
        cells = ("<VALUE>", "<LOWER>", "<UPPER>") if name in open_rows \
            else numbers
        lines.append(",".join([name, *map(str, cells)]))
    path = tmp_path / "priors.csv"
    path.write_text("\n".join(lines) + "\n")
    return path, rows


def test_priors_from_csv(tmp_path):
    time, flux, err, truth = _synthetic()
    path, rows = _priors_file(tmp_path, truth)
    fit = TransitFit(time, flux, err)
    blank = {"value": None, "lower": None, "upper": None}

    with pytest.raises(ValueError) as error:         # nothing filled in
        fit.set_priors_from_csv(path, {name: dict(blank) for name in rows})
    assert "t0: still needs value, lower, upper" in str(error.value)
    assert fit.priors["t0"] is None                  # and nothing was set

    filled = {"t0": dict(zip(("value", "lower", "upper"), rows["t0"])),
              "P": rows["P"],                         # a plain tuple is fine
              "delta_F": {"value": 0.008, "lower": 0.002, "upper": None},
              "t_14": {"value": 3.0, "lower": 1.5, "upper": 5.0}}
    with pytest.raises(ValueError) as error:
        fit.set_priors_from_csv(path, filled)
    assert "delta_F: still needs upper" in str(error.value)
    assert "t_14: is already set" in str(error.value)

    filled["delta_F"]["upper"] = 0.02
    filled["t_14"] = dict(blank)
    filled["t_23"] = dict(blank)
    assert fit.set_priors_from_csv(path, filled) == ["t0", "P", "delta_F"]
    assert fit.priors["delta_F"] == pytest.approx((0.008, 0.002, 0.02))
    assert fit.priors["t_14"] == pytest.approx((3.0, 1.5, 5.0))
    assert fit.priors["u2"] == pytest.approx((0.2, -0.5, 1.0))   # default kept
    assert fit.check(verbose=False) is True


def test_check_measured_to_and_long_period(capsys):
    time, flux, err, truth = _synthetic()
    fit = _with_priors(TransitFit(time, flux, err), truth)
    assert fit.check() is True
    assert "All checks passed." in capsys.readouterr().out
    # the period prior is +-0.2% wide; a measurement good to 1% cannot back it
    assert fit.check(measured_to={"P": 0.01 * truth["P"],
                                  "t0": 15 * u.min}) is True
    out = capsys.readouterr().out
    assert "WARNING  P: your prior is" in out and "t0:" not in out
    assert fit.check(measured_to={"t0": 3 * u.hour}) is True
    assert "WARNING  t0:" in capsys.readouterr().out
    with pytest.raises(KeyError):
        fit.check(measured_to={"period": 0.01})
    # one transit only: a period cannot be measured from it
    keep = np.abs(time - truth["t0"]) < 1.0
    short = _with_priors(TransitFit(time[keep], flux[keep], err[keep]), truth)
    short.check()
    assert "fewer than two transits" in capsys.readouterr().out


# ------------------------------------------------------ several light curves
def _two_sectors(seed=4):
    """The planet of _synthetic observed twice, about two years apart, with a
    different flux offset in each light curve and error bars that are too
    small by half in the second."""
    rng = np.random.default_rng(seed)
    truth = dict(t0=2459000.3, P=4.1, k=0.08, b=0.35, a_rs=10.5, u1=0.35, u2=0.2)
    inc = np.degrees(np.arccos(truth["b"] / truth["a_rs"]))
    parts = []
    for name, start, offset, sigma, quoted in (("A", 2458995.0, 3e-4, 4e-4, 4e-4),
                                               ("B", 2459715.0, -2e-4, 6e-4, 4e-4)):
        time = start + np.arange(0, 20.0, 2.0 / 1440.0)
        flux = transit_flux(time, truth["t0"], truth["P"], truth["k"],
                            truth["a_rs"], inc, truth["u1"], truth["u2"])
        flux = flux + offset + sigma * rng.standard_normal(time.size)
        parts.append((name, time, flux, np.full(time.size, quoted)))
    delta_F, t_14, t_23 = physical_to_observables(
        truth["k"], truth["b"], truth["a_rs"], truth["P"])
    truth.update(delta_F=delta_F, t_14=t_14 * 24, t_23=t_23 * 24)
    return parts, truth


def _joint(parts):
    return TransitFit(np.concatenate([p[1] for p in parts]),
                      np.concatenate([p[2] for p in parts]),
                      np.concatenate([p[3] for p in parts]),
                      sector=np.concatenate([np.full(p[1].size, p[0])
                                             for p in parts]))


def test_several_light_curves_have_their_own_offsets(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    parts, truth = _two_sectors()
    fit = _joint(parts)
    assert fit.n_sectors == 2 and fit.sector_names == ["A", "B"]
    assert fit.names[:7] == ["t0", "P", "delta_F", "t_14", "t_23", "u1", "u2"]
    assert fit.names[7:] == ["offset_A", "error_scale_A",
                             "offset_B", "error_scale_B"]
    fit.set_prior("t0", truth["t0"] + 0.003, truth["t0"] - 0.05, truth["t0"] + 0.05)
    fit.set_prior("P", truth["P"] + 2e-5, truth["P"] - 2e-4, truth["P"] + 2e-4)
    fit.set_prior("delta_F", 0.008, 0.002, 0.02)
    fit.set_prior("t_14", 3.0, 1.5, 5.0)
    fit.set_prior("t_23", 2.0, 0.2, 4.5)
    fit.set_prior("offset", 0.0, -0.02, 0.02)        # both light curves at once
    assert fit.priors["offset_A"] == fit.priors["offset_B"] == (0.0, -0.02, 0.02)
    with pytest.raises(KeyError):
        fit.set_prior("offset_C", 0.0, -0.01, 0.01)
    assert fit.check(verbose=False) is True
    fit.plot_data(); fit.plot_initial_guess()

    fit.run(steps=1500, warmup=300, seed=2, progress=False)
    assert fit.chain.shape[1:] == (40, 11)
    table = fit.summary()
    values = {name: float(table.loc[name, "median"]) for name in fit.names}
    errors = {name: 0.5 * (float(table.loc[name, "minus"])
                           + float(table.loc[name, "plus"])) for name in fit.names}
    assert values["offset_A"] == pytest.approx(3e-4, abs=5 * errors["offset_A"])
    assert values["offset_B"] == pytest.approx(-2e-4, abs=5 * errors["offset_B"])
    assert values["offset_A"] - values["offset_B"] > 3e-4
    assert values["error_scale_A"] == pytest.approx(1.0, abs=0.06)
    assert values["error_scale_B"] == pytest.approx(1.5, abs=0.09)
    assert values["delta_F"] == pytest.approx(truth["delta_F"], abs=5 * errors["delta_F"])
    assert values["P"] == pytest.approx(truth["P"], abs=5 * errors["P"])
    # two years between the light curves pin the period down far better
    # than twenty days can
    assert errors["P"] < 2e-5
    theta = fit.median
    assert fit.offsets(theta, [parts[0][1][5], parts[1][1][5]]) == \
        pytest.approx([values["offset_A"], values["offset_B"]], abs=1e-6)
    fit.plot_fit(); fit.plot_chains(); fit.plot_corner()
    assert set(fit.samples) == set(fit.names)

    # the same from files, and one light curve keeps the plain names
    paths = {}
    for name, time, flux, err in parts:
        paths[name] = tmp_path / f"TESS_{name}.csv"
        np.savetxt(paths[name], np.column_stack([time, flux, err]),
                   delimiter=",", header="time,flux,flux_err")
    again = TransitFit.from_csvs(paths)
    assert again.names == fit.names and again.time.size == fit.time.size
    assert TransitFit.from_csvs(list(paths.values())).sector_names == \
        ["TESS_A", "TESS_B"]
    one = TransitFit.from_csvs({"A": paths["A"]})
    assert one.n_sectors == 1 and one.names[7:] == ["offset", "error_scale"]


def test_derived_with_a_star():
    time, flux, err, truth = _synthetic()
    fit = _with_priors(TransitFit(time, flux, err), truth)
    fit.run(steps=600, warmup=200, seed=1, progress=False)
    plain = fit.derived()
    assert set(plain) == {"k", "b", "a_rs", "inc"}
    fixed = fit.derived(r_star=0.9, t_eff=5000 * u.K)
    assert set(fixed) == {"k", "b", "a_rs", "inc", "Rp", "a", "T_eq"}
    k, a_rs = plain["k"].value, plain["a_rs"].value
    assert fixed["Rp"].to_value(u.R_sun) == pytest.approx(0.9 * k)
    assert fixed["a"].to_value(u.R_sun) == pytest.approx(0.9 * a_rs)
    assert fixed["T_eq"].to_value(u.K) == pytest.approx(5000 / np.sqrt(2 * a_rs))
    assert fixed["Rp"].unit == u.R_earth and fixed["a"].unit == u.AU
    # an uncertain star widens the planet's radius, and only that
    drawn = fit.derived(r_star=(0.9, 0.09), t_eff=(5000, 100))
    assert np.std(drawn["Rp"].value) > 2 * np.std(fixed["Rp"].value)
    assert np.std(drawn["Rp"].value / k) == pytest.approx(
        0.09 * (u.R_sun / u.R_earth).to(1), rel=0.05)
    assert np.all(drawn["Rp"].value > 0)
    lopsided = fit.derived(r_star=(0.9 * u.R_sun, 0.01 * u.R_sun, 0.2 * u.R_sun))
    ratio = lopsided["Rp"].to_value(u.R_sun) / k
    assert np.mean(ratio > 0.9) == pytest.approx(0.5, abs=0.02)
    assert np.percentile(ratio, 84.13) - 0.9 > 5 * (0.9 - np.percentile(ratio, 15.87))
    assert "T_eq" not in lopsided
    with pytest.raises(ValueError):
        fit.derived(t_eff=5000)
    with pytest.raises(ValueError):
        fit.derived(r_star=(0.9, 0.1, 0.1, 0.1))
    table = fit.derived_summary(r_star=(0.9, 0.09), t_eff=(5000, 100))
    assert list(table.index) == ["k", "b", "a_rs", "inc", "Rp", "a", "T_eq"]
