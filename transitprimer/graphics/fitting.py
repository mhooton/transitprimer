"""What a fit tells you, and for how long.

:func:`mcmc_walkthrough` steps through how an MCMC walker decides where to go:
one proposal at a time, where the walker is, where it proposes to go, how well
each fits, the chance of accepting the move, and the random number that
settles it. :func:`ephemeris_forecast_figure` shows how fast the predicted time
of a future transit grows uncertain, and how much a second visit helps.

The plots of your own fit (``plot_data``, ``plot_fit``, ``plot_chains``,
``plot_corner`` and the rest) are methods of :class:`transitprimer.TransitFit`.
"""

import numpy as np
import matplotlib.pyplot as plt

from ..model import transit_flux
from ..observables import observables_to_physical
from .. import tess
from . import _widgets

__all__ = ["mcmc_walkthrough", "ephemeris_forecast_figure"]

_HOURS = 24.0
CURRENT, PROPOSED = "#17becf", "#1f3fbf"      # cyan and blue
YES, NO = "#1a8a1a", "#d62728"

# The simulated transit. Only the depth and the out-of-transit level (the
# offset) are explored here; everything else is held at its true value.
_TRUE = dict(period=4.0, delta_F=0.0100, t_14=2.6, t_23=1.6, u1=0.35, u2=0.20)
_SIGMA = 1200e-6
_DATA_SEED = 12        # fixes the simulated noise
_SEED = 42             # fixes the random numbers the walker draws


def _model(time, offset, delta_F):
    k, b, a_rs, inc = observables_to_physical(
        delta_F, _TRUE["t_14"] / _HOURS, _TRUE["t_23"] / _HOURS, _TRUE["period"])
    return transit_flux(time, 0.0, _TRUE["period"], k, a_rs, inc,
                        _TRUE["u1"], _TRUE["u2"]) + offset


def _story(seed=_SEED):
    """The data and the scripted sequence of proposals.

    The first three proposals are fixed. The last two are tuned so that each
    is a slightly worse fit than where the walker is, with acceptance chances
    of about 35% and 60%; the random numbers are genuinely drawn (from a fixed
    seed, so the story is the same every time).
    """
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng(_DATA_SEED)
    time = np.arange(-3.3, 3.3, 2.0 / 60.0) / _HOURS
    flux = _model(time, 0.0, _TRUE["delta_F"]) + _SIGMA * noise.standard_normal(time.size)

    def chi2(point):
        return float(np.sum(((flux - _model(time, *point)) / _SIGMA) ** 2))

    def tuned(current, target_alpha, direction):
        """Step away from `current` until the fit is worse by exactly the
        amount that gives `target_alpha`."""
        want = chi2(current) - 2.0 * np.log(target_alpha)
        lo, hi = 0.0, 1.0
        point = lambda s: (current[0] + s * direction[0], current[1] + s * direction[1])
        while chi2(point(hi)) < want:
            hi *= 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if chi2(point(mid)) < want else (lo, mid)
        return point(0.5 * (lo + hi))

    current = (0.0045, 0.0015)                 # (offset, delta_F): the start
    start = current
    scripted = [(0.0015, 0.0055), (-0.0070, 0.0240), (0.00015, 0.0097),
                ("tune", 0.35, (0.0, 1.0)), ("tune", 0.60, (1.0, 0.3))]
    steps = []
    for item in scripted:
        proposed = tuned(current, item[1], (item[2][0] * 1e-4, item[2][1] * 1e-4)) \
            if item[0] == "tune" else item
        c_now, c_new = chi2(current), chi2(proposed)
        alpha = 1.0 if c_new <= c_now else float(np.exp(-0.5 * (c_new - c_now)))
        draw = float(rng.uniform())
        accepted = draw < alpha
        steps.append(dict(current=current, proposed=proposed, chi2_current=c_now,
                          chi2_proposed=c_new, alpha=alpha, draw=draw,
                          accepted=accepted))
        if accepted:
            current = proposed
    return time, flux, start, chi2(start), steps


def n_stages():
    """How many stages the walkthrough has."""
    return 2 + 2 * len(_story()[4])


def _draw_stage(stage):
    """Draw one stage (0-based) and return the figure."""
    time, flux, start, chi2_start, steps = _story()
    hours = time * _HOURS
    fig, (ax, panel) = plt.subplots(
        1, 2, figsize=(12.5, 4.6), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.55, 1]})
    ax.plot(hours, flux, ".", color="0.72", ms=4, label="data")
    edges = np.linspace(hours[0], hours[-1], 23)
    index = np.digitize(hours, edges) - 1
    centres = 0.5 * (edges[:-1] + edges[1:])
    means = np.array([flux[index == i].mean() for i in range(22)])
    errors = np.array([flux[index == i].std(ddof=1) / np.sqrt((index == i).sum())
                       for i in range(22)])
    ax.errorbar(centres, means, errors, fmt="o", color="k", ms=4, label="binned data")
    ax.set_xlabel("Time from mid-transit [hours]")
    ax.set_ylabel("Normalised flux")
    ax.set_ylim(0.962, 1.012)
    grid = np.linspace(time[0], time[-1], 400)
    panel.axis("off")
    lines = []                                  # (text, colour, weight, size)

    def say(text, colour="k", weight="normal", size=11.5):
        lines.append((text, colour, weight, size))

    if stage == 0:
        ax.set_title("The data")
        say("A transit, measured every two minutes.", size=12)
        say("")
        say("The grey points are the measurements.")
        say("The black points are the same data")
        say("averaged in bins.")
        say("")
        say("We will let one walker explore two")
        say("parameters: the depth of the transit,")
        say("and the out-of-transit level.")
    elif stage == 1:
        ax.plot(grid * _HOURS, _model(grid, *start), color=CURRENT, lw=2.5,
                label="where the walker is")
        ax.set_title("The walker's starting point")
        say("The walker starts somewhere poor:", size=12)
        say("too high, and barely a dip.")
        say("")
        say("How well does it fit?")
        say(f"   $\\chi^2$ = {chi2_start:,.0f}", CURRENT, "bold", 13)
        say("")
        say("$\\chi^2$ adds up the mismatch between model")
        say("and data. Smaller is better; a good fit")
        say(f"here would be about {time.size}.")
    else:
        number, reveal = divmod(stage - 2, 2)
        step = steps[number]
        ax.plot(grid * _HOURS, _model(grid, *step["current"]), color=CURRENT,
                lw=2.5, label="where the walker is")
        ax.plot(grid * _HOURS, _model(grid, *step["proposed"]), color=PROPOSED,
                lw=2.5, label="proposed")
        ax.set_title(f"Proposal {number + 1} of {len(steps)}")
        delta = step["chi2_proposed"] - step["chi2_current"]
        say(f"Where the walker is:   $\\chi^2$ = {step['chi2_current']:,.1f}",
            CURRENT, "bold")
        say(f"Proposed:                    $\\chi^2$ = {step['chi2_proposed']:,.1f}",
            PROPOSED, "bold")
        say("")
        if delta <= 0:
            say(f"The proposal fits better ($\\Delta\\chi^2$ = {delta:,.1f}).")
            say("A better fit is always accepted:")
            say("   chance of accepting = 100%", weight="bold")
        else:
            ratio = np.exp(-0.5 * delta)
            say(f"The proposal fits worse ($\\Delta\\chi^2$ = +{delta:,.1f}).")
            if ratio < 5e-4:
                say("It is far less likely than where the")
                say("walker is:")
                say("   chance of accepting = 0%", weight="bold")
            else:
                say(f"It is $e^{{-{delta:.1f}/2}}$ = {ratio:.2f} times as likely as")
                say("where the walker is:")
                say(f"   chance of accepting = {100 * ratio:.0f}%", weight="bold")
        say("")
        if reveal:
            say(f"Random number between 0 and 1:  {step['draw']:.2f}")
            if step["accepted"]:
                say(f"{step['draw']:.2f} is below {step['alpha']:.2f}")
                say("✓  ACCEPTED: the walker moves here", YES, "bold", 13)
            else:
                say(f"{step['draw']:.2f} is not below {step['alpha']:.2f}")
                say("✗  REJECTED: the walker stays put", NO, "bold", 13)
        else:
            say("Now draw a random number between 0 and 1.", "0.35")
            say("If it is below the chance, the walker moves.", "0.35")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    y = 0.95
    for text, colour, weight, size in lines:
        panel.text(0.0, y, text, color=colour, fontweight=weight, fontsize=size,
                   transform=panel.transAxes, va="top")
        y -= 0.092
    return fig


@_widgets.notebook_style()
def mcmc_walkthrough(interactive=None, stage=None, scale=1.0):
    """Step through five moves of an MCMC walker, one stage at a time.

    In a notebook this shows *Back* and *Next* buttons.

    Parameters
    ----------
    interactive : bool or None
        ``None`` shows the buttons in a notebook; ``False`` draws every
        stage one after another instead.
    stage : int, optional
        Draw just this stage, counting from 1 to 12.
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.
    """
    total = n_stages()
    if stage is not None:
        if isinstance(stage, bool) or not 1 <= int(stage) <= total:
            raise ValueError(f"stage counts from 1 to {total}; got {stage!r}")
        fig = _draw_stage(int(stage) - 1)
        plt.show()
        return fig
    if interactive is None or interactive:
        try:
            import ipywidgets as widgets
            from IPython.display import display
            from IPython import get_ipython
            if get_ipython() is None:
                raise ImportError
        except ImportError:
            if interactive:
                print("Buttons are not available here; showing every stage.")
            interactive = False
        else:
            interactive = True
    if not interactive:
        for i in range(total):
            _draw_stage(i)
            plt.show()
        return None

    state = {"stage": 0}
    back = widgets.Button(description="◀ Back", layout=widgets.Layout(width="110px"))
    forward = widgets.Button(description="Next ▶", button_style="primary",
                             layout=widgets.Layout(width="110px"))
    label = widgets.Label()
    out = widgets.Output()

    def render():
        label.value = f"  Stage {state['stage'] + 1} of {total}"
        back.disabled = state["stage"] == 0
        forward.disabled = state["stage"] == total - 1
        with out:
            out.clear_output(wait=True)
            _draw_stage(state["stage"])
            plt.show()

    render = _widgets.restyled(render)   # the buttons redraw after we return

    def move(step):
        def handler(_):
            state["stage"] = min(total - 1, max(0, state["stage"] + step))
            render()
        return handler

    back.on_click(move(-1))
    forward.on_click(move(+1))
    display(widgets.VBox([widgets.HBox([back, forward, label]), out]))
    render()
    return None


# ---------------------------------------------------------------------------
# Ephemeris precision
# ---------------------------------------------------------------------------

def _ephemeris_precision(cycles, sigma_t_days):
    """(sigma_t0, sigma_P) of the straight-line fit t_N = t0 + N*P through
    transits at the given cycle numbers, each timed to sigma_t."""
    N = np.asarray(cycles, dtype=float)
    A = np.vstack([np.ones_like(N), N]).T          # the design matrix
    cov = sigma_t_days**2 * np.linalg.inv(A.T @ A)
    return np.sqrt(np.diag(cov))


def _forecast_cases(sigma_t_minutes, gap_years, period, sector_days):
    """The one-sector and two-sector transit sets and their precisions."""
    sigma_t = sigma_t_minutes / (24 * 60)
    one_sector = np.arange(int(sector_days / period) + 1)
    second = one_sector + int(round(gap_years * 365.25 / period))
    both = np.concatenate([one_sector, second])
    s_t0_1, s_P_1 = _ephemeris_precision(one_sector, sigma_t)
    s_t0_2, s_P_2 = _ephemeris_precision(both, sigma_t)
    return (one_sector, s_t0_1, s_P_1), (both, s_t0_2, s_P_2)


@_widgets.notebook_style(11)
def ephemeris_forecast_figure(sigma_t_minutes=20.0, gap_years=2.0, period=4.0,
                              sector_days=tess.SECTOR_DAYS, t14_hours=2.0, scale=1.0):
    """How uncertain the predicted time of a future transit becomes.

    A planet's transits are timed in one TESS sector; the uncertainty of the
    period then grows into the uncertainty of every later prediction. A second
    sector some years later pins the period down far better. Once the
    uncertainty passes half a transit duration (dashed line), you no longer
    know where the transit is.

    Parameters
    ----------
    sigma_t_minutes : float
        Timing precision of one transit, in minutes.
    gap_years : float
        Years between the two sectors.
    period : float
        Orbital period, in days.
    sector_days : float
        Length of a sector, in days.
    t14_hours : float
        Transit duration, in hours.
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    matplotlib.figure.Figure
    """
    P = period
    (one_sector, s_t0_1, s_P_1), (both, s_t0_2, s_P_2) = _forecast_cases(
        sigma_t_minutes, gap_years, period, sector_days)

    # Where the period precision really shows: predicting FUTURE transit times.
    years = np.linspace(0, 6, 400)
    fig, ax = plt.subplots(figsize=(13, 4))
    for label, s_t0, s_P, centre in [
            ("one sector", s_t0_1, s_P_1, one_sector.mean()),
            (f"two sectors, {gap_years:g} years apart", s_t0_2, s_P_2, both.mean())]:
        N = years * 365.25 / P - centre
        s_pred = np.sqrt(s_t0**2 + N**2 * s_P**2) * 24 * 60
        ax.plot(years, s_pred, label=label)
    ax.axhline(t14_hours * 60 / 2, color="0.5", ls="--", lw=1)
    ax.text(0.05, t14_hours * 60 / 2 * 1.1, "half a transit duration — "
            "beyond this you no longer know WHERE the transit is", color="0.4")
    ax.set_yscale("log")
    ax.set_xlabel("Years after the first sector")
    ax.set_ylabel("Uncertainty of the predicted\ntransit time (minutes)")
    ax.legend()
    plt.show()
    return fig
