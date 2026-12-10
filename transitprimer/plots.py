"""Plots for TransitFit. matplotlib only; `corner` is needed for plot_corner."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import (ScalarFormatter, MaxNLocator,
                               AutoMinorLocator)

from .fit import NAMES, LABELS, UNITS, _rounded

_HOURS = 24.0
_PPM = 1e6
DATA, BINNED, MODEL = "0.72", "k", "C3"


def _valid(fit, theta):
    """True if the parameter vector describes a real transit."""
    return fit._physical(np.asarray(theta, dtype=float)) is not None


def _cannot_draw(ax, fit, theta):
    """Explain, on the axes, why there is no model to draw."""
    ax.text(0.5, 0.06,
            "No model drawn: these values do not describe a real transit.\n"
            "Run fit.check() to see which one to change.",
            transform=ax.transAxes, ha="center", va="bottom", color=MODEL,
            fontsize=11, bbox=dict(fc="white", ec=MODEL, boxstyle="round"))


def _draws(fit, n):
    """n parameter vectors picked at random from the kept samples."""
    if not n or fit.chain is None:
        return []
    flat = fit.flat_chain
    rng = np.random.default_rng(0)
    return flat[rng.integers(0, flat.shape[0], n)]


def _binned(x, y, edges):
    """Mean and standard error of y in bins of x."""
    index = np.digitize(x, edges) - 1
    centres, means, errors = [], [], []
    for i in range(edges.size - 1):
        inside = y[index == i]
        if inside.size >= 3:
            centres.append(0.5 * (edges[i] + edges[i + 1]))
            means.append(inside.mean())
            errors.append(inside.std(ddof=1) / np.sqrt(inside.size))
    return np.array(centres), np.array(means), np.array(errors)


def _display(fit):
    """Chain values, labels and a t0 reference in units that read well on an
    axis: t0 as BJD minus a whole number, the offset in parts per million."""
    chain = fit.chain.copy()
    reference = int(np.floor(np.median(chain[:, :, 0])))
    chain[:, :, 0] -= reference
    chain[:, :, NAMES.index("offset")] *= _PPM
    labels = []
    for name in NAMES:
        unit = UNITS[name].to_string()
        if name == "t0":
            labels.append(rf"$t_0$ [BJD $-$ {reference}]")
        elif name == "offset":
            labels.append("offset [ppm]")
        elif unit:
            labels.append(f"{LABELS[name]} [{unit}]")
        else:
            labels.append(LABELS[name])
    return chain, labels


# ── the data on their own ────────────────────────────────────────────────
def plot_data(fit, start=None, end=None, title=None):
    """Your light curve as it was observed, with no model.

    ``start`` and ``end`` zoom in on part of it. Give them as the numbers on
    the time axis (full BJD works too). The grid is there so you can read
    times and flux levels straight off the plot.
    """
    reference = int(np.floor(fit.time[0]))

    def on_axis(x):
        x = float(getattr(x, "jd", getattr(x, "value", x)))
        return x - reference if x >= reference else x

    shown = fit.time - reference
    lo_t = shown[0] if start is None else on_axis(start)
    hi_t = shown[-1] if end is None else on_axis(end)
    if not lo_t < hi_t:
        raise ValueError(f"start ({lo_t:g}) must be before end ({hi_t:g}).")
    inside = (shown >= lo_t) & (shown <= hi_t)
    if inside.sum() < 2:
        raise ValueError(
            f"There are no data between {lo_t:g} and {hi_t:g} on the time "
            f"axis. Your light curve runs from {shown[0]:.2f} to "
            f"{shown[-1]:.2f}.")
    zoomed = start is not None or end is not None
    fig, ax = plt.subplots(figsize=(13, 4.6 if zoomed else 4.2),
                           constrained_layout=True)
    ax.plot(shown[inside], fit.flux[inside], ".", color="0.35" if zoomed
            else DATA, ms=4 if inside.sum() < 4000 else 2, rasterized=True)
    lo, hi = np.percentile(fit.flux[inside], [0.2, 99.8])
    pad = 0.15 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(lo_t, hi_t)
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)
    # round-number ticks, five small divisions to each, so values read easily
    ax.xaxis.set_major_locator(MaxNLocator(nbins=14, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.grid(which="major", color="0.6", lw=0.6, alpha=0.6)
    ax.grid(which="minor", color="0.6", lw=0.4, alpha=0.25)
    ax.set_xlabel(f"Time [BJD $-$ {reference}]")
    ax.set_ylabel("Normalised flux")
    ax.set_title((title + "\n" if title else "")
                 + ("a closer look at your data" if zoomed
                    else "your data as observed, with no model")
                 + f"   (BJD = {reference} + the number on the time axis)",
                 fontsize=10)
    plt.show()
    return fig


# ── the whole light curve ────────────────────────────────────────────────
def plot_lightcurve(fit, theta, draws=0, title=None):
    """The whole light curve in time order, with the model over it.

    Nothing is folded here: this is your data as it was observed. Each
    predicted transit is marked with a small tick above it and numbered
    (transit 0 is the one at t0), so you can see at a glance whether the model
    dips where the data dip, all the way along.
    """
    theta = np.asarray(theta, dtype=float)
    t0, period = theta[0], theta[1]
    reference = int(np.floor(fit.time[0]))
    fig, ax = plt.subplots(figsize=(13, 4.2), constrained_layout=True)
    ax.plot(fit.time - reference, fit.flux, ".", color=DATA, ms=2,
            rasterized=True, label="data")
    grid = np.linspace(fit.time[0], fit.time[-1],
                       max(4000, int((fit.time[-1] - fit.time[0]) * 720)))
    if _valid(fit, theta):
        for row in _draws(fit, draws):
            ax.plot(grid - reference, fit.model_flux(row, grid), color=MODEL,
                    alpha=0.12, lw=1)
        ax.plot(grid - reference, fit.model_flux(theta, grid), color=MODEL,
                lw=1.5, label="model")
    else:
        _cannot_draw(ax, fit, theta)
    lo, hi = np.percentile(fit.flux, [0.2, 99.8])
    pad = 0.25 * (hi - lo)
    top = hi + pad
    first = int(np.ceil((fit.time[0] - t0) / period))
    last = int(np.floor((fit.time[-1] - t0) / period))
    if 0 <= last - first < 60:
        for n in range(first, last + 1):
            when = t0 + n * period - reference
            ax.plot([when], [top], marker="v", color=MODEL, ms=6, clip_on=False)
            ax.annotate(f"{n:+d}" if n else "0", (when, top), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=MODEL, annotation_clip=False)
    ax.set_ylim(lo - pad, top)
    ax.set_xlim(fit.time[0] - reference, fit.time[-1] - reference)
    ax.set_xlabel(f"Time [BJD $-$ {reference}]")
    ax.set_ylabel("Normalised flux")
    ax.legend(loc="lower right", frameon=False, ncols=2)
    ax.set_title((title + "\n" if title else "")
                 + "red ticks: where the model predicts each transit",
                 fontsize=10, pad=16)
    plt.show()
    return fig


# ── every transit folded together ────────────────────────────────────────
def plot_folded(fit, theta, draws=0, title=None, window=None, n_bins=40):
    """Light curve folded on the period, with the model and the residuals.

    ``theta`` is the parameter vector to draw. With ``draws`` > 0, that many
    models picked at random from the kept samples are drawn faintly as well.
    """
    theta = np.asarray(theta, dtype=float)
    t0, period, t14 = theta[0], theta[1], theta[3]
    half = 1.5 * t14 if window is None else float(window)        # hours
    phase = (((fit.time - t0 + 0.5 * period) % period) - 0.5 * period) * _HOURS
    near = np.abs(phase) < half
    valid = _valid(fit, theta)

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(9, 6.5), sharex=True, constrained_layout=True,
        gridspec_kw={"height_ratios": [3, 1]})
    top.plot(phase[near], fit.flux[near], ".", color=DATA, ms=2,
             label="data", rasterized=True)
    edges = np.linspace(-half, half, n_bins + 1)
    bx, by, be = _binned(phase[near], fit.flux[near], edges)
    top.errorbar(bx, by, be, fmt="o", color=BINNED, ms=4, label="binned data")
    grid = np.linspace(-half, half, 600)
    if valid:
        for row in _draws(fit, draws):
            top.plot(grid, fit.model_flux(row, row[0] + grid / _HOURS),
                     color=MODEL, alpha=0.12, lw=1)
        top.plot(grid, fit.model_flux(theta, t0 + grid / _HOURS), color=MODEL,
                 lw=2, label="model")
        resid = fit.flux - fit.model_flux(theta)
    else:
        _cannot_draw(top, fit, theta)
        resid = fit.flux - np.median(fit.flux)
    top.set_ylabel("Normalised flux")
    top.legend(loc="lower right", frameon=False)
    top.set_title((title + ": " if title else "")
                  + "every transit folded on top of the others")

    bottom.plot(phase[near], resid[near], ".", color=DATA, ms=2, rasterized=True)
    rx, ry, re = _binned(phase[near], resid[near], edges)
    bottom.errorbar(rx, ry, re, fmt="o", color=BINNED, ms=4)
    bottom.axhline(0.0, color=MODEL, lw=1)
    bottom.set_xlabel("Time from mid-transit [hours]")
    bottom.set_ylabel("Data $-$ model")
    scatter = np.std(resid[near]) if near.any() else 1e-3
    bottom.set_ylim(-4 * scatter, 4 * scatter)
    fig.align_ylabels([top, bottom])
    plt.show()
    return fig


# ── transit by transit ───────────────────────────────────────────────────
def plot_per_transit(fit, theta, draws=0, title=None, window=None,
                     max_transits=12):
    """Each transit in the light curve in its own panel, with the model.

    This is the plot that catches a wrong period: folded together, a model
    that drifts slowly out of step can still look passable; laid out transit
    by transit, the drift is obvious. The dotted line in each panel is where
    the model puts mid-transit.
    """
    theta = np.asarray(theta, dtype=float)
    t0, period, t14 = theta[0], theta[1], theta[3]
    half = (2.0 * t14 if window is None else float(window)) / _HOURS   # days
    orbits = np.round((fit.time - t0) / period).astype(int)
    numbers = [n for n in np.unique(orbits)
               if np.sum((orbits == n)
                         & (np.abs(fit.time - t0 - n * period) < half)) >= 10]
    numbers = numbers[:max_transits]
    if not numbers:
        print("No data found near any transit these values predict.")
        return None
    valid = _valid(fit, theta)
    columns = min(4, len(numbers))
    rows = int(np.ceil(len(numbers) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 2.7 * rows),
                             sharey=True, sharex=True, squeeze=False,
                             constrained_layout=True)
    for ax in axes.flat[len(numbers):]:
        ax.set_visible(False)
    grid = np.linspace(-half, half, 300)
    for ax, n in zip(axes.flat, numbers):
        centre = t0 + n * period
        near = np.abs(fit.time - centre) < half
        ax.plot((fit.time[near] - centre) * _HOURS, fit.flux[near], ".",
                color=DATA, ms=3, rasterized=True)
        if valid:
            for row in _draws(fit, draws):
                ax.plot(grid * _HOURS, fit.model_flux(row, centre + grid),
                        color=MODEL, alpha=0.12, lw=1)
            ax.plot(grid * _HOURS, fit.model_flux(theta, centre + grid),
                    color=MODEL, lw=1.5)
        ax.axvline(0.0, color=MODEL, lw=0.8, ls=":")
        ax.set_title(f"transit {n:+d}" if n else "transit 0", fontsize=9)
        ax.label_outer()
    # a panel with nothing drawn beneath it needs its own time axis labels
    for j in range(len(numbers)):
        if j + columns >= len(numbers):
            axes.flat[j].tick_params(labelbottom=True)
    if not valid:
        _cannot_draw(axes.flat[0], fit, theta)
    fig.supxlabel("Hours from where the model puts mid-transit", fontsize=10)
    fig.supylabel("Normalised flux", fontsize=10)
    if title:
        fig.suptitle(title)
    plt.show()
    return fig


# ── chains and corner ────────────────────────────────────────────────────
def plot_chains(fit):
    """Every walker's path through each parameter. The shaded steps are the
    burn-in, which is left out of the results."""
    chain, labels = _display(fit)
    steps, _, ndim = chain.shape
    fig, axes = plt.subplots(ndim, 1, figsize=(10, 1.45 * ndim), sharex=True,
                             constrained_layout=True)
    for i, ax in enumerate(axes):
        ax.plot(chain[:, :, i], color="k", alpha=0.25, lw=0.5)
        ax.axvspan(0, fit.burn, color="C1", alpha=0.2, lw=0)
        ax.set_ylabel(labels[i], fontsize=9)
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        ax.yaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(labelsize=8)
    axes[0].set_title("Chains (shaded: burn-in, not kept)")
    axes[-1].set_xlabel("Step")
    axes[-1].set_xlim(0, steps)
    fig.align_ylabels(axes)
    plt.show()
    return fig


def plot_corner(fit, parameters=None):
    """Every pair of parameters plotted against each other, from the kept
    samples. ``parameters`` picks a subset by name."""
    try:
        import corner
    except ImportError:
        raise ImportError("plot_corner needs the 'corner' package: "
                          "run  !pip install corner") from None
    chain, labels = _display(fit)
    flat = chain[fit.burn:].reshape(-1, chain.shape[-1])
    keep = list(range(len(NAMES))) if parameters is None else \
        [NAMES.index(name) for name in parameters]
    flat = flat[:, keep]
    labels = [labels[i] for i in keep]
    n = len(keep)
    fig = corner.corner(flat, labels=labels, show_titles=False, max_n_ticks=3,
                        labelpad=0.14, label_kwargs={"fontsize": 9},
                        quantiles=[0.1587, 0.5, 0.8413])
    axes = np.array(fig.axes).reshape(n, n)
    for i in range(n):
        lo, med, hi = np.percentile(flat[:, i], [15.87, 50.0, 84.13])
        m, minus, plus = _rounded(med, med - lo, hi - med)
        axes[i, i].set_title(f"{m}\n$-${minus} / $+${plus}", fontsize=7.5)

    def plain(axis):
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_scientific(False)
        axis.set_major_formatter(formatter)

    # Only the outer panels carry tick labels: the bottom row and left column.
    for j in range(n):
        plain(axes[n - 1, j].xaxis)
        axes[n - 1, j].tick_params(axis="x", labelsize=7, labelrotation=45)
    for i in range(1, n):
        plain(axes[i, 0].yaxis)
        axes[i, 0].tick_params(axis="y", labelsize=7, labelrotation=45)
    # room for the axis titles, which corner otherwise pushes off the page
    margin = 0.55 / fig.get_size_inches()[0] + 0.035
    fig.subplots_adjust(left=margin, bottom=margin)
    plt.show()
    return fig
