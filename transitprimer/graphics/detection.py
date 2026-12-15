"""How a transit is found in TESS data.

:func:`interactive_injection` asks whether TESS could see a given planet
around a given star. :func:`fold_figure` and :func:`wrong_period_figure` show
what phase-folding does, and :func:`bls_animation` shows a box-least-squares
search trying one period after another.
"""

import numpy as np
import matplotlib.pyplot as plt
import astropy.units as u

from .. import tess
from . import _widgets

__all__ = ["interactive_injection", "fold_figure", "wrong_period_figure",
           "bls_animation"]


# ---------------------------------------------------------------------------
# The injection widget: two stars, a ladder of planets, one or two sectors
# ---------------------------------------------------------------------------

#: TESS magnitudes of the two stars the widget compares.
STARS_TMAG = {"HD 209458": tess.REFERENCE_TMAG, "OGLE-TR-56": 15.40}

# HD 209458 b ephemeris and transit shape (Charbonneau et al. 2000)
_P_B, _T14_H = 3.5250, 3.01             # orbital period (days), total duration (hours)
_T0_B = 1.76                         # first transit centre (days into the sector)


def _star_noise():
    """Fractional noise per cadence for each star: the measured reference
    level, scaled by photon noise to each star's TESS magnitude."""
    sigma_ref = tess.REFERENCE_NOISE_PPM * 1e-6
    return {star: sigma_ref / np.sqrt(10**(-0.4 * (tmag - tess.REFERENCE_TMAG)))
            for star, tmag in STARS_TMAG.items()}


def _planet_depths():
    # The planet ladder: HD 209458 b's measured depth, then smaller planets
    R_star = 1.155 * u.R_sun            # both stars treated as identical

    def depth_of(Rp):
        return float(((Rp / R_star).decompose())**2)   # (Rp/R*)^2

    return {
        'HD 209458 b':           0.0141,                    # measured depth
        'Neptune':               depth_of(3.88 * u.R_earth),
        'Mini-Neptune (2.5 R⊕)': depth_of(2.50 * u.R_earth),
        'Super-Earth (1.5 R⊕)':  depth_of(1.50 * u.R_earth),
        'Earth':                 depth_of(1.00 * u.R_earth),
    }


def _injected_transits(t, depth):
    """Box-shaped transits on the HD 209458 b ephemeris, with the given depth."""
    phase = (t - _T0_B + 0.5*_P_B) % _P_B - 0.5*_P_B
    return 1.0 - depth * (np.abs(phase) < 0.5 * _T14_H/24)


def _simulated_sectors():
    """Two sectors of 2-minute cadence with each star's noise and no gaps."""
    sigmas = _star_noise()
    cadence_d = tess.CADENCE_S / 86400
    sector_d = tess.SECTOR_DAYS
    t_sim_2x = np.arange(0, 2 * sector_d, cadence_d)
    n_one = int(np.searchsorted(t_sim_2x, sector_d))   # cadences in one sector
    rng = np.random.default_rng(56)     # fixed seed: the same noise every run
    noise_sim_2x = {star: rng.normal(0, s, t_sim_2x.size)
                    for star, s in sigmas.items()}
    return sigmas, t_sim_2x, n_one, noise_sim_2x


def _transit_snr(star, planet, double=False):
    """(single-transit SNR, SNR of all transits stacked) for a planet around
    a star, over one sector or, with ``double``, two."""
    sigmas, depths = _star_noise(), _planet_depths()
    end = 2 * tess.SECTOR_DAYS if double else tess.SECTOR_DAYS
    centres = np.arange(_T0_B, end, _P_B)
    N_in = int(_T14_H * 3600 / tess.CADENCE_S)          # cadences per transit
    sigma_transit = sigmas[star] / np.sqrt(N_in)
    snr1 = depths[planet] / sigma_transit
    return snr1, snr1 * np.sqrt(len(centres))


@_widgets.notebook_style(11)
def interactive_injection(star="HD 209458", planet="HD 209458 b", double=False,
                          yscale="Comparison (fixed)", xscale="Full series",
                          interactive=None, scale=1.0):
    """Could TESS see this planet around this star?

    A sector of simulated TESS photometry for a bright star (HD 209458,
    T = 7.13) or a faint one (OGLE-TR-56, T = 15.40), with box-shaped transits
    on HD 209458 b's orbit, for planets from HD 209458 b down to Earth. The
    noise is the level measured for HD 209458, scaled by photon noise to each
    star's brightness. The box reports the signal-to-noise ratio of one
    transit and of all of them stacked.

    Parameters
    ----------
    star : {"HD 209458", "OGLE-TR-56"}
    planet : {"HD 209458 b", "Neptune", "Mini-Neptune (2.5 R⊕)",
              "Super-Earth (1.5 R⊕)", "Earth"}
    double : bool
        Observe for two sectors instead of one.
    yscale : {"Comparison (fixed)", "Zoom to fit"}
        A fixed scale shared by every view, or one fitted to this view.
    xscale : {"Full series", "One transit (6 h)"}
    interactive : bool or None
        ``None`` shows buttons in a notebook and draws a still anywhere else;
        ``False`` always draws the still.
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    widget or matplotlib.figure.Figure
        The widget when live, otherwise the still.
    """
    sigmas, t_sim_2x, n_one, noise_sim_2x = _simulated_sectors()
    depths = _planet_depths()
    transit_centres_2x = np.arange(_T0_B, t_sim_2x[-1], _P_B)

    # Fixed comparison scale, set by OGLE-TR-56's noise: identical for every
    # view, so switching star or planet never rescales the picture under you
    y_fixed = 5.5 * sigmas['OGLE-TR-56']
    tc_zoom = transit_centres_2x[3]     # the transit shown by the 6-hour zoom

    def show_injection(star, planet, double, yscale, xscale):
        n_pts  = t_sim_2x.size if double else n_one
        t_plot = t_sim_2x[:n_pts]
        depth  = depths[planet]
        model  = _injected_transits(t_plot, depth)
        fluxes = model + noise_sim_2x[star][:n_pts]
        n_tr   = int((transit_centres_2x < t_plot[-1]).sum())
        snr1, snr_all = _transit_snr(star, planet, double)
        verdict = ('detectable (>5σ)' if snr1 >= 5 else
                   'marginal (3–5σ)'  if snr1 >= 3 else 'below the noise (<3σ)')

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.scatter(t_plot, fluxes, c='black', s=2, alpha=0.4)
        ax.plot(t_plot, model, 'r-', lw=1.5, alpha=0.8, label='injected transit model')

        if yscale == 'Comparison (fixed)':
            ax.set_ylim(1 - y_fixed, 1 + y_fixed)
        else:   # zoom to this star's noise band and this planet's transit depth
            y_lo = max(4.5 * sigmas[star], 1.3 * depth)
            ax.set_ylim(1 - y_lo, 1 + 4.5 * sigmas[star])
        if xscale == 'Full series':
            ax.set_xlim(t_plot[0], t_plot[-1])
        else:   # 6 hours centred on one transit
            ax.set_xlim(tc_zoom - 3/24, tc_zoom + 3/24)

        ax.set_xlabel('Time (days)'); ax.set_ylabel('Normalised flux')
        ax.set_title(f'{planet} around {star}', fontweight='bold')
        ax.text(0.02, 0.04,
                f'depth = {depth*1e6:,.0f} ppm\n'
                f'single-transit SNR = {snr1:.1f}  →  {verdict}\n'
                f'all {n_tr} transits stacked: SNR = {snr_all:.0f}',
                transform=ax.transAxes, va='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85))
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout(); plt.show()
        return fig

    if not _widgets.use_widgets(interactive):
        return show_injection(star, planet, double, yscale, xscale)

    from ipywidgets import interactive as _interactive, ToggleButtons, Checkbox
    return _interactive(
        _widgets.restyled(show_injection),
        star   = ToggleButtons(options=list(STARS_TMAG), value=star,
                               description='Star:'),
        planet = ToggleButtons(options=list(depths), value=planet,
                               description='Planet:'),
        double = Checkbox(value=double, description='Double the observing time'),
        yscale = ToggleButtons(options=['Comparison (fixed)', 'Zoom to fit'],
                               value=yscale, description='y-scale:'),
        xscale = ToggleButtons(options=['Full series', 'One transit (6 h)'],
                               value=xscale, description='x-scale:'))


# ---------------------------------------------------------------------------
# Folding and the BLS search, on one simulated light curve
# ---------------------------------------------------------------------------

def _simulated_lightcurve():
    """27 days of box transits on an HD 209458 b-like orbit, with white
    noise. Returns (time, flux, true period, first transit time)."""
    rng = np.random.RandomState(42)
    time_hd = np.linspace(0, 27, 2000)  # 27 days of observations
    P_true = 3.52474859  # True period
    t0_true = 2.0  # First transit at day 2

    # Generate synthetic transits
    flux_hd = np.ones_like(time_hd)
    transit_depth = 0.015
    transit_duration = 0.13  # ~3 hours

    # Add transits at each period
    n_transits = int((time_hd[-1] - t0_true) / P_true) + 1
    for i in range(n_transits):
        t_transit = t0_true + i * P_true
        in_transit = np.abs(time_hd - t_transit) < transit_duration/2
        flux_hd[in_transit] = 1.0 - transit_depth

    # Add noise
    noise = rng.normal(0, 0.0005, len(time_hd))
    flux_hd += noise
    return time_hd, flux_hd, P_true, t0_true


def _fold(time, t0, period):
    phase = ((time - t0) / period) % 1.0
    # Shift to the -0.25 to 0.75 plotting convention
    phase[phase > 0.75] -= 1.0
    return phase


@_widgets.notebook_style(11)
def fold_figure(scale=1.0):
    """A simulated light curve in time, then folded on its true period.

    Top: 27 days with transits every 3.5 days. Bottom: the same data folded
    on the period, so every transit lands at phase 0.

    Parameters
    ----------
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    matplotlib.figure.Figure
    """
    time_hd, flux_hd, P_true, t0_true = _simulated_lightcurve()

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Top: Full time series
    axes[0].plot(time_hd, flux_hd, 'k.', markersize=2, alpha=0.5)
    axes[0].set_xlabel('Time (days)', fontsize=12)
    axes[0].set_ylabel('Normalized Flux', fontsize=12)
    axes[0].set_title('Simulated HD 209458-like Light Curve - Linear Time',
                      fontsize=13, fontweight='bold')
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim(0, 27)

    # Annotate a few transits
    for i in range(3):
        t_transit = t0_true + i * P_true
        axes[0].axvline(t_transit, color='red', linestyle='--', alpha=0.3, linewidth=1)
        axes[0].text(t_transit, 1.002, f'Transit {i+1}', ha='center', fontsize=8)

    # Bottom: Phase-folded at correct period
    phase_hd = _fold(time_hd, t0_true, P_true)

    # Sort by phase for cleaner plotting
    sort_idx = np.argsort(phase_hd)
    phase_sorted = phase_hd[sort_idx]
    flux_sorted = flux_hd[sort_idx]

    axes[1].plot(phase_sorted, flux_sorted, 'k.', markersize=3, alpha=0.5)
    axes[1].axvline(0, color='red', linestyle='--', alpha=0.5, linewidth=2, label='Phase 0 (mid-transit)')
    axes[1].axvline(0.5, color='green', linestyle='--', alpha=0.5, linewidth=2, label='Phase 0.5 (secondary)')
    axes[1].set_xlabel('Orbital Phase', fontsize=12)
    axes[1].set_ylabel('Normalized Flux', fontsize=12)
    axes[1].set_title(f'Simulated HD 209458-like Light Curve, Phase-Folded at P = {P_true:.5f} days',
                      fontsize=13, fontweight='bold')
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=10)
    axes[1].set_xlim(-0.25, 0.75)

    plt.tight_layout()
    plt.show()
    return fig


@_widgets.notebook_style(11)
def wrong_period_figure(wrong_period=3.0, scale=1.0):
    """The same simulated light curve folded on the true period and on a
    wrong one: only the true period stacks the transits together.

    Parameters
    ----------
    wrong_period : float
        The wrong period to fold on, in days (the true one is 3.525 days).
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    matplotlib.figure.Figure
    """
    time_hd, flux_hd, P_true, t0_true = _simulated_lightcurve()
    P_wrong = wrong_period

    phase_hd = _fold(time_hd, t0_true, P_true)
    sort_idx = np.argsort(phase_hd)
    phase_sorted = phase_hd[sort_idx]
    flux_sorted = flux_hd[sort_idx]

    # Phase fold at wrong period
    phase_wrong = _fold(time_hd, t0_true, P_wrong)

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Correct period
    axes[0].plot(phase_sorted, flux_sorted, 'k.', markersize=3, alpha=0.5)
    axes[0].axvline(0, color='red', linestyle='--', alpha=0.5, linewidth=2)
    axes[0].set_xlabel('Orbital Phase', fontsize=12)
    axes[0].set_ylabel('Normalized Flux', fontsize=12)
    axes[0].set_title(f'CORRECT Period: P = {P_true:.5f} days\n✓ Transits align at phase 0',
                      fontsize=12, fontweight='bold', color='green')
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim(-0.25, 0.75)
    axes[0].set_ylim(0.983, 1.003)

    # Right: Wrong period
    sort_idx_wrong = np.argsort(phase_wrong)
    axes[1].plot(phase_wrong[sort_idx_wrong], flux_hd[sort_idx_wrong], 'k.', markersize=3, alpha=0.5)
    axes[1].axvline(0, color='red', linestyle='--', alpha=0.5, linewidth=2)
    axes[1].set_xlabel('Orbital Phase', fontsize=12)
    axes[1].set_ylabel('Normalized Flux', fontsize=12)
    axes[1].set_title(f'WRONG Period: P = {P_wrong:.5f} days\n✗ Transits scattered randomly',
                      fontsize=12, fontweight='bold', color='red')
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim(-0.25, 0.75)
    axes[1].set_ylim(0.983, 1.003)

    plt.tight_layout()
    plt.show()
    return fig


@_widgets.notebook_style(11)
def bls_animation(frame=None, scale=1.0):
    """A box-least-squares search, one trial period at a time.

    Top: the simulated light curve with the best box model for the trial
    period. Bottom: the periodogram building up as the search sweeps through
    period, against a detection threshold of SDE = 7.

    Parameters
    ----------
    frame : int, optional
        Draw just this frame (counting from 0) as a still figure.
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    matplotlib.figure.Figure or IPython.display.HTML or str
        The figure if you gave ``frame``. Otherwise the animation, as an
        object a notebook displays, or as HTML text where IPython is not
        installed.
    """
    from astropy.timeseries import BoxLeastSquares

    time_anim, flux_anim, P_true, _ = _simulated_lightcurve()

    # Coarse period grid for the frame-by-frame box models in the top panel
    periods_test = np.linspace(2.0, 5.0, 15)
    durations_test = np.linspace(0.05, 0.2, 8)

    # Run BLS
    bls = BoxLeastSquares(time_anim, flux_anim)
    results_anim = bls.power(periods_test, durations_test)

    # Finer period grid for the bottom-panel periodogram itself
    periods_fine = np.linspace(2.0, 5.0, 300)
    results_fine = bls.power(periods_fine, durations_test)

    # Standardise the raw BLS power into the standard periodogram SDE (signal
    # detection efficiency: how many scatter-σ the peak stands above the
    # periodogram's own mean)
    sde_fine = (results_fine.power - results_fine.power.mean()) / results_fine.power.std()

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    def animate(frame):
        axes[0].clear()
        axes[1].clear()

        P_test = periods_test[frame]

        # Top: Light curve with box model overlay
        axes[0].plot(time_anim, flux_anim, 'k.', markersize=2, alpha=0.3)

        model = bls.model(time_anim, periods_test[frame], durations_test[0],
                          results_anim.transit_time[frame])
        axes[0].plot(time_anim, model, 'r-', linewidth=2, alpha=0.7,
                     label=f'Testing P = {P_test:.3f} d')

        axes[0].set_xlabel('Time (days)', fontsize=11)
        axes[0].set_ylabel('Flux', fontsize=11)
        axes[0].set_title(f'BLS Search: Testing Period {frame+1}/{len(periods_test)}',
                          fontsize=12, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].set_ylim(0.982, 1.003)

        # Bottom: Periodogram (building up as the search sweeps through period)
        searched = periods_fine <= P_test
        axes[1].plot(periods_fine[searched], sde_fine[searched],
                     'k-', linewidth=1.5)
        axes[1].plot(periods_fine[searched][-1:], sde_fine[searched][-1:],
                     'ko', markersize=5)
        axes[1].axvline(P_true, color='green', linestyle='--', linewidth=2,
                        alpha=0.5, label=f'True period = {P_true:.3f} d')
        axes[1].axhline(7, color='orange', linestyle=':', linewidth=1.5,
                        alpha=0.5, label='Detection threshold (SDE=7)')
        axes[1].set_xlabel('Period (days)', fontsize=11)
        axes[1].set_ylabel('SDE', fontsize=11)
        axes[1].set_title('BLS Periodogram (Building)', fontsize=12, fontweight='bold')
        axes[1].set_xlim(1.8, 5.2)
        axes[1].set_ylim(sde_fine.min() - 1, sde_fine.max() * 1.15)
        axes[1].legend(fontsize=10)
        axes[1].grid(alpha=0.3)

        plt.tight_layout()

    if frame is not None:
        animate(int(frame))
        plt.show()
        return fig

    import matplotlib.animation as animation
    print("Drawing the animation; this can take several seconds...")
    anim = animation.FuncAnimation(fig, animate, frames=len(periods_test),
                                   interval=250, repeat=True)
    html = anim.to_jshtml()
    plt.close(fig)
    try:
        from IPython.display import HTML
    except ImportError:
        return html
    return HTML(html)
