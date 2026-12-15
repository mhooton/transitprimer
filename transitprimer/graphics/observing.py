"""How the light is measured.

:func:`angular_ladder_figure` sets a TESS pixel against the other angles that
matter when following up a TESS signal. :func:`duty_cycle_figure` shows how
much of an observing sequence a camera spends collecting light.
:func:`differential_photometry_figure` shows why dividing by a comparison star
recovers a transit that the atmosphere has buried.
"""

import numpy as np
import matplotlib.pyplot as plt

from .. import tess
from . import _widgets

__all__ = ["angular_ladder_figure", "duty_cycle_figure",
           "differential_photometry_figure"]


@_widgets.notebook_style(11)
def angular_ladder_figure(scale=1.0):
    """Angles from a ground-based camera pixel to a whole TESS camera, on one
    logarithmic scale: a factor of about two million, top to bottom.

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
    angles = {                              # name: angular size in arcsec
        'LCO pixel\n0.39″':        0.389,
        'good seeing\n~1.9″':      1.9,
        f'TESS pixel\n{tess.PIXEL_SCALE_ARCSEC:.0f}″':
            tess.PIXEL_SCALE_ARCSEC,
        'eye limit\n~1′':          60,
        f'NEB radius\n{tess.NEB_SEARCH_RADIUS_ARCMIN:g}′':
            tess.NEB_SEARCH_RADIUS_ARCMIN * 60,
        'full Moon\n0.5°':         1800,
        f'TESS camera\n{tess.CAMERA_FIELD_DEG:g}°':
            tess.CAMERA_FIELD_DEG * 3600,
    }

    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.set_xscale('log')
    ax.set_xlim(0.1, 3e5)
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color='gray', lw=1)
    for i, (name, arcsec) in enumerate(angles.items()):
        up = (i % 2 == 0)
        ax.plot(arcsec, 0.5, 'o', color='C0', ms=8)
        ax.annotate(name, (arcsec, 0.63 if up else 0.37), ha='center',
                    va='bottom' if up else 'top', fontsize=10)
    for x, lab in [(1, '1″'), (60, '1′'), (3600, '1°')]:
        ax.axvline(x, color='orange', ls=':', lw=1)
        ax.annotate(lab, (x, 0.03), ha='left', va='bottom',
                    color='orange', fontsize=10)
    ax.set_yticks([])
    ax.set_xlabel('angular size [arcseconds, log scale]')
    ax.set_title("the angular ladder — a factor of ~2 million, top to bottom")
    plt.tight_layout()
    plt.show()
    return fig


@_widgets.notebook_style(11)
def duty_cycle_figure(exposure=26.0, dead_time=25.6, scale=1.0):
    """How much of an observing sequence is spent collecting light.

    Each frame is followed by dead time (reading out the detector and other
    overheads), so short exposures waste a larger share of the night. The
    defaults are a sequence from a 1-m telescope of the Las Cumbres
    Observatory network: 26 s exposures, starting every 51.6 s.

    Parameters
    ----------
    exposure : float
        The exposure time to mark, in seconds.
    dead_time : float
        Dead time per frame, in seconds.
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    matplotlib.figure.Figure
    """
    exp, dead = exposure, dead_time
    duty = exp / (exp + dead)
    exposures = np.linspace(5, 300, 200)
    efficiency = exposures / (exposures + dead)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(exposures, 100 * efficiency)
    ax.axvline(exp, color='orange', ls='--',
               label=f'{exp:.0f} s exposures → {100*duty:.0f}%')
    ax.annotate('→ push further and bright stars saturate',
                xy=(0.97, 0.12), xycoords='axes fraction', ha='right',
                fontsize=10, color='crimson')
    ax.set_xlabel('exposure time [s]')
    ax.set_ylabel('observing efficiency [%]')
    ax.set_title(f'duty cycle with {dead:.0f} s of dead time per frame')
    ax.legend(loc='lower right')
    plt.show()
    return fig


def _differential_photometry_data():
    """A simulated 4-hour ground-based observation of a target with a 0.5%
    transit and a constant comparison star twice as bright, both dimmed by the
    same airmass trend and correlated systematics."""
    # Simulate a 4-hour observation with 2-minute cadence
    n_points = 120
    time_hours = np.linspace(0, 4, n_points)

    # ── Step 1: Generate intrinsic light curves ──────────────────────────────
    # Target: has a transit (0.5% depth, 1 hour duration, centred at 2 hours)
    target_flux_intrinsic = np.ones(n_points)
    transit_mask = np.abs(time_hours - 2.0) < 0.5  # 1-hour duration
    target_flux_intrinsic[transit_mask] = 0.995    # 0.5% transit depth

    # Comparison: constant, twice as bright as target
    comparison_flux_intrinsic = 2.0 * np.ones(n_points)

    # ── Step 2: Add photon noise ─────────────────────────────────────────────
    # Noise scales as 1/sqrt(flux), so the fainter target is noisier
    noise_rng = np.random.RandomState(45)
    target_noise_level = 0.001      # 0.1% relative noise for target
    comp_noise_level = 0.001 / np.sqrt(2)  # sqrt(2) better for 2× brighter comp

    target_flux_with_noise = target_flux_intrinsic * (1 + noise_rng.normal(0, target_noise_level, n_points))
    comp_flux_with_noise = comparison_flux_intrinsic * (1 + noise_rng.normal(0, comp_noise_level, n_points))

    # ── Step 3: Add atmospheric extinction (airmass) ─────────────────────────
    # Simulate star rising: altitude goes from 30° to 70° over 4 hours
    altitude_deg = 30 + 10 * time_hours  # degrees
    altitude_rad = np.deg2rad(altitude_deg)

    # Airmass = sec(zenith angle) ≈ 1/sin(altitude) for small zenith angles
    airmass = 1.0 / np.sin(altitude_rad)

    # Extinction: observed flux = intrinsic flux / airmass^k
    # Use k=0.15 (typical extinction coefficient in i-band)
    extinction_factor = airmass**0.15

    # ── Step 4: Add correlated systematics (tracking, seeing variations) ─────
    # Generate smooth random walk with correlation timescale ~ 30 minutes
    walk_rng = np.random.RandomState(46)
    systematic = np.zeros(n_points)
    systematic[0] = 1.0
    for i in range(1, n_points):
        # Random walk with damping towards 1.0
        systematic[i] = systematic[i-1] + 0.002 * walk_rng.randn() - 0.05 * (systematic[i-1] - 1.0)

    # Systematics have std ~ 1%
    systematic = 1.0 + 0.01 * (systematic - np.mean(systematic)) / np.std(systematic)

    # ── Step 5: Combine all effects ──────────────────────────────────────────
    target_observed = target_flux_with_noise / extinction_factor * systematic
    comp_observed = comp_flux_with_noise / extinction_factor * systematic

    # ── Step 6: Perform differential photometry ──────────────────────────────
    diff_flux = target_observed / comp_observed

    # The comparison is 2× brighter, so normalize to comparison's median (excluding transit)
    diff_flux_norm = diff_flux / np.median(diff_flux[~transit_mask])

    return dict(time_hours=time_hours, target_flux_intrinsic=target_flux_intrinsic,
                comparison_flux_intrinsic=comparison_flux_intrinsic,
                target_observed=target_observed, comp_observed=comp_observed,
                airmass=airmass, systematic=systematic,
                diff_flux_norm=diff_flux_norm)


@_widgets.notebook_style(12)
def differential_photometry_figure(scale=1.0):
    """Why we divide by a comparison star.

    A simulated 4-hour observation: a target star with a 0.5% transit and a
    constant comparison star, both dimmed by the same rising-star airmass
    trend and correlated systematics. The first figure shows each star's raw
    light curve, buried under those effects; the second divides target by
    comparison, which cancels them and leaves the transit.

    Parameters
    ----------
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    fig_raw, fig_differential : matplotlib.figure.Figure
        Each star's light curve as measured, and the one divided by the
        other.
    """
    d = _differential_photometry_data()
    time_hours = d['time_hours']
    target_flux_intrinsic = d['target_flux_intrinsic']
    comparison_flux_intrinsic = d['comparison_flux_intrinsic']
    diff_flux_norm = d['diff_flux_norm']

    # ── Absolute (raw) photometry, before differential correction ────────────
    fig_raw, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Panel 1: Target
    axes[0].plot(time_hours, d['target_observed'], 'b.', markersize=4, alpha=0.6, label='Target (observed)')
    axes[0].plot(time_hours, target_flux_intrinsic, 'k--', linewidth=2, alpha=0.7, label='Target (intrinsic)')
    axes[0].set_ylabel('Flux (arbitrary units)', fontsize=11)
    axes[0].set_title('Absolute Photometry: Target Star', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Panel 2: Comparison
    axes[1].plot(time_hours, d['comp_observed'], 'r.', markersize=4, alpha=0.6, label='Comparison (observed)')
    axes[1].plot(time_hours, comparison_flux_intrinsic, 'k--', linewidth=2, alpha=0.7, label='Comparison (intrinsic)')
    axes[1].set_ylabel('Flux (arbitrary units)', fontsize=11)
    axes[1].set_title('Absolute Photometry: Comparison Star', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Panel 3: Airmass and systematics (for reference)
    ax3a = axes[2]
    ax3a.plot(time_hours, d['airmass'], 'g-', linewidth=2, label='Airmass')
    ax3a.set_ylabel('Airmass', fontsize=11, color='g')
    ax3a.tick_params(axis='y', labelcolor='g')
    ax3a.set_xlabel('Time (hours)', fontsize=11)
    ax3a.grid(alpha=0.3)

    ax3b = ax3a.twinx()
    ax3b.plot(time_hours, d['systematic'], 'orange', linewidth=2, label='Correlated systematics')
    ax3b.set_ylabel('Systematic factor', fontsize=11, color='orange')
    ax3b.tick_params(axis='y', labelcolor='orange')

    axes[2].set_title('Atmospheric and Instrumental Effects', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.show()

    # ── Differential photometry (target / comparison) ────────────────────────
    fig_diff, ax = plt.subplots(figsize=(14, 6))

    ax.plot(time_hours, diff_flux_norm, 'k.', markersize=5, alpha=0.7, label='Differential flux')

    # Overlay the true transit shape for comparison
    true_transit = target_flux_intrinsic / np.median(comparison_flux_intrinsic)
    true_transit_norm = true_transit / np.median(true_transit)
    ax.plot(time_hours, true_transit_norm, 'r-', linewidth=3, alpha=0.7, label='True transit signal')

    ax.axhline(1.0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Time (hours)', fontsize=13)
    ax.set_ylabel('Normalized differential flux', fontsize=13)
    ax.set_title('Differential Photometry: Target / Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
    return fig_raw, fig_diff
