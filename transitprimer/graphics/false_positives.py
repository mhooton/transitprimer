"""Is it really a planet, and on that star?

A blended eclipsing binary (BEB) is a pair of stars that eclipse each other,
whose light is mixed with a brighter star's in the same pixel. Its diluted
eclipse can look like a planet's transit. Unlike a planet, its depth changes
with wavelength, because the stars involved have different temperatures.
:func:`planck_figure` shows where stars of each type give out their light,
:func:`depth_vs_wavelength_figure` shows the depth of one blend against
wavelength, and :func:`beb_explorer` lets you change the stars.
"""

import numpy as np
import matplotlib.pyplot as plt
from astropy import units as u
from astropy import constants as const

from .. import tess
from . import _widgets

__all__ = ["planck_function", "planck_figure", "depth_vs_wavelength_figure",
           "beb_explorer"]

_LAMBDA_G = 477.0                 # g' band centre (nm)
_LAMBDA_TESS = tess.BAND_CENTRE_NM
_TESS_LABEL = f'TESS ({_LAMBDA_TESS:g} nm)'


def planck_function(wavelength, temperature):
    """Spectral radiance B_lambda of a blackbody.

    Parameters
    ----------
    wavelength : astropy Quantity (e.g. nm)
    temperature : astropy Quantity (e.g. K)

    Returns
    -------
    astropy Quantity
        Power per unit area, solid angle and wavelength.
    """
    wl = wavelength.to(u.m)
    numerator = 2 * const.h * const.c**2 / wl**5
    exponent = (const.h * const.c) / (wl * const.k_B * temperature)
    return numerator / (np.exp(exponent) - 1)


@_widgets.notebook_style(11)
def planck_figure(scale=1.0):
    """Blackbody spectra of stars from type O to type M, with the g' and TESS
    bands marked: absolute (top, log scale) and each normalised to its own
    peak (bottom), which shows where each star gives out most of its light.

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
    stellar_types = {
        'O (40 000 K)': 40000,
        'B (20 000 K)': 20000,
        'A (9 000 K)':   9000,
        'F (7 000 K)':   7000,
        'G (5 800 K)':   5800,
        'K (4 500 K)':   4500,
        'M (3 000 K)':   3000,
    }
    colors = ['violet', 'blue', 'deepskyblue', 'green', 'gold', 'orange', 'firebrick']

    wavelengths = np.linspace(50, 2500, 800) * u.nm

    B_curves = {}
    for label, T in stellar_types.items():
        B_curves[label] = np.array([
            planck_function(wl, T * u.K).decompose().value
            for wl in wavelengths
        ])

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(14, 12), sharex=True)

    # ── Top panel: unnormalised (log scale) ──
    for (label, T), color in zip(stellar_types.items(), colors):
        ax_top.semilogy(wavelengths.value, B_curves[label],
                        color=color, linewidth=2, label=label)

    ax_top.axvline(_LAMBDA_G, color='blue', linestyle='--', linewidth=1.5, alpha=0.7,
                   label="g' band (477 nm)")
    ax_top.axvline(_LAMBDA_TESS, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
                   label=f'TESS band ({_LAMBDA_TESS:g} nm)')
    ax_top.axvspan(380, 700, alpha=0.05, color='blue')

    ax_top.set_ylabel('Spectral radiance B_λ(T)  [log scale]', fontsize=12)
    ax_top.set_title('Planck function for different stellar types — unnormalised',
                     fontsize=13, fontweight='bold')
    ax_top.legend(fontsize=9, loc='upper right', ncol=2)
    ax_top.grid(True, alpha=0.3, which='both')
    ax_top.set_xlim(50, 1500)
    ax_top.set_ylim(1e6, 1e18)

    # ── Bottom panel: normalised to each star's peak ──
    for (label, T), color in zip(stellar_types.items(), colors):
        B_norm = B_curves[label] / B_curves[label].max()
        ax_bot.plot(wavelengths.value, B_norm,
                    color=color, linewidth=2, label=label)

    ax_bot.axvline(_LAMBDA_G, color='blue', linestyle='--', linewidth=1.5, alpha=0.7,
                   label="g' band (477 nm)")
    ax_bot.axvline(_LAMBDA_TESS, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
                   label=f'TESS band ({_LAMBDA_TESS:g} nm)')
    ax_bot.axvspan(380, 700, alpha=0.05, color='blue')

    ax_bot.set_xlabel('Wavelength (nm)', fontsize=12)
    ax_bot.set_ylabel('Normalised spectral radiance', fontsize=12)
    ax_bot.set_title("Planck function — normalised to each star's peak",
                     fontsize=13, fontweight='bold')
    ax_bot.legend(fontsize=9, loc='upper right', ncol=2)
    ax_bot.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    return fig


def _blend_depths(T_1, R_1, T_alpha, R_alpha, T_beta, R_beta, dist_mult):
    """Observed eclipse depths of a blend in the g' and TESS bands."""
    scale = 1.0 / dist_mult**2
    geometric_depth = ((R_beta / R_alpha)**2).decompose()

    lambda_g    = _LAMBDA_G * u.nm
    lambda_TESS = _LAMBDA_TESS * u.nm

    # Flux from each star at each wavelength
    # F ∝ R² × B_λ(T), scaled by 1/distance²
    F_1_g    = (R_1**2     * planck_function(lambda_g,    T_1)).decompose().value
    F_1_TESS = (R_1**2     * planck_function(lambda_TESS, T_1)).decompose().value
    F_ag     = (R_alpha**2 * planck_function(lambda_g,    T_alpha)).decompose().value * scale
    F_at     = (R_alpha**2 * planck_function(lambda_TESS, T_alpha)).decompose().value * scale
    F_bg     = (R_beta**2  * planck_function(lambda_g,    T_beta)).decompose().value  * scale
    F_bt     = (R_beta**2  * planck_function(lambda_TESS, T_beta)).decompose().value  * scale

    # Total flux at each wavelength
    F_tot_g    = F_1_g    + F_ag + F_bg
    F_tot_TESS = F_1_TESS + F_at + F_bt

    # Observed eclipse depth at each wavelength
    depth_g    = geometric_depth.value * F_ag / F_tot_g
    depth_TESS = geometric_depth.value * F_at / F_tot_TESS
    return geometric_depth, scale, depth_g, depth_TESS


@_widgets.notebook_style(11)
def depth_vs_wavelength_figure(T_1=5800, R_1=1.0, T_alpha=9000, R_alpha=1.8,
                               T_beta=4500, R_beta=0.75, dist_mult=33.0, scale=1.0):
    """Eclipse depth against wavelength for a blended eclipsing binary.

    The target, Star 1, shares its pixel with a fainter, more distant pair:
    Star Beta eclipses Star Alpha. The diluted eclipse is deepest where Star
    Alpha is brightest relative to the others, so its depth changes with
    wavelength. A planet's depth stays the same (green line).

    Parameters
    ----------
    T_1, T_alpha, T_beta : float
        Temperatures of the three stars, in kelvin.
    R_1, R_alpha, R_beta : float
        Their radii, in solar radii.
    dist_mult : float
        How many times further away the eclipsing pair is than Star 1.
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    matplotlib.figure.Figure
    """
    T_1, T_alpha, T_beta = T_1 * u.K, T_alpha * u.K, T_beta * u.K
    R_1, R_alpha, R_beta = R_1 * u.R_sun, R_alpha * u.R_sun, R_beta * u.R_sun
    geometric_depth, scale, depth_g, depth_TESS = _blend_depths(
        T_1, R_1, T_alpha, R_alpha, T_beta, R_beta, dist_mult)

    wl_arr = np.linspace(400, 1000, 300) * u.nm

    F_1_wl = np.zeros(len(wl_arr))
    F_a_wl = np.zeros(len(wl_arr))
    F_b_wl = np.zeros(len(wl_arr))

    for i, wl in enumerate(wl_arr):
        F_1_wl[i] = (R_1**2     * planck_function(wl, T_1)).decompose().value
        F_a_wl[i] = (R_alpha**2 * planck_function(wl, T_alpha)).decompose().value * scale
        F_b_wl[i] = (R_beta**2  * planck_function(wl, T_beta)).decompose().value  * scale

    F_tot_wl = F_1_wl + F_a_wl + F_b_wl
    depth_wl = geometric_depth.value * F_a_wl / F_tot_wl

    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(wl_arr.value, depth_wl * 100, 'k-', linewidth=3, label='BEB observed depth')

    ax.plot(_LAMBDA_G, depth_g * 100, 'o', markersize=13, color='blue', zorder=5,
            label=f"g' (477 nm): {depth_g*100:.4f}%")
    ax.plot(_LAMBDA_TESS, depth_TESS * 100, 'o', markersize=13, color='red', zorder=5,
            label=f'{_TESS_LABEL}: {depth_TESS*100:.4f}%')

    ax.axhline(depth_TESS * 100, color='green', linestyle='--', linewidth=2, alpha=0.8,
               label='Achromatic planet (constant depth)')

    ax.axvline(_LAMBDA_G, color='blue', linestyle=':', linewidth=1.5, alpha=0.5)
    ax.axvline(_LAMBDA_TESS, color='red', linestyle=':', linewidth=1.5, alpha=0.5)

    ax.set_xlabel('Wavelength (nm)', fontsize=13)
    ax.set_ylabel('Observed eclipse depth (%)', fontsize=13)
    ax.set_title('Chromaticity: eclipse depth vs wavelength\n'
                 'the BEB depth rises steeply in the blue; a planet (green) stays flat',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(400, 1000)
    plt.tight_layout()
    plt.show()
    return fig


# ---------------------------------------------------------------------------
# The explorer
# ---------------------------------------------------------------------------

# Pre-compute wavelength array once
_wl_arr = np.linspace(400, 1000, 200) * u.nm


def _T_to_R(T_K):
    """Estimate main-sequence stellar radius from effective temperature.
    Power-law fit R/R_sun = (T/T_sun)^1.7 — reasonable approximation for ZAMS stars.
    """
    return (T_K / 5778) ** 1.7


def _star_spectrum(T_K, dist_scale=1.0):
    """Return flux array across _wl_arr for a main-sequence star at given temperature."""
    T = T_K * u.K
    R = _T_to_R(T_K) * u.R_sun
    return np.array([
        (R**2 * planck_function(wl, T)).decompose().value * dist_scale
        for wl in _wl_arr
    ])


def _flux_at(spectrum, wl_nm):
    return np.interp(wl_nm, _wl_arr.value, spectrum)


def _draw_blend(T1, T_alpha, T_beta, log_dist):
    dist_mult = 10**log_dist
    scale = 1.0 / dist_mult**2

    # Radii estimated from temperatures
    R_1     = _T_to_R(T1)
    R_alpha = _T_to_R(T_alpha)
    R_beta  = _T_to_R(T_beta)

    geom = (R_beta / R_alpha)**2

    # Spectra
    sp_1     = _star_spectrum(T1,     dist_scale=1.0)
    sp_alpha = _star_spectrum(T_alpha, dist_scale=scale)
    sp_beta  = _star_spectrum(T_beta,  dist_scale=scale)
    sp_total = sp_1 + sp_alpha + sp_beta

    # Flux fractions at each filter
    def fracs(wl_nm):
        f1 = _flux_at(sp_1,     wl_nm)
        fa = _flux_at(sp_alpha, wl_nm)
        fb = _flux_at(sp_beta,  wl_nm)
        ft = f1 + fa + fb
        return f1/ft, fa/ft, fb/ft

    f1_g,  fa_g,  fb_g  = fracs(_LAMBDA_G)
    f1_t,  fa_t,  fb_t  = fracs(_LAMBDA_TESS)

    # Depths
    dil_g    = geom * fa_g
    dil_TESS = geom * fa_t
    undil    = geom * fa_t / (fa_t + fb_t) if (fa_t + fb_t) > 0 else 0
    chrom    = (dil_g - dil_TESS) / dil_TESS * 100 if dil_TESS > 0 else 0

    # Depth vs wavelength
    depth_wl = geom * (sp_alpha / sp_total)

    # ── Plots ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    norm = _flux_at(sp_total, _LAMBDA_TESS)
    axes[0].plot(_wl_arr.value, sp_1     / norm, color='gold',      lw=2.5,
                 label=f'Star 1 ({T1:.0f} K, {R_1:.2f} R☉)')
    axes[0].plot(_wl_arr.value, sp_alpha / norm, color='royalblue', lw=2.5,
                 label=f'Star Alpha ({T_alpha:.0f} K, {R_alpha:.2f} R☉)')
    axes[0].plot(_wl_arr.value, sp_beta  / norm, color='firebrick', lw=2.5,
                 label=f'Star Beta ({T_beta:.0f} K, {R_beta:.2f} R☉)')
    axes[0].axvline(_LAMBDA_G,    color='blue', ls='--', lw=1.5, alpha=0.7, label="g' (477 nm)")
    axes[0].axvline(_LAMBDA_TESS, color='red',  ls='--', lw=1.5, alpha=0.7, label=_TESS_LABEL)
    axes[0].set_xlabel('Wavelength (nm)', fontsize=12)
    axes[0].set_ylabel('Flux (normalised to total at TESS band)', fontsize=12)
    axes[0].set_title('Flux contributions', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(400, 1000)

    axes[1].plot(_wl_arr.value, depth_wl * 100, 'k-', lw=3, label='BEB depth')
    axes[1].axhline(dil_TESS * 100, color='green', ls='--', lw=2, alpha=0.8,
                    label='Achromatic planet')
    axes[1].plot(_LAMBDA_G,    dil_g    * 100, 'o', ms=12, color='blue', zorder=5,
                 label=f"g': {dil_g*100:.4f}%")
    axes[1].plot(_LAMBDA_TESS, dil_TESS * 100, 'o', ms=12, color='red',  zorder=5,
                 label=f'TESS: {dil_TESS*100:.4f}%')
    axes[1].axvline(_LAMBDA_G,    color='blue', ls=':', lw=1.5, alpha=0.5)
    axes[1].axvline(_LAMBDA_TESS, color='red',  ls=':', lw=1.5, alpha=0.5)
    axes[1].set_xlabel('Wavelength (nm)', fontsize=12)
    axes[1].set_ylabel('Observed eclipse depth (%)', fontsize=12)
    axes[1].set_title('Eclipse depth vs wavelength', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(400, 1000)

    chrom_color = 'firebrick' if abs(chrom) > 10 else 'darkgreen'
    plt.suptitle(
        f'Dist. multiplier = {dist_mult:.1f}×   |   '
        f'Diluted TESS depth = {dil_TESS*100:.4f}%   |   '
        f'Undiluted depth = {undil*100:.1f}%   |   '
        f'Chromaticity = {chrom:.1f}%',
        fontsize=12, fontweight='bold', color=chrom_color
    )
    plt.tight_layout()
    plt.show()
    return fig


@_widgets.notebook_style(11)
def beb_explorer(T1=5800, T_alpha=9000, T_beta=4500, log_dist=1.52,
                 interactive=None, scale=1.0):
    """Change the stars in a blended eclipsing binary and watch its colour.

    Left: the light of the target (Star 1) and of the eclipsing pair (Alpha,
    eclipsed by Beta) across wavelength. Right: the observed eclipse depth
    against wavelength, with the g' and TESS bands marked. The heading gives
    the diluted TESS depth, the undiluted depth and the chromaticity (how much
    deeper the eclipse is in g' than in TESS, in per cent). Radii follow from
    the temperatures, R/R_sun = (T/5778 K)^1.7.

    Parameters
    ----------
    T1, T_alpha, T_beta : float
        Temperatures of Star 1, Star Alpha and Star Beta, in kelvin
        (sliders from 3000 to 10000 K).
    log_dist : float
        log10 of how many times further away the pair is than Star 1
        (slider from 0.3 to 1.7, i.e. 2 to 50 times).
    interactive : bool or None
        ``None`` shows sliders in a notebook and draws a still anywhere else;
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
    if not _widgets.use_widgets(interactive):
        return _draw_blend(T1, T_alpha, T_beta, log_dist)

    from ipywidgets import interactive as _interactive, FloatSlider
    # Sliders
    T1_slider     = FloatSlider(value=T1,  min=3000, max=10000, step=100,
                                description='T₁ (K)',       continuous_update=False,
                                style={'description_width': '80px'},
                                layout={'width': _widgets.px(500, scale)})
    Talpha_slider = FloatSlider(value=T_alpha,  min=3000, max=10000, step=100,
                                description='Tα (K)',       continuous_update=False,
                                style={'description_width': '80px'},
                                layout={'width': _widgets.px(500, scale)})
    Tbeta_slider  = FloatSlider(value=T_beta,  min=3000, max=10000, step=100,
                                description='Tβ (K)',       continuous_update=False,
                                style={'description_width': '80px'},
                                layout={'width': _widgets.px(500, scale)})
    dist_slider   = FloatSlider(value=log_dist,  min=0.3,  max=1.7,  step=0.02,
                                description='log₁₀(dist)', continuous_update=False,
                                style={'description_width': '80px'},
                                layout={'width': _widgets.px(500, scale)},
                                readout_format='.2f')
    return _interactive(_widgets.restyled(_draw_blend),
                        T1=T1_slider,
                        T_alpha=Talpha_slider,
                        T_beta=Tbeta_slider,
                        log_dist=dist_slider)
