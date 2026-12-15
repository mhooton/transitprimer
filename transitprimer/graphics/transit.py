"""What a transiting planet does to the light we see.

Four graphics: the transit itself (:func:`interactive_transit`), the period
and epoch (:func:`interactive_period`), how a/R* is linked to the light curve
(:func:`aRs_figure`), and a whole orbit including the planet's own light
(:func:`interactive_phasefold`).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

from . import _widgets

__all__ = ["interactive_transit", "interactive_period", "aRs_figure",
           "interactive_phasefold"]


def _uniform_flux(z, p):
    """Normalised flux for a uniform stellar disc (radius 1) occulted by an
    opaque disc of radius p at centre separation z (array-safe). The flux
    deficit is the circle-overlap (lens) area over the stellar area pi.
    Identical to batman's 'uniform' model. Shared by the widgets below."""
    z = np.asarray(z, dtype=float)
    flux = np.ones_like(z)

    inside = z <= 1.0 - p
    flux[inside] = 1.0 - p**2

    partial = (~inside) & (z < 1.0 + p)
    zp = z[partial]
    # clip arccos arguments against floating-point overshoot at the contacts
    k0 = np.arccos(np.clip((zp**2 + p**2 - 1.0) / (2.0 * zp * p), -1.0, 1.0))
    k1 = np.arccos(np.clip((zp**2 + 1.0 - p**2) / (2.0 * zp), -1.0, 1.0))
    lens = (p**2 * k0 + k1
            - 0.5 * np.sqrt(np.clip((1.0 + p - zp) * (zp + p - 1.0)
                                    * (zp - p + 1.0) * (zp + p + 1.0),
                                    0.0, None)))
    flux[partial] = 1.0 - lens / np.pi
    return flux


def _ld_flux(z, p, u):
    '''Normalised flux for a star with a LINEAR limb-darkening profile
    I(r) = 1 - u*(1 - sqrt(1 - r**2)) (centre = 1, limb = 1 - u), occulted by an
    opaque disc of radius p at centre separation z (array-safe). u = 0 reduces
    exactly to the uniform model. Computed by ring integration: each thin
    stellar ring contributes its brightness times the angular fraction of the
    ring the planet covers.'''
    z = np.asarray(z, dtype=float)
    if u == 0.0:
        return _uniform_flux(z, p)          # exact, and fast
    N = 200
    r = (np.arange(N) + 0.5) / N            # ring radii (midpoints in [0,1])
    bright = 1.0 - u * (1.0 - np.sqrt(1.0 - r**2))
    w = bright * r                          # ring flux weight (2*pi*dr cancels)
    zc = z[:, None]
    rr = r[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        arg = (rr**2 + zc**2 - p**2) / (2.0 * rr * zc)
        part = np.arccos(np.clip(arg, -1.0, 1.0)) / np.pi
    cover = np.where(zc + rr <= p, 1.0,                       # ring inside planet
                     np.where(np.abs(zc - rr) >= p, 0.0,      # ring outside planet
                              part))                          # partial: arc fraction
    blocked = (w[None, :] * cover).sum(axis=1)
    return 1.0 - blocked / w.sum()


@_widgets.notebook_style(12)
def interactive_transit(rp=0.121, b=0.30, u=0.0, show_radii=False,
                        show_contact_points=False, show_b_derivation=False,
                        x=None, interactive=None, scale=1.0):
    """Watch a planet cross its star and trace out the transit light curve.

    The planet moves along a straight chord across a limb-darkened star, and
    the light curve is drawn beneath it, lined up with the planet's position.
    Sliders set the radius ratio Rp/R*, the impact parameter b, the linear
    limb-darkening coefficient u and the planet's position; Play sweeps the
    planet across. The checkboxes mark the four contact points, draw the
    radii, and show how b is defined (which switches the other two off).

    Parameters
    ----------
    rp, b, u : float
        Starting values of the sliders (held within their ranges).
    show_radii, show_contact_points, show_b_derivation : bool
        Starting state of the three checkboxes.
    x : float, optional
        The planet's position along the chord, in stellar radii. By default
        the widget starts at the left of the sweep, and a still shows its
        end, so the whole light curve is drawn.
    interactive : bool or None
        ``None`` shows the widget in a notebook and draws a still anywhere
        else; ``False`` always draws the still.
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    widget or matplotlib.figure.Figure
        The widget when live, otherwise the still.

    Notes
    -----
    The vertical scale is exaggerated, and the depth is marked as the
    geometric depth ``(Rp/R*)**2`` whatever the limb darkening.
    """
    live = _widgets.use_widgets(interactive)
    W = _widgets.controls(live)
    if live:
        _widgets.close_live_widgets()        # close any open widget (any kind)
        _widgets.ensure_widget_backend('interactive_transit()')
        _widgets.enable_colab_widgets()

    # ----------------------------------------------------- physics helpers
    def _contacts(b, rp_rs):
        '''Planet-centre x-positions [x1, x2, x3, x4] for a chord at height
        y = -b. Contacts 1/4 are external tangency (sep = 1 + rp_rs), contacts
        2/3 internal tangency (sep = 1 - rp_rs). Returns NaNs where a contact
        pair does not exist (grazing / no transit).'''
        sep_T = 1.0 + rp_rs
        sep_F = 1.0 - rp_rs
        x14 = np.sqrt(sep_T**2 - b**2) if b < sep_T else np.nan
        x23 = np.sqrt(sep_F**2 - b**2) if b < sep_F else np.nan
        return np.array([-x14, -x23, x23, x14])


    # ------------------------------------------------ build the widget
    # ----------------------------------------------------------------- constants
    RP_MAX    = 0.20                    # slider maximum for Rp/R* (was 0.30)
    RP_MIN    = 6371.0 / 695700.0       # slider minimum: Earth / Sun radius ratio
    PAD       = 0.50                    # x padding beyond the widest contacts
    XMAX      = 1.0 + RP_MAX + PAD      # planet-centre sweep half-range (slider end)
    XLIM      = XMAX + RP_MAX + 0.06    # axes half-width: whole planet shows at the
                                        #   sweep ends, not just half of it
    X_LEFT    = -2.15                   # left x-limit: extra room for the y-axis labels
    Y_BASE    = -1.60                   # 100% brightness / no-transit baseline
    DEPTH_MAX = 0.55                    # drawn depth at rp = RP_MAX. With RP_MAX now
                                        #   0.20 this makes the 0.20 transit display
                                        #   at the SAME size the old 0.30 transit did.
    SCALE     = DEPTH_MAX / RP_MAX**2   # FIXED exaggeration (= 13.75 now)
    N_TRACE   = 700                     # samples in the traced curve
    N_FRAMES  = 240                     # play-button frames across the sweep
    Y_TOP     = 1.32                    # axes top (just clear of the parameter box)
    Y_SPINE   = -2.70                   # STATIC time axis y (below the duration arrows)
    Y_BOT     = -3.05                   # axes bottom (just below the time-axis title)

    # annotation stack geometry (axes units, stacked downward below the dip).
    # Layout, top -> bottom:  dip | t23 label | t23 arrow | t14 arrow | t14 label.
    ARW_PAD     = 0.04                  # every arrowhead stops this far short of its line
    GAP_DIP_TF  = 0.08                  # dip -> t23 label
    LBL_H       = 0.09                  # nominal label height
    GAP_LBL_ARW = 0.07                  # clearance between a label edge and its arrow
    GAP_TF_TT   = 0.05                  # t23 arrow -> t14 arrow (kept very small)

    # static reference-axis geometry
    X_SPINE = -XMAX                     # left (brightness) spine sits at the sweep start
    AX_COL  = '0.35'                    # colour of the static axis lines/labels
    y100 = Y_BASE                       # 100% brightness == no-transit baseline
    y102 = Y_BASE + SCALE * 0.02        # brightness spine extends to 102% (headroom)

    # limb-darkening disc sampling grid (computed once)
    _NGRID = 400
    _g = np.linspace(-1.0, 1.0, _NGRID)
    _GX, _GY = np.meshgrid(_g, _g)
    _INSIDE = (_GX**2 + _GY**2) <= 1.0
    _MU = np.sqrt(np.clip(1.0 - (_GX**2 + _GY**2), 0.0, None))   # cos(theta)

    # -------------------------------------------------------------------- figure
    # figsize is matched to the data aspect (width/height) so that, with equal
    # aspect, the content fills the canvas with negligible letterboxing.
    if live:
        plt.ioff()                      # display via the widget layout below
    fig, ax = plt.subplots(figsize=(7.0, 7.0 * (Y_TOP - Y_BOT) / (XLIM - X_LEFT)))
    fig.canvas.header_visible = False
    fig.canvas.toolbar_visible = False
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_xlim(X_LEFT, XLIM)
    ax.set_ylim(Y_BOT, Y_TOP)

    # static star: a copper-mapped linear-limb-darkening disc (filled by imshow)
    # plus a black limb outline. Intensity I(r) = 1 - u*(1 - sqrt(1-r^2)): the
    # centre (r=0) is 1 and the limb (r=1) is 1-u; u=0 gives a uniform disc. The
    # value maps straight through 'copper' with vmin=0, vmax=1.
    ax.set_autoscale_on(False)          # stop imshow from rescaling the axes
    star_img = ax.imshow(np.ma.array(np.ones_like(_MU), mask=~_INSIDE),
                         extent=(-1, 1, -1, 1), origin='lower', cmap='copper',
                         vmin=0.0, vmax=1.0, zorder=1, interpolation='bilinear')
    ax.add_patch(Circle((0, 0), 1.0, facecolor='none', edgecolor='black',
                        lw=1.2, zorder=2))
    _ld_state = {'u': None}


    def _update_star(u):
        # recolour the disc only when u actually changes (keeps x-drags smooth)
        if _ld_state['u'] == u:
            return
        _ld_state['u'] = u
        star_img.set_data(np.ma.array(1.0 - u * (1.0 - _MU), mask=~_INSIDE))

    # ===================== STATIC reference axes (drawn once) ================
    # The frame, titles, %-ticks and the '0' time-tick never change. The only
    # dynamic part is the +/-t/2 time-ticks below, which follow the contacts
    # (rp & b) but NOT the planet's swept position.
    # brightness (y) axis: spine (extends up to 102% headroom) + ticks + title
    ax.plot([X_SPINE, X_SPINE], [y102, Y_SPINE], color=AX_COL, lw=1.0, zorder=2)
    for _p in (92, 94, 96, 98, 100):
        _yy = Y_BASE - SCALE * (1.0 - _p / 100.0)
        ax.plot([X_SPINE - 0.04, X_SPINE], [_yy, _yy], color=AX_COL, lw=1.0, zorder=2)
        ax.text(X_SPINE - 0.07, _yy, f'{_p / 100.0:.2f}', fontsize=8,
                ha='right', va='center')
    ax.text(X_SPINE - 0.40, 0.5 * (y100 + Y_SPINE), 'Brightness', fontsize=9,
            rotation=90, ha='center', va='center')
    # time (x) axis: spine + static '0' tick + title
    ax.plot([X_SPINE, XMAX], [Y_SPINE, Y_SPINE], color=AX_COL, lw=1.0, zorder=2)
    ax.plot([0, 0], [Y_SPINE, Y_SPINE - 0.04], color=AX_COL, lw=1.0, zorder=2)
    ax.text(0, Y_SPINE - 0.07, '0', fontsize=8, ha='center', va='top')
    ax.text(0, Y_SPINE - 0.26, 'Time from mid-transit', fontsize=9,
            ha='center', va='top')

    # dynamic +/-t/2 time-ticks (positions follow the contacts; static in time)
    _xtick_labels = [r'$-t_{14}/2$', r'$-t_{23}/2$', r'$+t_{23}/2$', r'$+t_{14}/2$']
    xtick_lines = [ax.plot([], [], color=AX_COL, lw=1.0, zorder=2, visible=False)[0]
                   for _ in range(4)]
    xtick_texts = [ax.text(0, Y_SPINE - 0.07, lab, fontsize=8, ha='center',
                           va='top', visible=False) for lab in _xtick_labels]

    # dynamic artists (updated in place -- no figure rebuilds)
    chord,  = ax.plot([-XLIM, XLIM], [0, 0], ls=':', color='0.4', lw=0.9, zorder=2)
    bmark,  = ax.plot([0, 0], [0, 0], ls=':', color='0.4', lw=0.9, zorder=2)
    planet  = Circle((-XMAX, 0), 0.121, facecolor='black', edgecolor='black',
                     lw=1.0, zorder=4)
    ax.add_patch(planet)
    # radius markers (toggled by 'Show radii'). Both lines run 45 deg clockwise
    # from straight-up (up-and-to-the-right). Star line/label are black & static;
    # planet line/label are white and move with the planet.
    _S45 = np.sqrt(0.5)
    star_r_line, = ax.plot([0.0, _S45], [0.0, _S45], color='black', lw=1.0,
                           zorder=5, visible=False)
    star_r_lbl = ax.text(0.5 * _S45 + 0.05, 0.5 * _S45 - 0.05, r'$R_*$',
                         color='black', fontsize=12, ha='left', va='top',
                         zorder=6, visible=False)
    planet_r_line, = ax.plot([], [], color='white', lw=1.0, zorder=5,
                             visible=False)
    planet_r_lbl = ax.text(0, 0, r'$R_p$', color='white', fontsize=11,
                           ha='center', va='top', zorder=6, visible=False)
    # dF = 0 (no-transit) reference: dotted line traced out with the planet, drawn
    # UNDER the solid curve so it coincides on the flat baseline and only shows in
    # the dip -- making the transit depth directly visible.
    nodip,  = ax.plot([], [], ls=':', color='black', lw=1.2, zorder=2)
    trace,  = ax.plot([], [], color='black', lw=1.5, zorder=3)
    dot,    = ax.plot([], [], 'o', color='black', ms=4, zorder=4)
    readout = ax.text(X_LEFT + 0.06, Y_TOP - 0.05, '', fontsize=9, va='top',
                      ha='left', family='monospace',
                      bbox=dict(boxstyle='round', fc='white', ec='0.7', alpha=0.9))

    # --- persistent contact-point markers (toggled by the checkbox) ----------
    # Shown only for contacts the planet has already reached (x >= contact x).
    # Outlines are unfilled so the star shows through; a plumb line drops from the
    # disc centre to the t14 arrow (contacts 1 & 4) or t23 arrow (contacts 2 & 3).
    contact_outlines = [Circle((0, 0), 0.1, facecolor='none', edgecolor='black',
                               lw=1.0, zorder=4, visible=False) for _ in range(4)]
    for _c in contact_outlines:
        ax.add_patch(_c)
    contact_nums = [ax.text(0, 0, str(i + 1), fontsize=9, ha='center', va='center',
                            zorder=5, visible=False) for i in range(4)]
    contact_vlines = [ax.plot([], [], ls='-', color='0.55', lw=0.8, zorder=2,
                              visible=False)[0] for _ in range(4)]

    # --- b-definition overlay artists (toggled by chk_b) ---------------------
    # Distinct from the contact-point and radii overlays (which are suppressed
    # while this is on). Makes the impact-parameter derivation visible: the
    # vertical b leg, the transit chord, two right triangles -- OUTER on the
    # right ending at contact 4 (external tangency, hypotenuse R*+Rp), INNER on
    # the left ending at contact 2 (internal tangency, hypotenuse R*-Rp) --
    # sharing the b leg and right angle at the chord foot (0, -b). Each
    # hypotenuse is split at the stellar limb into an R* part and an R_p part.
    # The half-chord legs l14 / l23 are plumbed down to the t14 / t23 arrows.
    # All anchored to the contacts (set by b and rp), static under the sweep.
    _BCOL_B   = '#0D47A1'   # impact parameter b (vertical leg)
    _BCOL_LEG = '#1B5E20'   # half-chord legs l14, l23 (horizontal)
    _BCOL_HYP = '#6A1B9A'   # hypotenuse R* portion / inner hypotenuse
    _BCOL_RP  = '#C2185B'   # R_p portion of the hypotenuse decomposition

    bdef_chord, = ax.plot([], [], color='0.25', lw=1.0, zorder=2, visible=False)
    bdef_bleg,  = ax.plot([], [], color=_BCOL_B, lw=2.2, zorder=6, visible=False)
    bdef_bl_lbl = ax.text(0, 0, r'$b$', color=_BCOL_B, fontsize=13, ha='right',
                          va='center', zorder=7, visible=False)
    bdef_rangle, = ax.plot([], [], color='0.25', lw=1.0, zorder=6, visible=False)

    # outer triangle (right, contact 4): leg + hypotenuse split R* | R_p + dot
    bdef_olg,  = ax.plot([], [], color=_BCOL_LEG, lw=2.0, zorder=5, visible=False)
    bdef_ohR,  = ax.plot([], [], color=_BCOL_HYP, lw=2.0, zorder=5, visible=False)
    bdef_ohP,  = ax.plot([], [], color=_BCOL_RP,  lw=2.0, zorder=5, visible=False)
    bdef_odot, = ax.plot([], [], 'o', color='black', ms=3, zorder=6, visible=False)
    bdef_olg_lbl = ax.text(0, 0, r'$\ell_{14}$', color=_BCOL_LEG, fontsize=12,
                           ha='center', va='top', zorder=7, visible=False)
    bdef_oR_lbl  = ax.text(0, 0, r'$R_*$', color=_BCOL_HYP, fontsize=11,
                           ha='center', va='center', zorder=7, visible=False)
    bdef_oP_lbl  = ax.text(0, 0, r'$R_p$', color=_BCOL_RP, fontsize=11,
                           ha='center', va='center', zorder=7, visible=False)

    # inner triangle (left, contact 2): leg + hypotenuse (R*-R_p) + dashed R_p ext
    bdef_ilg,  = ax.plot([], [], color=_BCOL_LEG, lw=2.0, zorder=5, visible=False)
    bdef_ih,   = ax.plot([], [], color=_BCOL_HYP, lw=2.0, zorder=5, visible=False)
    bdef_iext, = ax.plot([], [], color=_BCOL_RP, lw=1.4, ls='--', zorder=4,
                         visible=False)
    bdef_idot, = ax.plot([], [], 'o', color='black', ms=3, zorder=6, visible=False)
    bdef_ilg_lbl = ax.text(0, 0, r'$\ell_{23}$', color=_BCOL_LEG, fontsize=12,
                           ha='center', va='top', zorder=7, visible=False)
    bdef_ih_lbl  = ax.text(0, 0, r'$R_*\!-\!R_p$', color=_BCOL_HYP, fontsize=11,
                           ha='center', va='center', zorder=7, visible=False)
    bdef_iP_lbl  = ax.text(0, 0, r'$R_p$', color=_BCOL_RP, fontsize=11,
                           ha='center', va='center', zorder=7, visible=False)

    # contact outlines at 2 and 4 (reuse the look; distinct artists)
    bdef_c2 = Circle((0, 0), 0.1, facecolor='none', edgecolor='black', lw=1.0,
                     zorder=5, visible=False)
    bdef_c4 = Circle((0, 0), 0.1, facecolor='none', edgecolor='black', lw=1.0,
                     zorder=5, visible=False)
    ax.add_patch(bdef_c2)
    ax.add_patch(bdef_c4)

    # plumb lines: contact 4 -> t14 arrow, contact 2 -> t23 arrow
    bdef_plumb_o, = ax.plot([], [], ls='-', color='0.55', lw=0.8, zorder=2,
                            visible=False)
    bdef_plumb_i, = ax.plot([], [], ls='-', color='0.55', lw=0.8, zorder=2,
                            visible=False)

    _bdef_artists = (bdef_chord, bdef_bleg, bdef_bl_lbl, bdef_rangle,
                     bdef_olg, bdef_ohR, bdef_ohP, bdef_odot, bdef_olg_lbl,
                     bdef_oR_lbl, bdef_oP_lbl,
                     bdef_ilg, bdef_ih, bdef_iext, bdef_idot, bdef_ilg_lbl,
                     bdef_ih_lbl, bdef_iP_lbl,
                     bdef_c2, bdef_c4, bdef_plumb_o, bdef_plumb_i)
    _bdef_inner_artists = (bdef_ilg, bdef_ih, bdef_iext, bdef_idot, bdef_ilg_lbl,
                           bdef_ih_lbl, bdef_iP_lbl, bdef_c2, bdef_plumb_i)

    # ------------------------------------------------------ dF arrow (vertical)
    # Two single-point markers (up + down) joined by a line, mutated in place.
    dF_top,  = ax.plot([0], [Y_BASE], color='black', lw=0, marker='^',
                       markersize=5, markerfacecolor='black', zorder=3)
    dF_bot,  = ax.plot([0], [Y_BASE], color='black', lw=0, marker='v',
                       markersize=5, markerfacecolor='black', zorder=3)
    dF_line, = ax.plot([0, 0], [Y_BASE, Y_BASE], color='black', lw=1.0, zorder=3)
    dF_lbl   = ax.text(0.06, Y_BASE, r'$\Delta F$', fontsize=12,
                       va='center', ha='left', zorder=3)

    # ------------------------------------------------------ t23 arrow (horizontal)
    tF_line,  = ax.plot([], [], color='black', lw=1.0, zorder=3)
    tF_left,  = ax.plot([], [], color='black', lw=0, marker='<',
                        markersize=5, markerfacecolor='black', zorder=3)
    tF_right, = ax.plot([], [], color='black', lw=0, marker='>',
                        markersize=5, markerfacecolor='black', zorder=3)
    tF_lbl    = ax.text(0, 0, r'$t_{23}$', fontsize=13, ha='center', va='top', zorder=3)

    # ------------------------------ ingress / egress arrows (same y as t23)
    # t_ingress = contacts 1->2, t_egress = contacts 3->4: a teaching breakdown
    # of t14 = t_ingress + t23 + t_egress. Same arrow level and label padding as
    # t23 (labels may be wider than their short arrows -- that is intended).
    ing_line,  = ax.plot([], [], color='black', lw=1.0, zorder=3)
    ing_left,  = ax.plot([], [], color='black', lw=0, marker='<',
                         markersize=5, markerfacecolor='black', zorder=3)
    ing_right, = ax.plot([], [], color='black', lw=0, marker='>',
                         markersize=5, markerfacecolor='black', zorder=3)
    ing_lbl    = ax.text(0, 0, r'$t_\mathrm{ingress}$', fontsize=13,
                         ha='center', va='top', zorder=3)
    egr_line,  = ax.plot([], [], color='black', lw=1.0, zorder=3)
    egr_left,  = ax.plot([], [], color='black', lw=0, marker='<',
                         markersize=5, markerfacecolor='black', zorder=3)
    egr_right, = ax.plot([], [], color='black', lw=0, marker='>',
                         markersize=5, markerfacecolor='black', zorder=3)
    egr_lbl    = ax.text(0, 0, r'$t_\mathrm{egress}$', fontsize=13,
                         ha='center', va='top', zorder=3)

    # ------------------------------------------------------ t14 arrow (horizontal)
    tT_line,  = ax.plot([], [], color='black', lw=1.0, zorder=3)
    tT_left,  = ax.plot([], [], color='black', lw=0, marker='<',
                        markersize=5, markerfacecolor='black', zorder=3)
    tT_right, = ax.plot([], [], color='black', lw=0, marker='>',
                        markersize=5, markerfacecolor='black', zorder=3)
    tT_lbl    = ax.text(0, 0, r'$t_{14}$', fontsize=13, ha='center', va='top', zorder=3)

    # collect all annotation artists for bulk visibility toggling
    _tF_artists = (tF_line, tF_left, tF_right, tF_lbl)
    _ie_artists = (ing_line, ing_left, ing_right, ing_lbl,
                   egr_line, egr_left, egr_right, egr_lbl)
    _tT_artists = (tT_line, tT_left, tT_right, tT_lbl)
    _dF_artists = (dF_top, dF_bot, dF_line, dF_lbl)
    _contact_artists = tuple(contact_outlines + contact_nums + contact_vlines)

    # ------------------------------------------------------------------- widgets
    # Slider descriptions are plain unicode: ipywidgets in Colab does not render
    # LaTeX in the description, so '$R_p/R_*$' would show literally. The math in
    # the in-figure readout still renders (matplotlib mathtext).
    x0 = (-XMAX if live else XMAX) if x is None else float(np.clip(x, -XMAX, XMAX))
    _sty = {'description_width': 'initial'}
    s_rp = W.FloatSlider(value=float(np.clip(rp, RP_MIN, RP_MAX)),
                         min=RP_MIN, max=RP_MAX, step=0.002,
                         description='Rₚ/R⋆', readout_format='.3f',
                         continuous_update=True, style=_sty)
    s_b  = W.FloatSlider(value=float(np.clip(b, 0.0, 1.25)),
                         min=0.0, max=1.25, step=0.01,
                         description='b', continuous_update=True, style=_sty)
    s_ld = W.FloatSlider(value=min(max(float(u), 0.0), 0.8), min=0.0, max=0.8, step=0.01,
                         description='u', readout_format='.2f',
                         continuous_update=True, style=_sty)
    s_x  = W.FloatSlider(value=x0, min=-XMAX, max=XMAX, step=2 * XMAX / N_FRAMES,
                         description='x/R⋆', readout_format='.2f',
                         continuous_update=True, style=_sty,
                         layout=W.Layout(width=_widgets.px(520, scale)))
    chk  = W.Checkbox(value=show_contact_points, description='Show contact points',
                      indent=False, style=_sty)
    chk_r = W.Checkbox(value=show_radii, description='Show radii',
                       indent=False, style=_sty)
    chk_b = W.Checkbox(value=show_b_derivation, description='b definition',
                       indent=False, style=_sty)
    if show_b_derivation:                 # b definition supersedes the other two
        chk.value = False
        chk_r.value = False
        chk.disabled = True
        chk_r.disabled = True
    play = W.Play(value=0, min=0, max=N_FRAMES, step=1, interval=25,
                  description='play')


    def _on_frame(change):
        s_x.value = -XMAX + 2.0 * XMAX * change['new'] / N_FRAMES


    play.observe(_on_frame, names='value')


    # -------------------------------------------------------------------- update
    def redraw(_=None):
        rp, b, xp = s_rp.value, s_b.value, s_x.value
        u = s_ld.value
        _update_star(u)                     # recolour the limb-darkened disc

        # geometry panel
        planet.set_radius(rp)
        planet.center = (xp, -b)
        chord.set_ydata([-b, -b])
        bmark.set_data([0, 0], [0, -b])

        # radius markers (Show radii): star is static, planet follows the disc;
        # R_p label sits immediately below the planet centre, centred.
        _show_r = chk_r.value
        star_r_line.set_visible(_show_r)
        star_r_lbl.set_visible(_show_r)
        planet_r_line.set_visible(_show_r)
        planet_r_lbl.set_visible(_show_r)
        if _show_r:
            planet_r_line.set_data([xp, xp + rp * _S45], [-b, -b + rp * _S45])
            planet_r_lbl.set_position((xp, -b - 0.03))

        # light curve traced up to the current position (linear LD; u=0 -> uniform)
        xs = np.linspace(-XMAX, xp, N_TRACE)
        f = _ld_flux(np.sqrt(xs**2 + b**2), rp, u)
        ys = Y_BASE - SCALE * (1.0 - f)
        trace.set_data(xs, ys)
        dot.set_data([xp], [ys[-1]])
        nodip.set_data([-XMAX, xp], [Y_BASE, Y_BASE])   # dF = 0 reference

        xc = _contacts(b, rp)
        no_transit = np.isnan(xc[0])
        grazing    = np.isnan(xc[1])

        # -------------------------------------------------------- dF arrow
        # dF ALWAYS marks the geometric depth (Rp/R*)^2 -- i.e. the depth with u = 0
        # -- independent of the current limb darkening, so dF stays equal to the
        # square of the radius ratio. The duration stack anchors to whichever is
        # deeper (geometric or the actual limb-darkened minimum) so it always sits
        # clear of the drawn curve. Head padding shrinks for very shallow dips.
        depth_geom   = SCALE * rp**2
        depth_actual = SCALE * (1.0 - _ld_flux(np.array([b]), rp, u)[0])
        y_dip = Y_BASE - max(depth_geom, depth_actual)   # duration-stack floor
        if no_transit:
            for a in _dF_artists:
                a.set_visible(False)
        else:
            for a in _dF_artists:
                a.set_visible(True)
            y_dip_geom = Y_BASE - depth_geom
            y_pad = min(ARW_PAD, 0.30 * depth_geom)
            y_dF_bot = y_dip_geom + y_pad
            y_dF_top = Y_BASE - y_pad
            dF_line.set_data([0, 0], [y_dF_bot, y_dF_top])
            dF_top.set_data([0], [y_dF_top])
            dF_bot.set_data([0], [y_dF_bot])
            dF_lbl.set_position((0.06, 0.5 * (y_dF_top + y_dF_bot)))

        # -------------------------------------------------------- t23 / t14 arrows
        if no_transit:
            for a in _tF_artists + _ie_artists + _tT_artists + _contact_artists:
                a.set_visible(False)
        else:
            # stacked downward from the dip; the two arrows are close together and
            # each label hugs its own arrow on the outside with clearance
            # GAP_LBL_ARW (identical above t23 and below t14).
            y_tF_lbl_top = y_dip - GAP_DIP_TF                 # t23 label top
            y_tF_arrow   = y_tF_lbl_top - LBL_H - GAP_LBL_ARW # t23 arrow
            y_tT_arrow   = y_tF_arrow - GAP_TF_TT             # t14 arrow (just below)
            y_tT_lbl_top = y_tT_arrow - GAP_LBL_ARW           # t14 label top

            # t14 arrow always present when there is a transit
            for a in _tT_artists:
                a.set_visible(True)
            tT_line.set_data([xc[0] + ARW_PAD, xc[3] - ARW_PAD], [y_tT_arrow, y_tT_arrow])
            tT_left.set_data([xc[0] + ARW_PAD], [y_tT_arrow])
            tT_right.set_data([xc[3] - ARW_PAD], [y_tT_arrow])
            tT_lbl.set_position((0.0, y_tT_lbl_top))
            tT_lbl.set_va('top')

            if grazing:
                for a in _tF_artists + _ie_artists:
                    a.set_visible(False)
            else:
                for a in _tF_artists + _ie_artists:
                    a.set_visible(True)
                tF_line.set_data([xc[1] + ARW_PAD, xc[2] - ARW_PAD], [y_tF_arrow, y_tF_arrow])
                tF_left.set_data([xc[1] + ARW_PAD], [y_tF_arrow])
                tF_right.set_data([xc[2] - ARW_PAD], [y_tF_arrow])
                tF_lbl.set_position((0.0, y_tF_lbl_top))   # label sits below the dip
                tF_lbl.set_va('top')

                # ingress (1->2) and egress (3->4): same y as t23, labels at the
                # same height; padding is adaptive since the spans are narrow.
                ing_pad = min(ARW_PAD, 0.30 * (xc[1] - xc[0]))
                egr_pad = min(ARW_PAD, 0.30 * (xc[3] - xc[2]))
                ing_line.set_data([xc[0] + ing_pad, xc[1] - ing_pad], [y_tF_arrow, y_tF_arrow])
                ing_left.set_data([xc[0] + ing_pad], [y_tF_arrow])
                ing_right.set_data([xc[1] - ing_pad], [y_tF_arrow])
                ing_lbl.set_position((0.5 * (xc[0] + xc[1]), y_tF_lbl_top))
                egr_line.set_data([xc[2] + egr_pad, xc[3] - egr_pad], [y_tF_arrow, y_tF_arrow])
                egr_left.set_data([xc[2] + egr_pad], [y_tF_arrow])
                egr_right.set_data([xc[3] - egr_pad], [y_tF_arrow])
                egr_lbl.set_position((0.5 * (xc[2] + xc[3]), y_tF_lbl_top))

            # -------------------------------------------------- contact markers
            # Reveal a contact (outline + number + plumb line) once the planet has
            # reached it. Plumb line drops to the t14 arrow for contacts 1 & 4 and
            # to the t23 arrow for contacts 2 & 3.
            show = chk.value
            y_drop = [y_tT_arrow, y_tF_arrow, y_tF_arrow, y_tT_arrow]
            for i in range(4):
                xi = xc[i]
                vis = show and (not np.isnan(xi)) and (xp >= xi)
                contact_outlines[i].set_visible(vis)
                contact_nums[i].set_visible(vis)
                contact_vlines[i].set_visible(vis)
                if vis:
                    contact_outlines[i].set_center((xi, -b))
                    contact_outlines[i].set_radius(rp)
                    contact_nums[i].set_position((xi, -b))
                    contact_vlines[i].set_data([xi, xi], [-b, y_drop[i]])

        # -------------------------------------------------- +/-t/2 time-ticks
        # Positioned at the contacts (so they follow rp & b) but unaffected by the
        # planet's swept position -- the static-in-time behaviour requested.
        for i in range(4):
            xi = xc[i]
            vis = (not no_transit) and (not np.isnan(xi))
            xtick_lines[i].set_visible(vis)
            xtick_texts[i].set_visible(vis)
            if vis:
                xtick_lines[i].set_data([xi, xi], [Y_SPINE, Y_SPINE - 0.04])
                xtick_texts[i].set_position((xi, Y_SPINE - 0.07))

        # -------------------------------------------------- b-definition overlay
        # The geometric terms of the impact-parameter derivation, anchored to the
        # contacts (static under the sweep). Shown only when chk_b is on and a
        # transit exists; the standalone contacts/radii overlays are suppressed
        # while it is on (handled in _on_bdef). Uses y_tT_arrow / y_tF_arrow from
        # the duration block above for the plumb-line drops.
        if (not chk_b.value) or no_transit:
            for a in _bdef_artists:
                a.set_visible(False)
        else:
            x14 = xc[3]                       # +x14  (contact 4, right)
            # emphasised chord across the transit span
            bdef_chord.set_data([-x14, x14], [-b, -b])
            bdef_chord.set_visible(True)
            # vertical b leg + label + right-angle mark at the foot (0, -b)
            bdef_bleg.set_data([0, 0], [0, -b])
            bdef_bleg.set_visible(True)
            bdef_bl_lbl.set_position((-0.05, -0.5 * b))
            bdef_bl_lbl.set_visible(b > 0.05)
            _sq = 0.05
            if b > _sq + 0.02:
                bdef_rangle.set_data([_sq, _sq, 0.0], [-b, -b + _sq, -b + _sq])
                bdef_rangle.set_visible(True)
            else:
                bdef_rangle.set_visible(False)

            # outer triangle (right, contact 4): external tangency, hyp = R* + R_p
            sepT = 1.0 + rp
            uxo, uyo = x14 / sepT, -b / sepT          # limb crossing on the hyp
            bdef_olg.set_data([0, x14], [-b, -b])
            bdef_ohR.set_data([0, uxo], [0, uyo])     # R* part: centre -> limb
            bdef_ohP.set_data([uxo, x14], [uyo, -b])  # R_p part: limb -> planet
            bdef_odot.set_data([uxo], [uyo])
            _LBL = 0.12                               # perpendicular label offset
            nox, noy = b / sepT, x14 / sepT           # outward normal (up-right)
            bdef_olg_lbl.set_position((0.5 * x14, -b - 0.05))
            bdef_oR_lbl.set_position((0.5 * uxo + _LBL * nox,
                                      0.5 * uyo + _LBL * noy))
            bdef_oP_lbl.set_position((0.5 * (uxo + x14) + _LBL * nox,
                                      0.5 * (uyo - b) + _LBL * noy))
            for a in (bdef_olg, bdef_ohR, bdef_ohP, bdef_odot,
                      bdef_olg_lbl, bdef_oR_lbl, bdef_oP_lbl):
                a.set_visible(True)
            bdef_c4.set_center((x14, -b))
            bdef_c4.set_radius(rp)
            bdef_c4.set_visible(True)
            bdef_plumb_o.set_data([x14, x14], [-b, y_tT_arrow])  # -> t14 arrow
            bdef_plumb_o.set_visible(True)

            # inner triangle (left, contact 2): internal tangency, hyp = R* - R_p
            if grazing:
                for a in _bdef_inner_artists:
                    a.set_visible(False)
            else:
                x23 = xc[2]                            # +x23 magnitude
                sepF = 1.0 - rp
                uxi, uyi = -x23 / sepF, -b / sepF      # limb beyond contact 2
                bdef_ilg.set_data([0, -x23], [-b, -b])
                bdef_ih.set_data([0, -x23], [0, -b])   # hypotenuse = R* - R_p
                bdef_iext.set_data([-x23, uxi], [-b, uyi])  # dashed R_p to limb
                bdef_idot.set_data([uxi], [uyi])
                nix, niy = -b / sepF, x23 / sepF      # outward normal (up-left)
                bdef_ilg_lbl.set_position((-0.5 * x23, -b - 0.05))
                bdef_ih_lbl.set_position((-0.5 * x23 + _LBL * nix,
                                          -0.5 * b + _LBL * niy))
                bdef_iP_lbl.set_position((0.5 * (-x23 + uxi) + _LBL * nix,
                                          0.5 * (-b + uyi) + _LBL * niy))
                for a in (bdef_ilg, bdef_ih, bdef_iext, bdef_idot,
                          bdef_ilg_lbl, bdef_ih_lbl, bdef_iP_lbl):
                    a.set_visible(True)
                bdef_c2.set_center((-x23, -b))
                bdef_c2.set_radius(rp)
                bdef_c2.set_visible(True)
                bdef_plumb_i.set_data([-x23, -x23], [-b, y_tF_arrow])  # -> t23 arrow
                bdef_plumb_i.set_visible(True)

        # -------------------------------------------------------- readout text
        dF = rp**2
        if no_transit:
            geom = 'no transit'
        elif grazing:
            geom = 'grazing: $t_{23} = 0$'
        else:
            geom = f'$Y = {(xc[2]-xc[1])/(xc[3]-xc[0]):.3f}$'
        readout.set_text(f'$R_p/R_* = {rp:.3f}$   $b = {b:.2f}$   '
                         f'$\\Delta F = {dF:.4f}$   ' + geom)

        fig.canvas.draw_idle()


    def _on_bdef(change):
        # "b definition" supersedes the standalone contacts / radii overlays:
        # turning it on unticks and disables them; turning it off re-enables them.
        on = change['new']
        chk.disabled = on
        chk_r.disabled = on
        if on:
            chk.value = False
            chk_r.value = False
        redraw()


    for w in (s_rp, s_b, s_ld, s_x):
        w.observe(redraw, names='value')
    chk.observe(redraw, names='value')
    chk_r.observe(redraw, names='value')      # (was missing) Show radii now live
    chk_b.observe(_on_bdef, names='value')

    redraw()

    if not live:
        plt.show()
        return fig

    _box = W.VBox([W.HBox([s_rp, s_b, s_ld]),
            W.HBox([chk, chk_r, chk_b]),
            fig.canvas,
            W.HBox([play, s_x])])
    _widgets.LIVE_WIDGETS.append((fig, _box))
    return _box


@_widgets.notebook_style(12)
def interactive_period(t=None, interactive=None, scale=1.0):
    """Show what the period P and the epoch t0 of a transit light curve mean.

    A planet follows a circular orbit, seen almost edge-on, while its light
    curve is drawn below. The light dips each time the planet passes in front
    of the star, and not when it passes behind (the planet's own light is not
    included). The transit centres are marked only as t0, t0 + P and t0 + 2P.
    Everything except time is fixed; the slider and Play move time.

    Parameters
    ----------
    t : float, optional
        How far through the time window to show, from 0 (the start) to 1
        (the end). By default the widget starts at 0 and a still shows 1, so
        all three transits are drawn.
    interactive : bool or None
        ``None`` shows the widget in a notebook and draws a still anywhere
        else; ``False`` always draws the still.
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    widget or matplotlib.figure.Figure
        The widget when live, otherwise the still.
    """

    live = _widgets.use_widgets(interactive)
    W = _widgets.controls(live)
    if live:
        _widgets.close_live_widgets()        # close any open widget (any kind)
        _widgets.ensure_widget_backend('interactive_period()')
        _widgets.enable_colab_widgets()

    # ----------------------------------------------------- fixed parameters
    # P and t0 are nominal constants, chosen so the window runs from just before
    # transit 0 to just after transit 2. They are never shown as numbers.
    P     = 3.5           # period          (nominal)
    T0    = 0.8           # epoch / t0      (nominal; offset from t = 0)
    RP    = 0.12          # Rp/R*  (fixed -- this widget is only about P & t0)
    B     = 0.40          # impact parameter (fixed, moderate -> near edge-on)
    A_RS  = 3.2           # a/R*   (nominal; sets how flat the projected orbit is)
    DEPTH = RP**2         # geometric transit depth, (Rp/R*)^2
    POST  = 0.18          # trailing margin after transit 2, as a fraction of P
    T_END = T0 + 2.0 * P + POST * P      # right edge of the time window

    def _phase(t):
        return 2.0 * np.pi * (t - T0) / P

    def _planet_xy(t):
        # sky-plane projection (units of R*): x along the orbit, y the small
        # near-edge-on offset. Transit (front) at t = t0, t0+P, t0+2P.
        th = _phase(t)
        return A_RS * np.sin(th), B * np.cos(th)

    def _flux(t):
        th = _phase(t)
        x = A_RS * np.sin(th)
        y = B * np.cos(th)
        d = np.sqrt(x * x + y * y)
        f = _uniform_flux(d, RP)
        # planet behind the star (cos th < 0): occultation, no dip in our model
        return np.where(np.cos(th) > 0.0, f, 1.0)

    # animation: many frames + a slow per-frame interval = a leisurely sweep
    N_FRAMES = 400
    N_TRACE  = 1000

    # ----------------------------------------------------- figure
    if live:
        plt.ioff()
    fig, (axo, axl) = plt.subplots(
        2, 1, figsize=(7.6, 5.4),
        gridspec_kw=dict(height_ratios=[1.35, 1.0]))
    fig.canvas.header_visible = False
    fig.canvas.toolbar_visible = False
    fig.subplots_adjust(left=0.06, right=0.99, top=0.97, bottom=0.11, hspace=0.22)

    # --- top: orbit view (observer = the reader; almost edge-on) ---------
    axo.set_aspect('equal')
    axo.axis('off')
    XO = A_RS + RP + 0.25                 # just clear of the planet at elongation
    axo.set_xlim(-XO, XO)
    axo.set_ylim(-1.08, 1.08)
    # projected orbit path (flat ellipse x = a sinθ, y = b cosθ). The top half
    # (y > 0) passes IN FRONT of the star, the bottom half (y < 0) behind it --
    # matching the planet, which transits at the top and is occulted at the bottom.
    _thf = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 200)   # front arc (cosθ > 0)
    _thb = np.linspace(0.5 * np.pi, 1.5 * np.pi, 200)    # back arc  (cosθ < 0)
    axo.plot(A_RS * np.sin(_thb), B * np.cos(_thb), ls=':', color='0.6',
             lw=0.9, zorder=1)            # behind the star
    # star
    axo.add_patch(Circle((0, 0), 1.0, facecolor=plt.cm.copper(0.85),
                         edgecolor='black', lw=1.2, zorder=2))
    axo.plot(A_RS * np.sin(_thf), B * np.cos(_thf), ls=':', color='0.6',
             lw=0.9, zorder=3)            # in front of the star
    # planet (z-order flips front/back in redraw)
    planet = Circle((0.0, B), RP, facecolor='black', edgecolor='black',
                    lw=1.0, zorder=4)
    axo.add_patch(planet)

    # --- bottom: light curve, flux vs time (no numeric axes) ------------
    axl.set_xlabel('Time', fontsize=10)
    axl.set_ylabel('Brightness', fontsize=10)
    axl.set_yticks([])
    YTOP = 1.0 + 1.55 * DEPTH
    YBOT = 1.0 - 2.4 * DEPTH
    axl.set_ylim(YBOT, YTOP)
    axl.set_xlim(0.0, T_END)
    # the ONLY x labels: the three transit centres, named algebraically
    centres = [T0, T0 + P, T0 + 2.0 * P]
    axl.set_xticks(centres)
    axl.set_xticklabels([r'$t_0$', r'$t_1 = t_0 + P$', r'$t_2 = t_0 + 2P$'])

    axl.axhline(1.0, color='0.7', lw=0.8, zorder=1)            # baseline

    # static measurement annotations (P, t0 fixed -> drawn once):
    # dotted drop-lines at 0, t0, t0+P, t0+2P, and a |--t0--|--P--|--P--| arrow row.
    marks = [0.0] + centres
    for mx in marks:
        axl.axvline(mx, color='0.6', lw=0.8, ls=':', zorder=2)
    y_ann = 1.0 + 0.75 * DEPTH
    segs = [(0.0, T0), (T0, T0 + P), (T0 + P, T0 + 2.0 * P)]
    seg_lbls = (r'$t_0$', r'$P$', r'$P$')
    for (x0, x1), s in zip(segs, seg_lbls):
        axl.add_patch(FancyArrowPatch((x0, y_ann), (x1, y_ann),
                                      arrowstyle='<->', mutation_scale=10,
                                      color='black', lw=1.0, zorder=3))
        axl.text(0.5 * (x0 + x1), y_ann + 0.18 * DEPTH, s, fontsize=13,
                 ha='center', va='bottom', zorder=3)

    # dynamic artists (updated as time sweeps)
    trace,  = axl.plot([], [], color='black', lw=1.6, zorder=3)
    dot,    = axl.plot([], [], 'o', color='black', ms=4, zorder=4)
    tcursor = axl.axvline(0.0, color='0.5', lw=0.9, ls='--', zorder=2)

    # ----------------------------------------------------- widgets
    # only one control: time. Its numeric value is hidden (readout=False).
    t_start = (0.0 if live else 1.0) if t is None else float(np.clip(t, 0.0, 1.0))
    s_t = W.FloatSlider(value=t_start * T_END, min=0.0, max=T_END, step=T_END / N_FRAMES,
                        description='time', readout=False,
                        continuous_update=True,
                        style={'description_width': 'initial'},
                        layout=W.Layout(width=_widgets.px(520, scale)))
    play = W.Play(value=0, min=0, max=N_FRAMES, step=1, interval=60)

    def _on_frame(change):
        s_t.value = T_END * change['new'] / N_FRAMES

    play.observe(_on_frame, names='value')

    # ----------------------------------------------------- update
    def redraw(_=None):
        tcur = s_t.value

        # planet position; drop it behind the disc during occultation
        xp, yp = _planet_xy(tcur)
        planet.center = (xp, yp)
        planet.set_zorder(4 if np.cos(_phase(tcur)) > 0.0 else 0.5)

        # light curve traced up to the current time
        ts = np.linspace(0.0, max(tcur, 1e-6), N_TRACE)
        trace.set_data(ts, _flux(ts))
        dot.set_data([tcur], [_flux(np.array([tcur]))[0]])
        tcursor.set_xdata([tcur, tcur])

        fig.canvas.draw_idle()

    s_t.observe(redraw, names='value')
    redraw()

    if not live:
        plt.show()
        return fig

    _box = W.VBox([fig.canvas,
                   W.HBox([play, s_t])])
    _widgets.LIVE_WIDGETS.append((fig, _box))
    return _box


@_widgets.notebook_style(12)
def aRs_figure(scale=1.0):
    """How a/R* is linked to the light curve, in two panels.

    The orbit sets how fast the planet moves (left); the chord it cuts across
    the star sets how long the transit lasts (right). Together they tie the
    scaled orbital distance a/R* to the period and the transit durations.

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
    from matplotlib.patches import Circle, Arc
    # ------------------------------------------------------------------ parameters
    k    = 0.10
    b    = 0.40
    a_Rs = 5.0
    Rp   = k
    l14  = np.sqrt((1 + k)**2 - b**2)
    l23  = np.sqrt((1 - k)**2 - b**2)

    # colours
    C_STAR, C_STAR_E = '#FFCC4D', '#7A5A00'
    C_PLANET = '#222222'
    C_ORBIT  = '0.6'
    C_V      = '#00796B'    # velocity (linking colour, both panels)
    C_L      = '#2E7D32'    # chord-length labels (legs of triangles)
    C_B      = '#0D47A1'    # impact parameter (vertical leg)
    C_HYP    = '#6A1B9A'    # hypotenuses (R*+/-Rp)
    C_ARC    = '#C62828'    # transit arc (both panels)

    # ------------------------------------------------------------------ helper
    def hspan(ax, x0, x1, y, label, color, gap=0.06, fs=12, above=False, zorder=3):
        """Draw a <-> arrow at y, with `label` hugging it (above or below) by `gap`."""
        ax.annotate('', xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle='<->', color=color, lw=1.4,
                                    mutation_scale=12), zorder=zorder)
        if above:
            ax.text(0.5 * (x0 + x1), y + gap, label, color=color, fontsize=fs,
                    ha='center', va='bottom', zorder=zorder)
        else:
            ax.text(0.5 * (x0 + x1), y - gap, label, color=color, fontsize=fs,
                    ha='center', va='top', zorder=zorder)

    def varrow(ax, p, vdir, length=2.1, label=None):
        """Draw a teal velocity arrow at position p, in unit direction vdir."""
        px, py = p
        vx, vy = vdir
        ax.annotate('', xy=(px + length * vx, py + length * vy), xytext=(px, py),
                    arrowprops=dict(arrowstyle='-|>', color=C_V, lw=2.2,
                                    mutation_scale=18), zorder=6)
        if label is not None:
            ax.text(px + (length + 0.15) * vx, py + (length + 0.15) * vy + 0.05,
                    label, color=C_V, fontsize=14, ha='left', va='center')

    # ------------------------------------------------------------------ layout
    fig = plt.figure(figsize=(10, 4.92))
    gs  = fig.add_gridspec(1, 2, width_ratios=[1.10, 1.00], wspace=0.05)
    ax_orb = fig.add_subplot(gs[0, 0])
    ax_p2  = fig.add_subplot(gs[0, 1])

    # =====================================================================
    # PANEL 1 -- the orbit (bird's-eye, to scale)
    # =====================================================================
    ax_orb.set_aspect('equal'); ax_orb.axis('off')
    ax_orb.set_xlim(-7.6, 7.6); ax_orb.set_ylim(-7.8, 7.4)

    ax_orb.add_patch(Circle((0, 0), a_Rs, fill=False, lw=1.3, color=C_ORBIT, zorder=1))
    ax_orb.add_patch(Circle((0, 0), 1.0, facecolor=C_STAR, edgecolor=C_STAR_E,
                            lw=1.3, zorder=3))
    ax_orb.text(0, 0, 'star', ha='center', va='center', fontsize=9, zorder=4)

    pc = (0.0, -a_Rs)
    ax_orb.add_patch(Circle(pc, 0.16, facecolor=C_PLANET, edgecolor='k',
                            lw=0.8, zorder=6))
    ax_orb.text(pc[0] - 0.30, pc[1] - 0.18, 'planet', ha='right', va='top', fontsize=9)

    # a (radius centre -> planet)
    ax_orb.plot([0, 0], [0, -a_Rs], color='black', lw=1.4, zorder=2)
    ax_orb.text(0.30, -a_Rs / 2, r'$a$', fontsize=16, ha='left', va='center')

    # line of sight
    ax_orb.plot([0, 0], [-a_Rs, -7.1], ls='--', color='0.4', lw=1.0, zorder=1)
    ax_orb.plot([0], [-7.1], marker='o', ms=12, mfc='white', mec='black', zorder=4)
    ax_orb.plot([0], [-7.1], marker='.', ms=4, color='black', zorder=5)
    ax_orb.text(0, -7.45, 'observer', ha='center', va='top', fontsize=9)

    # velocity vectors at four cardinal points; prograde (counter-clockwise from
    # above). Equal length & colour => constant speed at a glance.
    # South (current planet position): v points +x, labelled.
    varrow(ax_orb, ( 0.0, -a_Rs), ( 1, 0), label=r'$v=\dfrac{2\pi a}{P}$')
    varrow(ax_orb, ( a_Rs,  0.0), ( 0, 1))                            # east -> +y
    varrow(ax_orb, ( 0.0,  a_Rs), (-1, 0))                            # north -> -x
    varrow(ax_orb, (-a_Rs,  0.0), ( 0,-1))                            # west -> -y

    # direction-of-motion arrowhead on orbit (counter-clockwise / prograde)
    th = np.deg2rad(50)
    ax_orb.annotate('', xy=(a_Rs * np.cos(th + 0.05), a_Rs * np.sin(th + 0.05)),
                    xytext=(a_Rs * np.cos(th), a_Rs * np.sin(th)),
                    arrowprops=dict(arrowstyle='-|>', color=C_ORBIT, lw=1.3,
                                    mutation_scale=16), zorder=2)

    # transit arc highlight
    dth = np.rad2deg(np.arcsin((1 + k) / a_Rs))
    ax_orb.add_patch(Arc((0, 0), 2 * a_Rs, 2 * a_Rs, angle=0,
                         theta1=270 - dth, theta2=270 + dth,
                         color=C_ARC, lw=4.5, zorder=2))
    ax_orb.text(-1.05, -a_Rs + 0.50, 'transit arc', color=C_ARC, fontsize=10,
                ha='center', va='bottom')

    # =====================================================================
    # PANEL 2 -- SINGLE equal-aspect axes (disc + LC + arrows together)
    # =====================================================================
    ax_p2.set_aspect('equal'); ax_p2.axis('off')
    ax_p2.set_xlim(-1.95, 1.95)

    GAP_DA   = 0.10
    LBL_H    = 0.10
    GAP_LA   = 0.05
    GAP_AA   = 0.05
    GAP_LLC  = 0.16
    LC_DEPTH = 0.30
    GAP_DIPT = 0.08

    Y_DISC_TOP   =  1.15
    Y_DISC_BOT   = -1.00
    Y_2L23_LBL   = Y_DISC_BOT - GAP_DA
    Y_2L23_ARW   = Y_2L23_LBL - LBL_H - GAP_LA
    Y_2L14_ARW   = Y_2L23_ARW - GAP_AA
    Y_2L14_LBL   = Y_2L14_ARW - GAP_LA
    Y_2L14_BOT   = Y_2L14_LBL - LBL_H
    Y_LC_BASE    = Y_2L14_BOT - GAP_LLC
    Y_LC_DIP     = Y_LC_BASE - LC_DEPTH
    Y_T23_LBL    = Y_LC_DIP - GAP_DIPT
    Y_T23_ARW    = Y_T23_LBL - LBL_H - GAP_LA
    Y_T14_ARW    = Y_T23_ARW - GAP_AA
    Y_T14_LBL    = Y_T14_ARW - GAP_LA
    Y_T14_BOT    = Y_T14_LBL - LBL_H
    Y_BOTTOM     = Y_T14_BOT - 0.04
    ax_p2.set_ylim(Y_BOTTOM, Y_DISC_TOP)

    for xc in (l14, -l14):
        ax_p2.plot([xc, xc], [-b, Y_2L14_ARW], color='0.78', lw=0.7, zorder=1)
        ax_p2.plot([xc, xc], [Y_LC_BASE, Y_T14_ARW], color='0.78', lw=0.7, zorder=1)
    for xc in (l23, -l23):
        ax_p2.plot([xc, xc], [-b, Y_2L23_ARW], color='0.78', lw=0.7, zorder=1)
        ax_p2.plot([xc, xc], [Y_LC_DIP, Y_T23_ARW], color='0.78', lw=0.7, zorder=1)

    ax_p2.add_patch(Circle((0, 0), 1.0, facecolor=C_STAR, edgecolor=C_STAR_E,
                           lw=1.3, zorder=2))

    ax_p2.plot([-1.88, -l14], [-b, -b], color='0.40', lw=1.0, zorder=3)
    ax_p2.plot([l14, 1.88], [-b, -b], color='0.40', lw=1.0, zorder=3)
    ax_p2.plot([-l14, l14], [-b, -b], color=C_ARC, lw=3.5, zorder=3)
    ax_p2.text(0.0, -b - 0.18, 'transit arc', color=C_ARC, fontsize=10,
               ha='center', va='top', zorder=7)

    ax_p2.annotate('', xy=(0.62, -b), xytext=(0.18, -b),
                   arrowprops=dict(arrowstyle='-|>', color=C_V, lw=1.6,
                                   mutation_scale=14), zorder=7)
    ax_p2.text(0.40, -b + 0.05, r'$v$', color=C_V, fontsize=12, ha='center',
               va='bottom', zorder=7)

    for xc in (l14, l23, -l23, -l14):
        ax_p2.add_patch(Circle((xc, -b), Rp, facecolor='none', edgecolor='black',
                               lw=0.9, zorder=5))
    ax_p2.add_patch(Circle((0, -b), Rp, facecolor=C_PLANET, edgecolor='k',
                           lw=0.8, zorder=6))

    ax_p2.plot([0, 0], [0, -b], color=C_B, lw=2.2, zorder=6)
    ax_p2.text(-0.06, -0.5 * b, r'$b$', color=C_B, fontsize=13, ha='right',
               va='center', zorder=7)
    _sq = 0.07
    ax_p2.plot([_sq, _sq, 0.0], [-b, -b + _sq, -b + _sq], color='0.30', lw=0.9,
               zorder=6)
    ax_p2.plot([-_sq, -_sq, 0.0], [-b, -b + _sq, -b + _sq], color='0.30', lw=0.9,
               zorder=6)

    ax_p2.plot([0, l14], [0, -b], color=C_HYP, lw=2.0, zorder=5)
    _LBL_OFF = 0.20
    nlen_o = np.sqrt(b**2 + l14**2)
    nox, noy = b / nlen_o, l14 / nlen_o
    ax_p2.text(0.5 * l14 + _LBL_OFF * nox, -0.5 * b + _LBL_OFF * noy,
               r'$R_*\!+\!R_p$', color=C_HYP, fontsize=11, ha='center', va='center',
               zorder=7)

    ax_p2.plot([0, -l23], [0, -b], color=C_HYP, lw=2.0, zorder=5)
    nlen_i = np.sqrt(b**2 + l23**2)
    nix, niy = -b / nlen_i, l23 / nlen_i
    ax_p2.text(-0.5 * l23 + _LBL_OFF * nix, -0.5 * b + _LBL_OFF * niy,
               r'$R_*\!-\!R_p$', color=C_HYP, fontsize=11, ha='center', va='center',
               zorder=7)

    hspan(ax_p2, -l23, l23, Y_2L23_ARW, r'$2\ell_{23}$', C_L, above=True,  gap=GAP_LA)
    hspan(ax_p2, -l14, l14, Y_2L14_ARW, r'$2\ell_{14}$', C_L, above=False, gap=GAP_LA)

    ax_p2.plot([-1.88, -l14, -l23, l23, l14, 1.88],
               [Y_LC_BASE, Y_LC_BASE, Y_LC_DIP, Y_LC_DIP, Y_LC_BASE, Y_LC_BASE],
               color='black', lw=1.8, zorder=4)
    ax_p2.plot([-1.88, 1.88], [Y_LC_BASE, Y_LC_BASE], ls=':', color='0.6',
               lw=0.8, zorder=2)

    ax_p2.annotate('', xy=(0, Y_LC_BASE), xytext=(0, Y_LC_DIP),
                   arrowprops=dict(arrowstyle='<->', color='black', lw=1.2,
                                   mutation_scale=10))
    ax_p2.text(0.06, 0.5 * (Y_LC_BASE + Y_LC_DIP), r'$\Delta F$',
               fontsize=12, ha='left', va='center')

    hspan(ax_p2, -l23, l23, Y_T23_ARW, r'$t_{23}$', 'black', above=True,  gap=GAP_LA)
    hspan(ax_p2, -l14, l14, Y_T14_ARW, r'$t_{14}$', 'black', above=False, gap=GAP_LA)

    fig.text(0.27, 0.89, 'Panel 1 — the orbit',  ha='center', fontsize=12)
    fig.text(0.74, 0.89, 'Panel 2 — transit arc', ha='center', fontsize=12)
    fig.suptitle(r'Deriving $a/R_*$:  the orbit sets the speed, the chord sets the time',
                 fontsize=13, y=0.96)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.86, bottom=0.04)
    plt.show()
    return fig


@_widgets.notebook_style(11)
def interactive_phasefold(phase=None, show_dayside=True,
                          show_contact_points=True, show_stages=False,
                          interactive=None, scale=1.0):
    """Follow a planet round one whole orbit and watch the light curve it makes.

    The light curve is wrapped into the orbit's own projected shape and joined
    to the planet by a line, so each point of the curve sits beneath the
    planet that made it. With the day side shown, the planet's own light adds
    a gradual rise and fall over the orbit and a secondary eclipse when the
    planet passes behind the star. The two dotted ovals mark the light of the
    star alone and of the star plus the planet's full day side, so the gap
    between them is the depth of the secondary eclipse. Shapes are schematic
    and the changes in brightness are exaggerated.

    Parameters
    ----------
    phase : float, optional
        Orbital phase, from 0 (mid-transit) round to 1. By default the widget
        starts at 0 and a still shows 1, so the whole orbit is drawn.
    show_dayside, show_contact_points, show_stages : bool
        Starting state of the three checkboxes. Stages draw the planet at
        fixed points of its orbit, each appearing once the planet has passed.
    interactive : bool or None
        ``None`` shows the widget in a notebook and draws a still anywhere
        else; ``False`` always draws the still.
    scale : float
        How large to draw it, relative to the size it was designed at (1).
        Text, lines and markers all scale together, so the layout stays
        the same.

    Returns
    -------
    widget or matplotlib.figure.Figure
        The widget when live, otherwise the still.
    """
    from matplotlib.patches import Polygon
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    live = _widgets.use_widgets(interactive)
    W = _widgets.controls(live)
    if live:
        _widgets.close_live_widgets()        # close any open widget (any kind)
        _widgets.ensure_widget_backend('interactive_phasefold()')
        _widgets.enable_colab_widgets()

    # ----------------------------------------------------- fixed parameters
    A_RS = 3.2          # a/R* : orbit half-width (matches interactive_period)
    B    = 0.40         # impact parameter = projected orbit half-height (the tilt)
    RP   = 0.15         # planet radius -- enlarged (schematic) so the day/night
                        #   phases read; also sets the transit notch width
    # light-curve ribbon placement (same axes, below the orbit). The oval is
    # FLIPPED relative to the orbit: transit (cos>0) sits at the BOTTOM so its
    # deep dip has room beneath it; secondary (cos<0) sits at the TOP. Vertical
    # position splits into a geometric oval (B_GEO, shared by both reference
    # ovals = the wrapped orbit shape) plus the planet's flux (A_FLUX, the gap
    # between the two ovals = the secondary-eclipse depth).
    Y_LC      = -2.40   # ribbon centre (star-only oval)
    B_GEO     = 0.40    # geometric oval half-height (front/back separation)
    A_FLUX    = 0.30    # planet dayside flux = oval gap = secondary depth
    TR_DEPTH  = 0.72    # drawn transit depth (exaggerated; starlight blocked)
    TR_SCALE  = TR_DEPTH / RP**2
    SEC_SCALE = A_FLUX  / RP**2       # secondary floor lands on the lower oval
    N_STAGES  = 8       # Winn-style phase stages (the far-side 'full' one sits
                        #   behind the star, so 7 are visible)

    N_FRAMES = 360

    NIGHT_FC = '#3a3f47'
    DAY_FC   = '#FFE8A3'
    OVAL_LO  = '0.55'        # star-only reference oval
    OVAL_HI  = '#B8860B'     # star + full-dayside reference oval

    # ----------------------------------------------------- geometry helpers
    def _orbit_xy(phi):
        # sky-plane projection (R* units); phi = 0 at transit. y is flipped so the
        # near (transit) point is at the BOTTOM of the star, the far point on top.
        return A_RS * np.sin(phi), -B * np.cos(phi)

    def _sep(phi):
        x, y = _orbit_xy(phi)
        return np.sqrt(x * x + y * y)

    def _oval(phi, kind='lo'):
        # reference ovals: 'lo' = star only, 'hi' = star + full dayside.
        base = Y_LC - B_GEO * np.cos(phi)
        return base + (A_FLUX if kind == 'hi' else 0.0)

    def _lc_y(phi, dayside=True):
        # the phase curve. Geometric oval + planet phase lift, then notch DOWN at
        # transit (blocks starlight) and at secondary (hides the full dayside).
        phi = np.asarray(phi, dtype=float)
        c = np.cos(phi)
        y = Y_LC - B_GEO * c
        if dayside:
            y = y + A_FLUX * (1.0 - c) / 2.0                 # phase variation
        deficit = 1.0 - _uniform_flux(_sep(phi), RP)         # 0 .. RP^2
        y = y - np.where(c > 0.0, deficit * TR_SCALE, 0.0)   # transit (always)
        if dayside:
            y = y - np.where(c < 0.0, deficit * SEC_SCALE, 0.0)   # secondary
        return y

    def _phase_polygon(cx, cy, r, mterm, n=44):
        # lit-region boundary of a sphere at centre (cx, cy). mterm = cos(phi)
        # is the terminator bow: lit fraction = (1 - mterm)/2, so mterm = +1 at
        # transit (new, dark) and -1 at the far side (full). The bright limb
        # faces the star; the terminator is a half-ellipse bowed by mterm.
        nrm = np.hypot(cx, cy) or 1.0
        sx, sy = -cx / nrm, -cy / nrm           # unit vector planet -> star
        tx, ty = -sy, sx                        # perpendicular
        psi = np.linspace(-np.pi / 2, np.pi / 2, n)
        cl, sl = np.cos(psi), np.sin(psi)
        limb = np.column_stack([cx + r * (cl * sx + sl * tx),
                                cy + r * (cl * sy + sl * ty)])
        cl2, sl2 = cl[::-1], sl[::-1]
        term = np.column_stack([cx + r * (mterm * cl2 * sx + sl2 * tx),
                                cy + r * (mterm * cl2 * sy + sl2 * ty)])
        return np.vstack([limb, term])

    # contact x-positions (near arc), where projected separation = 1 +/- RP.
    def _contact(sign):
        val = ((1.0 + sign * RP) ** 2 - B ** 2) / (A_RS ** 2 - B ** 2)
        if val < 0.0:
            return np.nan, np.nan
        s = np.sqrt(val)
        return A_RS * s, -B * np.sqrt(max(0.0, 1.0 - s * s))   # near arc (bottom)
    x14, y14 = _contact(+1)
    x23, y23 = _contact(-1)

    # ----------------------------------------------------- figure
    if live:
        plt.ioff()
    XLIM_L, XLIM_R = -3.95, 3.70
    YTOP, YBOT = 1.2, -4.50
    fig, ax = plt.subplots(figsize=(8.6, 8.6 * (YTOP - YBOT) / (XLIM_R - XLIM_L)))
    fig.canvas.header_visible = False
    fig.canvas.toolbar_visible = False
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_xlim(XLIM_L, XLIM_R)
    ax.set_ylim(YBOT, YTOP)
    ax.set_autoscale_on(False)

    _phg = np.linspace(0.0, 2.0 * np.pi, 400)
    _xr = A_RS * np.sin(_phg)
    _bright = (1.0 - np.cos(_phg)) / 2.0

    # ===================== flux / time axes (Winn-style) =====================
    # The TIME axis is a curved arrow tracking the oval's lower (front) arc,
    # offset below the curve -- it follows the orbit/light-curve shape (same x,
    # same y up to a constant offset) rather than being a straight line. The FLUX
    # axis is vertical at the curve's extreme-left point, so it intersects the
    # curve there and meets the time arc at the lower-left.
    AXC = '0.3'
    OFFSET_T = 1.30                            # time arc drop below the oval
    x_left   = -A_RS                           # extreme-left x of orbit & curve
    y_corner = Y_LC - OFFSET_T                  # time-arc left end (cos = 0 there)
    _pha = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 120)     # front (bottom) arc
    ax.plot(A_RS * np.sin(_pha), Y_LC - B_GEO * np.cos(_pha) - OFFSET_T,
            color=AXC, lw=1.3, zorder=2)
    _e0, _e1 = 0.5 * np.pi - 0.16, 0.5 * np.pi             # arrowhead at right end
    ax.annotate('', xy=(A_RS * np.sin(_e1), Y_LC - B_GEO * np.cos(_e1) - OFFSET_T),
                xytext=(A_RS * np.sin(_e0), Y_LC - B_GEO * np.cos(_e0) - OFFSET_T),
                arrowprops=dict(arrowstyle='-|>', color=AXC, lw=1.3,
                                mutation_scale=13), zorder=2)
    ax.text(0.0, Y_LC - B_GEO - OFFSET_T - 0.16, 'time', ha='center', va='top',
            color=AXC, fontsize=10)
    ax.annotate('', xy=(x_left, -1.55), xytext=(x_left, y_corner),
                arrowprops=dict(arrowstyle='-|>', color=AXC, lw=1.3,
                                mutation_scale=13), zorder=2)
    ax.text(x_left - 0.22, -2.55, 'flux', rotation=90, ha='center', va='center',
            color=AXC, fontsize=10)

    # ===================== ORBIT (top) =======================================
    # far arc (cos<0, top) dotted BEHIND the star; near arc (cos>0, bottom) solid
    # IN FRONT of the star -- it is the transit path.
    _thf = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 200)
    _thb = np.linspace(0.5 * np.pi, 1.5 * np.pi, 200)
    ax.plot(A_RS * np.sin(_thb), -B * np.cos(_thb), ls=':', color='0.6', lw=0.9,
            zorder=1)                                            # behind the star
    ax.add_patch(Circle((0, 0), 1.0, facecolor=plt.cm.copper(0.85),
                        edgecolor='black', lw=1.2, zorder=3))
    ax.plot(A_RS * np.sin(_thf), -B * np.cos(_thf), ls='-', color='0.6', lw=0.9,
            zorder=3.3)                                          # in front (transit)
    # impact-parameter marker: b R* = a cos i (centre -> near-arc transit point)
    ax.annotate('', xy=(0.0, -B), xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle='->', color='0.25', lw=1.1), zorder=3.4)
    ax.text(0.10, -0.5 * B, r'$b\,R_*\!=\!a\cos i$', color='0.25', fontsize=9,
            ha='left', va='center', zorder=3.4)
    # direction-of-motion arrowhead on the far (top) arc, pointing the way the
    # planet travels (increasing phase = the time-axis direction)
    ax.annotate('', xy=_orbit_xy(np.pi - 0.51), xytext=_orbit_xy(np.pi - 0.55),
                arrowprops=dict(arrowstyle='-|>', color='0.6', lw=1.2,
                                mutation_scale=15), zorder=1)

    # contact-point outlines + numbers (toggle via checkbox)
    _cxy = [(-x14, y14), (-x23, y23), (x23, y23), (x14, y14)]
    contact_outlines, contact_nums = [], []
    for i, (cx, cy) in enumerate(_cxy):
        oc = Circle((cx, cy), RP, facecolor='none', edgecolor='black', lw=1.0,
                    ls=(0, (3, 2)), zorder=3.6)
        ax.add_patch(oc)
        contact_outlines.append(oc)
        contact_nums.append(ax.text(cx, cy - RP - 0.10, str(i + 1), fontsize=9,
                                    ha='center', va='top', zorder=3.7))

    # Winn-style phase 'stages': the planet drawn at fixed phases, each revealed
    # once the live planet has passed it. Static artists, toggled in redraw.
    stage_artists = []
    for k in range(1, N_STAGES + 1):
        sp = 2.0 * np.pi * k / N_STAGES
        sx_, sy_ = _orbit_xy(sp)
        zz = 4.0 if np.cos(sp) > 0.0 else 2.0
        sn = Circle((sx_, sy_), RP, facecolor=NIGHT_FC, edgecolor='none',
                    zorder=zz, visible=False)
        sd = Polygon(_phase_polygon(sx_, sy_, RP, np.cos(sp)), closed=True,
                     facecolor=DAY_FC, edgecolor='none', zorder=zz + 0.1,
                     visible=False)
        so = Circle((sx_, sy_), RP, facecolor='none', edgecolor='black', lw=0.8,
                    zorder=zz + 0.2, visible=False)
        ax.add_patch(sn); ax.add_patch(sd); ax.add_patch(so)
        stage_artists.append((sp, sn, sd, so))

    # live planet: dark night disc + lit day polygon + outline (zorder flips f/back)
    night = Circle((0.0, -B), RP, facecolor=NIGHT_FC, edgecolor='none', zorder=4)
    ax.add_patch(night)
    day = Polygon(_phase_polygon(0.0, -B, RP, 1.0), closed=True,
                  facecolor=DAY_FC, edgecolor='none', zorder=4.1)
    ax.add_patch(day)
    outline = Circle((0.0, -B), RP, facecolor='none', edgecolor='black', lw=1.0,
                     zorder=4.2)
    ax.add_patch(outline)

    # ===================== LIGHT-CURVE RIBBON (below) ========================
    # two dotted reference ovals: star only (lower) and star + full dayside (upper)
    lo_oval, = ax.plot(_xr, _oval(_phg, 'lo'), ls=':', color=OVAL_LO, lw=1.0,
                       zorder=1.6)
    hi_oval, = ax.plot(_xr, _oval(_phg, 'hi'), ls=':', color=OVAL_HI, lw=1.2,
                       zorder=1.6)
    # the phase curve itself: y dips at the eclipses, colour encodes brightness
    # (phase variation). Segments/colours rebuilt each frame (dayside flips the
    # shape and shading); alpha reveals it up to the current phase.
    ribbon = LineCollection([], lw=4.0, zorder=2)
    ax.add_collection(ribbon)
    dot, = ax.plot([0.0], [_lc_y(0.0)], 'o', color='black', ms=5, zorder=5)
    drop, = ax.plot([0.0, 0.0], [-B, _lc_y(0.0)], ls='--', color='0.55', lw=0.9,
                    zorder=1.5)

    # legend identifying the curves (hidden with the ovals when dayside is off)
    legend = ax.legend(
        handles=[Line2D([0], [0], color=OVAL_HI, ls=':', lw=1.3),
                 Line2D([0], [0], color=plt.cm.copper(0.6), lw=3),
                 Line2D([0], [0], color=OVAL_LO, ls=':', lw=1.3)],
        labels=['star + full dayside', 'flux: star + planet', 'star only'],
        loc='upper left', bbox_to_anchor=(-2.95, -1.05),
        bbox_transform=ax.transData, fontsize=7.5, framealpha=0.9,
        handlelength=1.8, borderpad=0.5, labelspacing=0.35)
    legend.set_zorder(6)

    # 'secondary eclipse' label by the far-side notch (top of ribbon)
    sec_lbl = ax.text(0.0, _oval(np.pi, 'hi') + 0.10, 'secondary\neclipse',
                      fontsize=8.5, ha='center', va='bottom', color='0.2',
                      zorder=4)
    _phase_lbls = (lo_oval, hi_oval, sec_lbl)

    # --- transit annotations: dF, t_F (=t23), t_T (=t14); always shown --------
    y_tr_base = Y_LC - B_GEO                        # lower oval bottom (transit)
    y_dip0 = float(_lc_y(0.0))
    ax.annotate('', xy=(0.0, y_tr_base), xytext=(0.0, y_dip0),
                arrowprops=dict(arrowstyle='<->', color='black', lw=1.0,
                                mutation_scale=9), zorder=4)
    ax.text(0.10, 0.5 * (y_tr_base + y_dip0), r'$\Delta F$', fontsize=12,
            ha='left', va='center', zorder=4)
    y_tF = y_dip0 - 0.16
    y_tT = y_tF - 0.24
    ax.annotate('', xy=(x23, y_tF), xytext=(-x23, y_tF),
                arrowprops=dict(arrowstyle='<->', color='black', lw=1.0,
                                mutation_scale=9), zorder=4)
    ax.text(0.0, y_tF - 0.03, r'$t_F$', fontsize=12, ha='center', va='top',
            zorder=4)
    ax.annotate('', xy=(x14, y_tT), xytext=(-x14, y_tT),
                arrowprops=dict(arrowstyle='<->', color='black', lw=1.0,
                                mutation_scale=9), zorder=4)
    ax.text(0.0, y_tT - 0.03, r'$t_T$', fontsize=12, ha='center', va='top',
            zorder=4)

    # ----------------------------------------------------- widgets
    _sty = {'description_width': 'initial'}
    ph0 = (0.0 if live else 1.0) if phase is None else float(np.clip(phase, 0.0, 1.0))
    s_phase = W.FloatSlider(value=ph0, min=0.0, max=1.0, step=1.0 / N_FRAMES,
                            description='orbital phase', readout_format='.2f',
                            continuous_update=True, style=_sty,
                            layout=W.Layout(width=_widgets.px(520, scale)))
    chk_day = W.Checkbox(value=show_dayside, description='Show dayside', indent=False,
                         style=_sty)
    chk = W.Checkbox(value=show_contact_points, description='Show contact points', indent=False,
                     style=_sty)
    chk_stages = W.Checkbox(value=show_stages, description='Show stages', indent=False,
                            style=_sty)
    play = W.Play(value=0, min=0, max=N_FRAMES, step=1, interval=40)

    def _on_frame(change):
        s_phase.value = change['new'] / N_FRAMES

    play.observe(_on_frame, names='value')

    # ----------------------------------------------------- update
    def redraw(_=None):
        ph = 2.0 * np.pi * s_phase.value
        dayside = chk_day.value
        x, y = _orbit_xy(ph)
        c = np.cos(ph)
        z = 4.0 if c > 0.0 else 2.0           # near side over star, far side under

        night.set_center((x, y)); night.set_zorder(z)
        outline.set_center((x, y)); outline.set_zorder(z + 0.2)
        day.set_visible(dayside)
        if dayside:
            day.set_xy(_phase_polygon(x, y, RP, c)); day.set_zorder(z + 0.1)

        # rebuild the ribbon (shape + shading depend on dayside)
        yr = _lc_y(_phg, dayside)
        pts = np.column_stack([_xr, yr]).reshape(-1, 1, 2)
        ribbon.set_segments(np.concatenate([pts[:-1], pts[1:]], axis=1))
        if dayside:
            rgba = plt.cm.copper(_bright)
        else:
            rgba = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (_phg.size, 1))
        rgba[:, 3] = np.where(_phg <= ph, 1.0, 0.16)
        ribbon.set_color(rgba[:-1])

        yl = float(_lc_y(ph, dayside))
        drop.set_data([x, x], [y, yl])
        dot.set_data([x], [yl])

        for a in _phase_lbls:
            a.set_visible(dayside)
        legend.set_visible(dayside)

        for oc, nm in zip(contact_outlines, contact_nums):
            oc.set_visible(chk.value)
            nm.set_visible(chk.value)

        # stages: shown once the planet has passed them; daysides hidden if off
        for sp, sn, sd, so in stage_artists:
            vis = chk_stages.value and (ph >= sp)
            sn.set_visible(vis)
            so.set_visible(vis)
            sd.set_visible(vis and dayside)

        fig.canvas.draw_idle()

    for w in (s_phase, chk_day, chk, chk_stages):
        w.observe(redraw, names='value')
    redraw()

    if not live:
        plt.show()
        return fig

    _box = W.VBox([W.HBox([chk_day, chk, chk_stages]),
                   fig.canvas,
                   W.HBox([play, s_phase])])
    _widgets.LIVE_WIDGETS.append((fig, _box))
    return _box
