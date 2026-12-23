"""Vertical movie frames for phones (Instagram stories, reels and posts): 1080 x 1800 (3:5), sepia background.
From the top: a title and a subtitle; a key to the field-line colours and, in a row under it, the colour scale
of the density change; the 3D view of plot_fieldlines.py (the field lines over the plane z = 0 coloured by the
density change), with "solar corona" and the time in the plane's top left corner, its "simulation plane"
label in the top right and "solar surface" on the bottom boundary (with --plane-psi-from, the contours of psi
on the plane too, coloured like the field lines; with --stage-times, the stage of the eruption, STAGES, lying in
the plane above its box); the magnetic energy over the run, drawn up to the frame's time, with the footpoint
shearing and the resistive phase marked; the credits. The texts are set after the imports. Each frame is drawn
at --supersample times its size and scaled down.

    python3 plot_reel.py <frame records> --series records_all.txt --energies energies.csv --outdir reel
    (the final movie: ... --plane-psi-from 0 --stage-times 1086.76 1190.97)

E_B = integral of (Bx^2 + By^2 + Bz^2)/2 over the simulation plane (per unit length in z; x >= 0, which
does not change the ratio), shown over E_B(0), from every record listed in the --series file (in time
order, starting at t = 0). It is computed once and kept in the --energies file; an existing file is read.
The resistive phase starts at --phase-start (the shear has stopped and the resistivity is switched on).
The other options are plot_fieldlines.py's; the defaults are the movie's (window |x| <= 8, |z| <= 11,
y <= 20, density change above +10% on a log scale up to 30x).
"""
import io
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from mpl_toolkits.mplot3d import art3d
from PIL import Image

import plot_fieldlines as pf

iBZ, iBX, iBY = 5, 7, 8

# Sepia background with its own darker tones for the resistive-phase shade and the grid; a black curve;
# text inks.
SEPIA, SHADE, GRID = "#f4ecd8", "#e6d8b8", "#e0d2b0"
CURVE, TEXT, TEXT2, RULE = "#000000", "#191919", "#5f5444", "#000000"

TITLE = "Birth of a coronal mass ejection"
STAGES = ("Undergoing footpoint shearing", "Resistivity on and reconnection begins", "Plasmoid ejected")
CBAR_LABEL = r"Mass density   $(\rho - \rho_0)/\rho_0$:"
CREDITS = ("Numerical simulation and algorithm based on Choe & Lee (1996)", "Tyler E. Bagwell")
SUBTITLE = ("Numerical magnetohydrodynamic simulation of sheared magnetic arcades;\n"
            r"field lines rooted on $z = 0$ at $t = 0$, shown before and after reconnection.")


def magnetic_energy(path):
    # (step, t, E_B) of a record.
    xx, yy, s, meta = pf.load_state(path)
    EB = np.trapz(np.trapz(0.5*(s[:,:,iBX]**2 + s[:,:,iBY]**2 + s[:,:,iBZ]**2), yy, axis=1), xx)
    return meta["nstep"], meta["timeSIM"], EB


def load_energies(args):
    if not os.path.exists(args.energies):
        if not args.series:
            raise SystemExit("%s does not exist: give --series to compute it" % args.energies)
        rows = [magnetic_energy(p) for p in open(args.series).read().split()]
        np.savetxt(args.energies, rows, delimiter=",", header="step,t,E_B", comments="", fmt=["%d", "%.6f", "%.10e"])
        print("magnetic energy of %d records -> %s" % (len(rows), args.energies))
    return np.genfromtxt(args.energies, delimiter=",", names=True)


def draw_energy(ax, E, t, args):
    tE, tmax, t0 = E["t"], E["t"][-1], args.phase_start
    eB = E["E_B"]/E["E_B"][0]
    now = tE <= t + 1e-6

    ax.set_facecolor(SEPIA)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)

    ax.axvspan(t0, tmax, color=SHADE, lw=0, zorder=0)
    ax.axvline(t0, color=TEXT2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.plot(tE[now], eB[now], color=CURVE, lw=1.8, zorder=3, solid_capstyle="round")
    ax.plot(tE[now][-1:], eB[now][-1:], "o", color=CURVE, ms=8, mec=SEPIA, mew=1.5, zorder=4, clip_on=False)
    ax.set_xlim(0, tmax)
    ax.set_ylim(0.6, 4.7)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_xticks([0, 400, 800, 1200])
    ax.set_xlabel(r"time   $t/t_0$", color=TEXT, fontsize=13)
    ax.text(0.015, 1.06, r"Magnetic energy   $E_B\,/\,E_B(0)$", transform=ax.transAxes, ha="left", va="top",
            color=TEXT, fontsize=15, zorder=5)
    ax.text(0.5*t0, 0.85, "footpoint shearing", ha="center", va="bottom", color=TEXT2, fontsize=13)
    ax.text(0.5*(t0 + tmax), 0.85, "resistive\nphase", ha="center", va="bottom", color=TEXT2, fontsize=13,
            linespacing=1.0)


def flat_text(ax, s, x, y, size, zdir, top=True, right=False, center=False, **kw):
    # s lying flat in a plane of the 3D box, seen in perspective: zdir "y" is the plane z = 0 (x and the
    # height y), zdir "z" the bottom boundary y = 0 (x and z). Its left (or right, or middle) at x, its top (or
    # bottom) at y; letters size high, in units of length. Returns its height.
    path = TextPath((0, 0), s, size=size)
    ext = path.get_extents()
    left = ext.x1 if right else 0.5*(ext.x0 + ext.x1) if center else ext.x0
    path = Affine2D().translate(x - left, (y - ext.y1) if top else (y - ext.y0)).transform_path(path)
    patch = PathPatch(path, edgecolor="none", **kw)
    ax.add_patch(patch)
    art3d.pathpatch_2d_to_3d(patch, z=0., zdir=zdir)
    return ext.height


def round_colorbar(cax, rect, size):
    # Round ends on the colorbar in cax (rect: its position in figure fractions; size: the figure in pixels):
    # its colours clipped to a stadium shape, outlined. Drawn in units of the bar's height in both directions.
    aspect = rect[2]*size[0]/(rect[3]*size[1])
    units = Affine2D().scale(1./aspect, 1.) + cax.transAxes
    stadium = lambda **kw: FancyBboxPatch((0., 0.), aspect, 1., boxstyle="round,pad=0,rounding_size=0.5",
                                          transform=units, **kw)
    clip = stadium(facecolor="none", edgecolor="none")
    cax.add_patch(clip)
    for art in cax.collections + cax.images:
        art.set_clip_path(clip)
    cax.spines["outline"].set_visible(False)
    cax.add_patch(stadium(facecolor="none", edgecolor=TEXT, lw=0.8, zorder=5, clip_on=False))


def plane_psi_contours(ax3, d, args):
    # The contours of psi (the field lines in the plane) drawn on the plane z = 0 of the 3D view, coloured like
    # the field lines (blue reconnected, purple the flux rope, black the rest), as in plot_fieldlines.py's 2D
    # panel; x < 0 by symmetry, cut at the window.
    psi = d.state[:,:,4]
    lo = np.interp(args.psi_span, d.xx, psi[:,0])
    color = {"line": "k", "recon": args.recon_color or "k", "rope": args.rope_color}
    for level in np.linspace(lo, psi[0,0], args.plane_psi_levels + 2)[1:-1]:
        for line in d.tracer.contours.lines(level):
            kind = d.tracer.classify(line, level, d.shear, args.recon_tol, d.X_nulls, d.band)
            for sx in (1., -1.):
                x, y = sx*line[:,0], line[:,1]
                out = (np.abs(x) > d.xlim) | (y > d.ylim)
                ax3.plot(np.where(out, np.nan, x), np.zeros_like(x), np.where(out, np.nan, y), color=color[kind],
                         lw=args.plane_psi_lw, alpha=0.75, zorder=2.8)


def plot_frame(path, args, E):
    d = pf.frame_data(path, args)
    t = d.meta["timeSIM"]
    W, H = args.size
    fig = plt.figure(figsize=(W/args.dpi, H/args.dpi), facecolor=SEPIA)

    # Top: the 3D view, its colorbar under it.
    ax3 = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d", computed_zorder=False)
    ax3.set_facecolor(SEPIA)
    # The colour scale in a row under the key, like it: its heading, then the bar (tick values under it).
    x0 = args.margin
    head = fig.text(x0, args.cbar_y, CBAR_LABEL, ha="left", va="center", color=TEXT, fontsize=12.5)
    left = head.get_window_extent(fig.canvas.get_renderer()).x1/fig.bbox.width + 0.025
    rect = [left, args.cbar_y - 0.5*args.cbar_height, args.cbar_end - left, args.cbar_height]
    cax = fig.add_axes(rect)
    label, args.domain_label = args.domain_label, ""      # drawn here, with the time under it
    pf.draw_density_3d(fig, ax3, cax, d, args, orientation="horizontal", label=" ")
    args.domain_label = label
    cax.set_xlabel("")
    cax.tick_params(labelsize=11.5, length=3, pad=3)
    round_colorbar(cax, rect, args.size)
    xlim, ylim, zlim = d.box
    # In the plane z = 0: top left "solar corona" and the time under it (over the density and the field
    # lines: the rising flux rope passes under them); top right the plane's label.
    small, big, name = 0.03*ylim, 0.042*ylim, 0.055*ylim   # the label, the time, "solar corona" / "solar surface"
    pad = 0.4*small
    top = ylim - pad - flat_text(ax3, "solar corona", -xlim + pad, ylim - pad, name, "y", facecolor="0.3", zorder=4.2)
    flat_text(ax3, r"$t/t_0 = %.0f$" % t, -xlim + pad, top - 0.4*name, big, "y", facecolor="0.3", zorder=4.2)
    flat_text(ax3, label, xlim - pad, ylim - pad, small, "y", right=True, facecolor="0.3", zorder=3.1)
    # On the bottom boundary, in its front left corner (the viewer's side of z = 0): "solar surface".
    front = np.sign(np.sin(np.radians(args.azim))) or 1.0
    size = name
    if front < 0:
        bottom = -zlim + 0.5*size
        bottom += flat_text(ax3, "surface", -xlim + 0.5*size, bottom, size, "z", top=False, facecolor="0.3", zorder=1.0) + 0.45*size
        flat_text(ax3, "solar", -xlim + 0.5*size, bottom, size, "z", top=False, facecolor="0.3", zorder=1.0)
    if args.plane_psi_from is not None and t >= args.plane_psi_from - 0.01:
        plane_psi_contours(ax3, d, args)
    if args.stage_times:
        # The stage of the eruption, lying in the plane z = 0 just above the plane's box (like its labels), centred:
        # STAGES[k] from the k-th of --stage-times on.
        k = sum(t >= ts - 0.01 for ts in args.stage_times)
        widest = max(TextPath((0, 0), stage, size=1.).get_extents().width for stage in STAGES)
        size = min(0.065*ylim, 2.5*xlim/widest)          # one size for all; the longest a little wider than the plane
        flat_text(ax3, STAGES[k], 0., ylim + 0.35*name, size, "y", top=False, center=True, facecolor=TEXT, zorder=4.7,
                  path_effects=[patheffects.withStroke(linewidth=4, foreground=SEPIA)])     # clear of the rope lines
    pf.place_3d(fig, ax3, args.box3d)

    # Title, subtitle and the key to the field-line colours, left aligned; the credits at the bottom.
    fig.text(x0, args.title_y, TITLE, ha="left", va="center", color=TEXT, fontsize=23, fontweight="semibold")
    fig.text(x0, args.subtitle_y, SUBTITLE, ha="left", va="top", color=TEXT2, fontsize=12.5, linespacing=1.35)
    key = [("k", "not reconnected"), (args.recon_color, "reconnected"), (args.rope_color, "flux rope")]
    head = fig.text(x0, args.key_y, "Magnetic field lines:", ha="left", va="center", color=TEXT, fontsize=12.5)
    right = head.get_window_extent(fig.canvas.get_renderer()).x1/fig.bbox.width
    fig.legend([Line2D([], [], color=c, lw=2.2) for c, _ in key], [k for _, k in key], loc="center left",
               bbox_to_anchor=(right + 0.02, args.key_y), ncol=3, frameon=False, fontsize=11.5, handlelength=1.3,
               handletextpad=0.5, columnspacing=1.1, labelcolor=TEXT, borderpad=0., borderaxespad=0.)
    # Thin rules from the left margin to a third of the width: under the subtitle, above the credits.
    for y in args.rules_y:
        fig.add_artist(Line2D([x0, args.rule_end], [y, y], transform=fig.transFigure, color=RULE, lw=1.0))
    fig.text(x0, args.credits_y + 0.0155, CREDITS[0], ha="left", va="bottom", color=TEXT2, fontsize=10.5)
    fig.text(x0, args.credits_y, CREDITS[1], ha="left", va="bottom", color=TEXT2, fontsize=10.5)

    # Bottom: the magnetic energy.
    draw_energy(fig.add_axes(args.energy_rect), E, t, args)

    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, os.path.basename(path) + ".png")
    if args.supersample > 1:                # drawn larger, then scaled down: smoother edges, lines and text
        buf = io.BytesIO()
        fig.savefig(buf, dpi=args.dpi*args.supersample, facecolor=SEPIA, format="png")
        Image.open(buf).convert("RGB").resize((W, H), Image.LANCZOS).save(out)
    else:
        fig.savefig(out, dpi=args.dpi, facecolor=SEPIA)
    plt.close(fig)
    print("%s -> %s   (t = %.2f)" % (os.path.basename(path), out, t))


def main():
    ap = pf.build_parser()
    ap.description = __doc__
    ap.set_defaults(xmax=8., zmax=11., ymax=20., drho_max=30., rho_scale="log", rho_sign="positive", rho_margin=0.1,
                    lw=1.6, dpi=150)
    ap.add_argument("--series", help="file listing every record for the energy curve, in time order from t = 0")
    ap.add_argument("--energies", default="reel_energies.csv",
                    help="the magnetic energy of the --series records (written if missing) (default: %(default)s)")
    ap.add_argument("--phase-start", type=float, default=1080.,
                    help="start of the resistive phase: the shear has stopped, the resistivity is on (default: %(default)s)")
    ap.add_argument("--size", type=int, nargs=2, default=[1080, 1800], help="frame size in pixels (default: %(default)s)")
    ap.add_argument("--supersample", type=int, default=2,
                    help="draw at this many times the size, then scale down to --size (default: %(default)s)")
    # Layout, in figure fractions (left, bottom, right, top for the 3D box; left, bottom, width, height else).
    ap.add_argument("--box3d", type=float, nargs=4, default=[0.0, 0.286, 1.0, 0.822])
    ap.add_argument("--cbar-y", type=float, default=0.842, help="height of the colour scale's row")
    ap.add_argument("--cbar-height", type=float, default=0.011, help="height of the colour bar")
    ap.add_argument("--cbar-end", type=float, default=0.905, help="right end of the colour bar")
    ap.add_argument("--energy-rect", type=float, nargs=4, default=[0.14, 0.108, 0.78, 0.0972])
    ap.add_argument("--margin", type=float, default=0.055, help="left edge of the titles, key and credits")
    ap.add_argument("--plane-psi-from", type=float,
                    help="from this time on, draw the contours of psi on the plane z = 0 (default: never)")
    ap.add_argument("--stage-times", type=float, nargs="+",
                    help="the times from which the stage label (above the plane) says, in turn, the 2nd, 3rd, ... of "
                         "STAGES (before them: the 1st) (default: no label)")
    ap.add_argument("--plane-psi-levels", type=int, default=20, help="number of those contours (default: %(default)s)")
    ap.add_argument("--plane-psi-lw", type=float, default=0.7, help="their width (default: %(default)s)")
    ap.add_argument("--title-y", type=float, default=0.955)
    ap.add_argument("--subtitle-y", type=float, default=0.938)
    ap.add_argument("--key-y", type=float, default=0.874, help="height of the key's row")
    ap.add_argument("--rules-y", type=float, nargs="*", default=[0.8925, 0.0605], help="heights of the thin rules")
    ap.add_argument("--rule-end", type=float, default=0.33, help="right end of the thin rules")
    ap.add_argument("--credits-y", type=float, default=0.02)
    args = ap.parse_args()
    if args.stage_times and len(args.stage_times) != len(STAGES) - 1:
        ap.error("--stage-times needs %d times, one for each stage after the first" % (len(STAGES) - 1))
    if not args.outdir:
        ap.error("--outdir is required")
    plt.rcParams["font.size"] = 13
    E = load_energies(args)
    for path in args.records:
        plot_frame(path, args, E)


if __name__ == "__main__":
    main()
