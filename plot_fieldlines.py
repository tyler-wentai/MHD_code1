"""Snapshot of a recorded state of MHD_codeV1.14: the sheared magnetic field lines in 3D, over
the x-y plane at z = 0 coloured by the change of the mass density (left) and of the current
density (right) since a reference record (by default the run's step-1 record, <run>_n1).

    python plot_fieldlines.py V1.14_n30001                     # writes V1.14_n30001.png
    python plot_fieldlines.py V1.14_n*[0-9] --outdir frames    # one frame per record

Coordinates are those of the MHD code: x across the arcade (the code computes x >= 0; x < 0 is
filled in by symmetry), y height, z along the arcade (the invariant direction). The vertical
axis of the figure is y; the x-y plane is the vertical plane z = 0.

The plane. Only where the change is significant is the plane coloured; elsewhere it is left
transparent (the field lines are drawn over it, alike on both sides of it):
  left:  (rho - rho_ref)/rho_ref, drawn where its magnitude is above --rho-margin (default 0.05);
  right: |J - J_ref|, drawn where it is above --j-margin (default 1). This is not divided by
         J_ref: the initial field is potential, so J_ref is ~0.

Field lines. A field line lies on a surface psi = const, so its projection on the x-y plane is
a contour of psi; its z-coordinate follows from dr/dtau = B along the line:
        dz = Bz (Bx dx + By dy) / (Bx^2 + By^2).
The system does not depend on z, so each line has copies at every z. Only one is drawn: the one
whose apex (on x = 0) lies in the plane z = 0. In an ideal evolution this is the line that lay
in the plane z = 0 at t = 0: the shear flow is odd in x, so its footpoints moved to z = +D at
x0 and z = -D at -x0. Each line is labelled by its footpoint x0 at t = 0: the footpoints are
line-tied (vx = vy = 0 and psi fixed on the bottom boundary), so psi = psi(x0, y=0) for all t.

As a check, the traced footpoint z is compared with the displacement of the bottom boundary,
D = shear * x0 * exp((1 - x0^2)/2), when the record's shear is known (from its .json, or
--shear). They agree while the evolution is ideal; resistive reconnection changes which
footpoints a field line connects, and then they need not. The red curve on the bottom
boundary (the x-z plane) is this shear profile z = D(x); the black lines are the coordinate axes.
The grey lines on the bottom boundary are carried by the same flow: the lines that lay at z = z0 at
t = 0 are now at z0 + D(x).

For movie frames, fix the scales so they do not change from frame to frame: --zmax, --drho-max
and --jmax (each frame prints the values it used).
"""
import argparse
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import contourpy
from scipy.interpolate import RegularGridInterpolator

# Layout of a record file written by MHD_codeV1.12+ record().
iRHO, iPSI, iBZ, iBX, iBY, iJX, iJY, iJZ = 0, 4, 5, 7, 8, 9, 10, 11


def load_state(path, grid_dir=None):
    # Returns the grid, the recorded state (mxp, myp, 12) and its metadata (None without a .json).
    grid_dir = grid_dir or os.path.dirname(os.path.abspath(path))
    with open(os.path.join(grid_dir, "xxREC"), "rb") as f:
        xx = np.load(f)
    with open(os.path.join(grid_dir, "yyREC"), "rb") as f:
        yy = np.load(f)
    with open(path, "rb") as f:
        state = np.load(f)
    if state.shape != (len(xx), len(yy), 12):
        raise ValueError("%s has shape %s, but the grid in %s is (%i, %i)."
                         % (path, state.shape, grid_dir, len(xx), len(yy)))
    meta = None
    if os.path.exists(path + ".json"):
        with open(path + ".json") as f:
            meta = json.load(f)
    return xx, yy, state, meta


def find_reference(path):
    # The run's step-1 record next to path (or its step-0 record if there is no step-1 one).
    m = re.match(r"^(.*_n)\d+$", path)
    if m:
        for step in ("1", "0"):
            if os.path.exists(m.group(1) + step):
                return m.group(1) + step
    raise FileNotFoundError("No step-1 or step-0 record next to %s: give the reference with --ref." % path)


def footpoint_shift(x0, shear):
    # z-displacement of the bottom-boundary plasma at x0. The MHD code's shear flow is
    # vz = vzMAX * shear_factor(t) * x exp((1 - x^2)/2), and its shear is the displacement at x = 1.
    return shear*x0*np.exp(0.5*(1.0 - x0**2))


class FieldLineTracer:
    # Traces field lines from their footpoints, in the computed half x >= 0, and mirrors them.

    def __init__(self, xx, yy, state):
        self.xx, self.yy = xx, yy
        self.psi = state[:,:,iPSI]
        self.contours = contourpy.contour_generator(x=xx, y=yy, z=self.psi.T)
        self.B = RegularGridInterpolator((xx, yy), np.stack((state[:,:,iBX], state[:,:,iBY], state[:,:,iBZ]), axis=-1))
        self.tol = 1e-9*max(xx[-1], yy[-1])

    def trace(self, x0, shear=None):
        # Returns (pieces, zfoot): the field line rooted at (x0, 0) as one or two (n,3) arrays of
        # (x, y, z), and the z of its footpoint at +x0. Or (None, reason) if it cannot be drawn.
        xx, yy, tol = self.xx, self.yy, self.tol
        psi0 = np.interp(x0, xx, self.psi[:,0])

        # The contour piece of psi0 that ends on the bottom boundary at x0.
        best = None
        for line in self.contours.lines(psi0):
            for end in (0, -1):
                px, py = line[end]
                if abs(py - yy[0]) < tol and (best is None or abs(px - x0) < best[0]):
                    best = (abs(px - x0), line, end)
        if best is None:
            return None, "no contour of psi ends there"
        _, line, end = best
        if end == 0:
            line = line[::-1]                   # orient it: far end -> footpoint

        # z along the line: dz = Bz (B_p . dr)/|B_p|^2, B at the segment midpoints.
        mid = 0.5*(line[1:] + line[:-1])
        dr  = np.diff(line, axis=0)
        bx, by, bz = self.B(mid).T
        dz  = bz*(bx*dr[:,0] + by*dr[:,1])/(bx**2 + by**2)
        z   = np.concatenate(([0.], np.cumsum(dz)))

        right = np.column_stack((line, z))
        if abs(line[0,0] - xx[0]) < tol:
            # Reaches the symmetry axis: apex at z = 0, left half by (x, y, z) -> (-x, y, -z).
            left = right[::-1]*[-1., 1., -1.]
            return [np.concatenate((left[:-1], right))], right[-1,2]
        # Leaves the domain through the top or the right side: anchor the footpoint at the
        # boundary displacement instead (needs the shear).
        if shear is None:
            return None, "the line leaves the domain, so its z needs the record's shear (--shear)"
        right[:,2] += footpoint_shift(x0, shear) - right[-1,2]
        return [right, right*[-1., 1., -1.]], right[-1,2]


def mirror(f, parity):
    # f(x >= 0, y) -> f on -x..x, using its parity in x (+1 even, -1 odd).
    return np.concatenate((parity*f[::-1], f[1:]), axis=0)


def clip(p, xlim, ylim, zlim):
    # NaN-out the points outside the plotted box (this breaks the line there).
    p = p.copy()
    out = (np.abs(p[:,0]) > xlim) | (p[:,1] > ylim) | (np.abs(p[:,2]) > zlim)
    p[out] = np.nan
    return p


def plane_patches(X, Y, F, norm, cmap, threshold):
    # The quads of the plane z = 0 whose value (mean of the 4 corners) has magnitude > threshold,
    # as a Poly3DCollection in the axes' (x, z, y) order. None if no quad qualifies.
    Fq = 0.25*(F[:-1,:-1] + F[1:,:-1] + F[:-1,1:] + F[1:,1:])
    keep = np.abs(Fq) > threshold
    if not keep.any():
        return None
    corners = [(slice(None,-1), slice(None,-1)), (slice(1,None), slice(None,-1)),
               (slice(1,None), slice(1,None)),   (slice(None,-1), slice(1,None))]
    verts = np.stack([np.stack((X[c][keep], np.zeros(keep.sum()), Y[c][keep]), axis=-1) for c in corners], axis=1)
    # Opaque: semi-transparent quads leave visible seams between them in mplot3d.
    return Poly3DCollection(verts, facecolors=cmap(norm(Fq[keep])), edgecolors="none", linewidths=0, antialiased=False)


def draw_panel(ax, X, Y, F, norm, cmap, threshold, lines, shear, box, view, cblabel, fig, args):
    xlim, ylim, zlim = box
    side = np.sign(np.sin(np.radians(view[1]))) or 1.0   # sign of z on the viewer's side of z = 0

    def floor_curve(xs, zs, **kw):
        # A curve on the bottom boundary, split at the plane z = 0 (it must reach z = 0 at a point
        # of xs, zs): the part behind the plane is drawn under it, so its coloured part hides it.
        for part, zorder in ((side*zs >= 0, kw.pop("zorder")), (side*zs <= 0, 1.0)):
            ax.plot(np.where(part, xs, np.nan), np.where(part, zs, np.nan), np.zeros_like(xs), zorder=zorder, **kw)

    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-zlim, zlim)
    ax.set_zlim(0., ylim)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)            # no background panes: only the floor below is drawn

    # Drawn back to front (zorder): the bottom boundary (the x-z plane, y = 0) with its grid, and
    # the parts of the curves on it that lie behind the plane z = 0; the plane (a faint tint, then
    # the significant quads, then its outline); the coordinate axes and the shear profile; the
    # field lines, over everything and alike on both sides of the plane.
    fx, fz = np.meshgrid([-xlim, xlim], [-zlim, zlim], indexing="ij")
    ax.plot_surface(fx, fz, np.zeros_like(fx), color="0.80", alpha=0.35, shade=False, linewidth=0, zorder=0)
    # Material lines on the bottom boundary, carried by the shear flow: the lines that lay at z = z0 at
    # t = 0 (spaced like the axis ticks) are now at z0 + D(x). Seen from above, the floor in front of the
    # plane z = 0 lies below the plane's base on the screen, so they can be drawn under the plane.
    xs = np.linspace(-xlim, xlim, 401)
    D = footpoint_shift(xs, shear) if shear is not None else np.zeros_like(xs)
    dz = np.diff(ax.get_yticks())[0]
    reach = zlim + np.abs(D).max()
    for z0 in dz*np.arange(-np.ceil(reach/dz), np.ceil(reach/dz) + 1):
        zs = z0 + D
        zs[np.abs(zs) > zlim] = np.nan
        ax.plot(xs, zs, np.zeros_like(xs), color="0.6", lw=0.6, zorder=0.5)

    tint = Poly3DCollection([[(-xlim, 0, 0), (xlim, 0, 0), (xlim, 0, ylim), (-xlim, 0, ylim)]],
                            facecolors=[(1., 1., 1., args.tint_alpha)], edgecolors="none")
    tint.set_zorder(2)
    ax.add_collection3d(tint)
    patches = plane_patches(X, Y, F, norm, cmap, threshold)
    if patches is not None:
        patches.set_zorder(2.5)
        ax.add_collection3d(patches)
    ax.plot([-xlim, xlim, xlim, -xlim, -xlim], [0]*5, [0, 0, ylim, ylim, 0], color="0.5", lw=0.8, zorder=3)

    # Coordinate axes through the origin: x (y = z = 0), z (x = y = 0: the polarity inversion
    # line), y (x = z = 0).
    ax.plot([-xlim, xlim], [0, 0], [0, 0], color="k", lw=1.0, zorder=3.2)
    ax.plot([0, 0], [0, 0], [0, ylim], color="k", lw=1.0, zorder=3.2)
    floor_curve(np.zeros(3), np.array([-zlim, 0., zlim]), color="k", lw=1.0, zorder=3.2)

    # Shear profile: where the bottom-boundary plasma that lay on the x-axis at t = 0 is now,
    # z = D(x). The footpoints of the field lines lie on it while the evolution is ideal.
    if shear is not None:
        xs = np.linspace(-xlim, xlim, 401)      # includes x = 0, where D = 0
        zs = footpoint_shift(xs, shear)
        zs[np.abs(zs) > zlim] = np.nan
        floor_curve(xs, zs, color=args.shear_color, lw=2.0, zorder=3.4)

    for p in lines:
        q = clip(p, xlim, ylim, zlim)
        ax.plot(q[:,0], q[:,2], q[:,1], color="k", lw=args.lw, zorder=4)
        for f in (p[0], p[-1]):                 # footpoints on the bottom boundary
            if f[1] < 1e-9 and abs(f[0]) <= xlim and abs(f[2]) <= zlim:
                ax.scatter([f[0]], [f[2]], [0.], color="k", s=8, depthshade=False, zorder=4.1)

    ax.set_box_aspect((2*xlim, 2*zlim, ylim), zoom=args.zoom)
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$z$")
    ax.set_zticks([])                           # no axis for the height y: no ticks, label or line
    ax.zaxis.line.set_visible(False)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, pad=0.07, label=cblabel)


def plot_record(path, args):
    xx, yy, state, meta = load_state(path, args.grid_dir)
    shear = args.shear if args.shear is not None else (meta["shearMAX"] if meta else None)
    ref_path = args.ref or find_reference(path)
    _, _, ref, ref_meta = load_state(ref_path, args.grid_dir)

    # Field lines.
    tracer = FieldLineTracer(xx, yy, state)
    lines = []
    report = []
    for x0 in args.feet:
        pieces, zfoot = tracer.trace(x0, shear)
        if pieces is None:
            print("  x0=%g skipped: %s" % (x0, zfoot))
            continue
        lines += pieces
        top = max(np.max(p[:,1]) for p in pieces)
        report.append((x0, top, zfoot, None if shear is None else footpoint_shift(x0, shear)))

    # The plane z = 0, on the grid nodes inside the window (|x| <= xmax, y <= ymax).
    ix = np.searchsorted(xx, args.xmax, side="right")
    jy = np.searchsorted(yy, args.ymax, side="right")
    xlim, ylim = xx[ix-1], yy[jy-1]
    X, Y = np.meshgrid(mirror(xx[:ix], -1.), yy[:jy], indexing="ij")

    rho, rho_ref = state[:ix,:jy,iRHO], ref[:ix,:jy,iRHO]
    drho = mirror((rho - rho_ref)/rho_ref, +1.)

    J, J_ref = state[:ix,:jy,iJX:iJZ+1].copy(), ref[:ix,:jy,iJX:iJZ+1].copy()
    J[:,0,2], J_ref[:,0,2] = J[:,1,2], J_ref[:,1,2]     # the MHD code does not compute jz on the bottom row
    dJ = J - J_ref
    if args.jcomp == "mag":
        jfield = mirror(np.sqrt(np.sum(dJ**2, axis=-1)), +1.)
    else:
        k = "xyz".index(args.jcomp)
        jfield = mirror(dJ[:,:,k], (+1., -1., +1.)[k])

    zmax = args.zmax
    if zmax is None:
        zs = np.concatenate([clip(p, xlim, ylim, np.inf)[:,2] for p in lines] or [[0.]])
        zs = np.abs(zs[np.isfinite(zs)])
        if shear is not None:                   # and the shear profile
            zs = np.append(zs, np.abs(footpoint_shift(np.linspace(-xlim, xlim, 401), shear)))
        zmax = max(0.5*xlim, 1.05*zs.max()) if zs.size else 0.5*xlim

    dmax = args.drho_max or (np.abs(drho).max() or 1.0)
    rho_norm = colors.Normalize(-dmax, dmax)
    jmax = args.jmax or (np.abs(jfield).max() or 1.0)
    if args.jcomp == "mag":
        # The colour scale starts at the cutoff: only values above it are drawn.
        jmax = jmax if jmax > args.j_margin else args.j_margin + 1.0
        j_norm, j_cmap, jlabel = colors.Normalize(args.j_margin, jmax), plt.get_cmap(args.jcmap), r"$|J - J_{\rm ref}|$"
    else:
        j_norm, j_cmap = colors.Normalize(-jmax, jmax), plt.get_cmap("PuOr_r")
        jlabel = r"$J_%s - J_{%s,{\rm ref}}$" % (args.jcomp, args.jcomp)

    # Figure.
    fig = plt.figure(figsize=(16.0, 7.2))
    box, view = (xlim, ylim, zmax), (args.elev, args.azim)
    rlabel = r"$(\rho - \rho_{\rm ref})/\rho_{\rm ref}$"
    ax1 = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    draw_panel(ax1, X, Y, drho, rho_norm, plt.get_cmap("RdBu_r"), args.rho_margin, lines, shear, box, view,
               "%s at $z=0$  (drawn where $|\\cdot| > %g$)" % (rlabel, args.rho_margin), fig, args)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d", computed_zorder=False)
    draw_panel(ax2, X, Y, jfield, j_norm, j_cmap, args.j_margin, lines, shear, box, view,
               "%s at $z=0$  (drawn where $|\\cdot| > %g$)" % (jlabel, args.j_margin), fig, args)

    name = os.path.basename(path)
    title = name + ("" if shear is None else "   shear = %.4f" % shear)
    if meta:
        title = "%s   step %i   t = %.2f   shear = %.4f" % (name, meta["nstep"], meta["timeSIM"], meta["shearMAX"])
    title += "        reference: %s" % os.path.basename(ref_path)
    if ref_meta:
        title += " (t = %.3g)" % ref_meta["timeSIM"]
    fig.suptitle(title, fontsize=14, y=0.985)
    fig.subplots_adjust(left=0.0, right=0.97, bottom=0.0, top=0.93, wspace=0.05)

    outdir = args.outdir or os.path.dirname(os.path.abspath(path))
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, name + ".png")
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)

    print("%s -> %s   (--zmax %.4g --drho-max %.4g --jmax %.4g)" % (name, out, zmax, dmax, jmax))
    for x0, top, zfoot, D in report:
        line = "  x0=%-5g top y = %6.2f%s   footpoint z = %+.4f" % (x0, top, "" if top <= ylim else " (cut)", zfoot)
        if D is not None:
            line += "   boundary displacement D = %+.4f   (diff %+.1e)" % (D, zfoot - D)
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="+", help="record files written by the MHD code (e.g. V1.14_n30001)")
    ap.add_argument("--ref", help="reference record for the changes (default: the run's step-1 record, <run>_n1)")
    ap.add_argument("--grid-dir", help="directory with xxREC and yyREC (default: each record's directory)")
    ap.add_argument("--outdir", help="where to write <record>.png (default: each record's directory)")
    ap.add_argument("--feet", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4, 2.8],
                    help="t=0 footpoints x0 > 0 of the field lines drawn (default: %(default)s)")
    ap.add_argument("--shear", type=float, help="shear of the record, if it has no .json (only used for the footpoint check)")
    ap.add_argument("--xmax", type=float, default=5.0, help="plot |x| <= xmax (default: %(default)s)")
    ap.add_argument("--ymax", type=float, default=12.0, help="plot 0 <= y <= ymax (default: %(default)s)")
    ap.add_argument("--zmax", type=float, help="plot |z| <= zmax (default: fit the field lines)")
    ap.add_argument("--rho-margin", type=float, default=0.05,
                    help="draw the density change only where |rho - rho_ref|/rho_ref > this (default: %(default)s)")
    ap.add_argument("--j-margin", type=float, default=1.0,
                    help="draw the current change only where |J - J_ref| > this (default: %(default)s)")
    ap.add_argument("--drho-max", type=float, help="density change colour range: -max..max (default: this frame's max)")
    ap.add_argument("--jmax", type=float, help="colour range of |J - J_ref|: 0..jmax, or -jmax..jmax for a component (default: this frame's max)")
    ap.add_argument("--jcmap", default="YlOrBr", help="colormap of |J - J_ref| (default: %(default)s)")
    ap.add_argument("--jcomp", choices=["mag", "x", "y", "z"], default="mag",
                    help="|J - J_ref|, or the change of one component (default: %(default)s)")
    ap.add_argument("--elev", type=float, default=22.0, help="view elevation in degrees (default: %(default)s)")
    ap.add_argument("--azim", type=float, default=-70.0, help="view azimuth in degrees (default: %(default)s)")
    ap.add_argument("--zoom", type=float, default=0.95, help="size of the 3D box in its panel (default: %(default)s)")
    ap.add_argument("--shear-color", default="red", help="colour of the shear profile (default: %(default)s)")
    ap.add_argument("--tint-alpha", type=float, default=0.35, help="opacity of the faint tint marking the rest of the plane (default: %(default)s)")
    ap.add_argument("--lw", type=float, default=1.15, help="field line width (default: %(default)s)")
    ap.add_argument("--dpi", type=int, default=120, help="(default: %(default)s)")
    args = ap.parse_args()

    for path in args.records:
        try:
            plot_record(path, args)
        except (FileNotFoundError, ValueError) as err:
            raise SystemExit("%s: %s" % (os.path.basename(path), err))


if __name__ == "__main__":
    main()
