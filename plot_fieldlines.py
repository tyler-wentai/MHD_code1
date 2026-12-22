"""Snapshot of a recorded state of MHD_codeV1.14. Left: the sheared magnetic field lines in 3D, over
the x-y plane at z = 0 coloured by the change of the mass density since a reference record (by
default the run's step-1 record, <run>_n1). Right: the current density Jz (colour) and the field
lines projected on the x-y plane (contours of psi) in 2D, on the same window |x| <= --xmax,
0 <= y <= --ymax; or, with --jpanel 3d, the 3D view again over the plane coloured by the change of
the current density.

    python plot_fieldlines.py V1.14_n30001                     # writes V1.14_n30001.png
    python plot_fieldlines.py V1.14_n*[0-9] --outdir frames    # one frame per record

Coordinates are those of the MHD code: x across the arcade (the code computes x >= 0; x < 0 is
filled in by symmetry), y height, z along the arcade (the invariant direction). The vertical
axis of the figure is y; the x-y plane is the vertical plane z = 0.

The plane. Only where the change is significant is the plane coloured; elsewhere it is left
transparent (the field lines are drawn over it, alike on both sides of it):
  left:  (rho - rho_ref)/rho_ref, drawn where its magnitude is above --rho-margin (default 0.05),
         or with --rho-sign positive (negative) only where it is above +margin (below -margin);
  right (--jpanel 3d): |J - J_ref|, drawn where it is above --j-margin (default 1). This is not
         divided by J_ref: the initial field is potential, so J_ref is ~0.
With --rho-sign positive (negative) the density colorbar shows only the drawn range, +margin..max
(-max..-margin). --rho-scale log makes the density colour scale logarithmic above --rho-margin
(symmetric log: linear within +-margin, which is not drawn).

The 2D panel (default --jpanel 2d) is the view of plot_jz_psi.py: Jz on a fixed colour range
--jz-min..0 (colormap --jz-cmap), and --psi-levels contours of psi at evenly spaced values between its values on the
bottom boundary at x = --psi-span and at the origin. psi is fixed there, so each contour is the field
line through a fixed footpoint (plot_jz_psi.py draws 60; with --psi-levels 60 they are the same). The MHD code
does not compute Jz on the bottom row (except at the origin); the row above is shown there.
The contours are coloured like the 3D field lines: a contour through a footpoint is tested as below
(black, or --recon-color if reconnected), but counts as reconnected only if it crosses the axis below
the highest X-point (it must have gone through one; this keeps the outer lines, where D ~ 0 and the
relative test is noise, black); one whose flux is within --xpoint-band of an X-point's
counts as reconnected if it crosses the axis below that X-point; closed contours (around an O-point:
the flux rope and any other plasmoid) are in --rope-color; contours that leave the domain are black.

Field lines. A field line lies on a surface psi = const, so its projection on the x-y plane is
a contour of psi; its z-coordinate follows from dr/dtau = B along the line:
        dz = Bz (Bx dx + By dy) / (Bx^2 + By^2).
The system does not depend on z, so each line has copies at every z. The lines drawn are those
rooted in the plasma that lay at (x0, 0, 0) and (-x0, 0, 0) at t = 0: the footpoints are line-tied
(vx = vy = 0 and psi fixed on the bottom boundary), so that plasma is now at (+-x0, 0, +-D) with
D = shear * x0 * exp((1 - x0^2)/2), the displacement by the shear flow (odd in x), and psi there is
psi(x0, y=0) for all t. Let Z be half the z-extent of the line (the integral above along half of it).
  - Not reconnected (|Z - D| <= --recon-tol * D): the line still joins (x0, 0, D) and (-x0, 0, -D),
    the line that lay in the plane z = 0 at t = 0; it is drawn with its apex (on x = 0) at z = 0 and
    z scaled by D/Z, which puts both footpoints exactly on the red curve (this removes the numerical
    drift of Z, ~1%, and the slow resistive slippage of the outermost lines, up to ~16% late in the
    run with eta = 1e-3).
  - Reconnected: the line from (x0, 0, D) now ends at (-x0, 0, D - 2Z), and the one from
    (-x0, 0, -D) at (x0, 0, -D + 2Z): both are drawn (in --recon-color, blue by default). After reconnection
    under an X-point they are short, much less sheared loops.
  - Lines whose flux psi(x0, 0) is within --xpoint-band of that of an X-point on the axis are
    skipped: they run along the separatrix, where B_p ~ 0, and wind far along z.
  - The flux rope (the island around the O-point on the axis enclosing the most flux, once that is
    more than --xpoint-band) is drawn as helices on --rope-levels nested closed contours: each turn
    advances z by twice the integral over the contour's half in x >= 0; --rope-turns turns are
    drawn, centred on z = 0.
Without the record's shear (no .json and no --shear) the lines are drawn with their apex at z = 0.

As a check, Z is compared with D for every line. The red curve on the bottom
boundary (the x-z plane) is this shear profile z = D(x); the black lines are the x and z axes.
Both panels mark the plane z = 0 with "simulation plane" (--domain-label) in its top left corner (in the
3D view the text lies in the plane). Axes are labelled x/x_0, y/y_0, z/z_0 (the code's units).
The grey lines on the bottom boundary are carried by the same flow: the lines that lay at z = z0 at
t = 0 are now at z0 + D(x).

For movie frames, fix the scales so they do not change from frame to frame: --zmax, --drho-max
and (with --jpanel 3d) --jmax (each frame prints the values it used).
"""
import argparse
import itertools
import json
import os
import re
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Affine2D
from mpl_toolkits.mplot3d import art3d, proj3d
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


    def anchored(self, x0, shear, recon_tol):
        # The field lines rooted in the plasma that lay at (+-x0, 0, 0) at t = 0 (see the docstring).
        # Returns (pieces, status, Z, D); pieces is None (and status the reason) if there is no line.
        pieces, Z = self.trace(x0, shear)
        if pieces is None:
            return None, Z, None, None
        if shear is None:
            return pieces, "apex at z = 0 (no shear known)", Z, None
        D = footpoint_shift(x0, shear)
        if len(pieces) == 2:                    # leaves the domain: already anchored at +-D
            return pieces, "open", Z, D
        p = pieces[0]
        if abs(Z - D) <= recon_tol*abs(D) + 1e-9:
            q = p.copy()
            if Z != 0.:
                q[:,2] *= D/Z
            return [q], "ideal", Z, D
        a, b = p.copy(), p.copy()
        a[:,2] += D - Z                         # from (x0, 0, D) to (-x0, 0, D - 2Z)
        b[:,2] -= D - Z                         # from (-x0, 0, -D) to (x0, 0, -D + 2Z)
        return [a, b], "reconnected", Z, D

    def closed_contour(self, level, y_inside):
        # The contour of psi = level that runs from the axis x = 0 back to it around y_inside (the half
        # in x >= 0 of a closed contour around an O-point on the axis), or None.
        best = None
        for line in self.contours.lines(level):
            if abs(line[0,0] - self.xx[0]) < self.tol and abs(line[-1,0] - self.xx[0]) < self.tol:
                lo, hi = sorted((line[0,1], line[-1,1]))
                if lo < y_inside < hi and (best is None or hi - lo < best[0]):
                    best = (hi - lo, line)
        return None if best is None else best[1]

    def classify(self, line, level, shear, recon_tol, X, band):
        # The kind of the field line on the contour piece line (x >= 0) of psi = level, as the 3D panel
        # draws it: "rope" (closed), "recon" (reconnected) or "line" (see the docstring).
        on_axis  = lambda p: abs(p[0] - self.xx[0]) < self.tol
        on_floor = lambda p: abs(p[1] - self.yy[0]) < self.tol
        if on_axis(line[0]) and on_axis(line[-1]):
            return "rope"
        if on_axis(line[-1]) and on_floor(line[0]):
            line = line[::-1]
        if shear is None or not (on_axis(line[0]) and on_floor(line[-1])):
            return "line"                       # leaves the domain (or unknown shear)
        if not X or line[0,1] > max(yX for kX, yX, pX in X):
            return "line"                       # above every X-point: has not reconnected
        near = [yX for kX, yX, pX in X if abs(level - pX) < band]
        if near:                                # along a separatrix: below the X-point or not
            return "recon" if line[0,1] < near[0] else "line"
        D = footpoint_shift(line[-1,0], shear)
        return "line" if abs(np.sum(self.dz(line)) - D) <= recon_tol*abs(D) + 1e-9 else "recon"

    def dz(self, line):
        # z-increments along a contour: dz = Bz (B_p . dr)/|B_p|^2, B at the segment midpoints.
        mid = 0.5*(line[1:] + line[:-1])
        dr  = np.diff(line, axis=0)
        bx, by, bz = self.B(mid).T
        return bz*(bx*dr[:,0] + by*dr[:,1])/(bx**2 + by**2)


def axis_nulls(psi_axis, yy):
    # X-points (local minima of psi along the axis x = 0) and O-points (local maxima): (index, y, psi).
    d = np.diff(psi_axis)
    X = [(k, yy[k], psi_axis[k]) for k in range(1, len(psi_axis)-1) if d[k-1] < 0 < d[k]]
    O = [(k, yy[k], psi_axis[k]) for k in range(1, len(psi_axis)-1) if d[k-1] > 0 > d[k]]
    return X, O


def rope_island(X, O, min_depth):
    # The flux rope: the island around the O-point that encloses the most flux (psi_O - psi of its
    # separatrix, the higher of the X-points next to it on the axis), if that is at least min_depth.
    # Returns (y_O, index of the O-point on the axis, psi_O, psi_sep) or None.
    best = None
    for kO, yO, pO in O:
        below = [pX for kX, yX, pX in X if kX < kO]
        above = [pX for kX, yX, pX in X if kX > kO]
        if not below:
            continue
        sep = max(below[-1], above[0]) if above else below[-1]
        if best is None or pO - sep > best[2] - best[3]:
            best = (yO, kO, pO, sep)
    if best is None or best[2] - best[3] < min_depth:
        return None
    return best


def flux_rope_lines(tracer, X, O, nlevels, turns, min_depth):
    # Helical field lines on nested closed contours of the flux rope (rope_island).
    # Returns ([(n,3) arrays], [(level, pitch)], (y_O, psi_O, psi_sep)) or empty.
    best = rope_island(X, O, min_depth)
    if best is None:
        return [], [], None
    yO, kO, pO, sep = best
    helices, info = [], []
    for f in np.linspace(0., 1., nlevels + 2)[1:-1]:
        level = sep + f*(pO - sep)
        line = tracer.closed_contour(level, yO)
        if line is None:
            continue
        zr = np.concatenate(([0.], np.cumsum(tracer.dz(line))))
        right = np.column_stack((line, zr))
        # The left half is the mirror of the right one about its last point on the axis:
        # (x, y, z) -> (-x, y, 2 z_end - z), traversed back; one turn advances z by P = 2 z_end.
        left = right[::-1]*[-1., 1., -1.] + [0., 0., 2.*zr[-1]]
        turn, P = np.concatenate((right, left[1:])), 2.*zr[-1]
        helix = np.concatenate([turn[:-1] + [0., 0., k*P] for k in range(turns)] + [turn[-1:] + [0., 0., (turns-1)*P]])
        helix[:,2] -= 0.5*turns*P
        helices.append(helix)
        info.append((level, P))
    return helices, info, (yO, pO, sep)


def window_weights(coords, edge):
    # For a window ending at edge: the number n of grid nodes before it, and the weight w of node n in
    # the linear interpolation at the edge (w = 1: the edge is a node).
    n = np.searchsorted(coords, edge)           # first node >= edge
    if n >= len(coords) - 1 or coords[n] == edge:
        return min(n, len(coords) - 1), 1.
    return n, (edge - coords[n-1])/(coords[n] - coords[n-1])


def clip_to_window(f, weights, axis=0):
    # The values of f at the nodes before the window edge, plus the value interpolated on the edge.
    n, w = weights
    f = np.moveaxis(f, axis, 0)
    edge = f[n] if w == 1. else (1. - w)*f[n-1] + w*f[n]
    return np.moveaxis(np.concatenate((f[:n], edge[None])), 0, axis)


def mirror(f, parity):
    # f(x >= 0, y) -> f on -x..x, using its parity in x (+1 even, -1 odd).
    return np.concatenate((parity*f[::-1], f[1:]), axis=0)


def clip(p, xlim, ylim, zlim):
    # NaN-out the points outside the plotted box (this breaks the line there).
    p = p.copy()
    out = (np.abs(p[:,0]) > xlim) | (p[:,1] > ylim) | (np.abs(p[:,2]) > zlim)
    p[out] = np.nan
    return p


def plane_patches(X, Y, F, norm, cmap, threshold, sign="both"):
    # The quads of the plane z = 0 whose value (mean of the 4 corners) has magnitude > threshold,
    # as a Poly3DCollection in the axes' (x, z, y) order. None if no quad qualifies.
    Fq = 0.25*(F[:-1,:-1] + F[1:,:-1] + F[:-1,1:] + F[1:,1:])
    keep = {"both": np.abs(Fq), "positive": Fq, "negative": -Fq}[sign] > threshold
    if not keep.any():
        return None
    corners = [(slice(None,-1), slice(None,-1)), (slice(1,None), slice(None,-1)),
               (slice(1,None), slice(1,None)),   (slice(None,-1), slice(1,None))]
    verts = np.stack([np.stack((X[c][keep], np.zeros(keep.sum()), Y[c][keep]), axis=-1) for c in corners], axis=1)
    # Opaque: semi-transparent quads leave visible seams between them in mplot3d.
    return Poly3DCollection(verts, facecolors=cmap(norm(Fq[keep])), edgecolors="none", linewidths=0, antialiased=False)


def every_other_tick(ticks, lo, hi):
    # Every other tick of the evenly spaced ticks inside lo..hi, keeping 0.
    t = [v for v in ticks if lo - 1e-9 <= v <= hi + 1e-9]
    if len(t) < 3:
        return t
    step = t[1] - t[0]
    return [v for v in t if round(v/step) % 2 == 0]


def plane_text(ax, s, xlim, ylim, size, **kw):
    # s lying in the plane z = 0 (the axes' (x, z, y) order: zdir "y"), in its top left corner, letters
    # size high (in units of length): it is seen in perspective, like the plane.
    path = TextPath((0, 0), s, size=size)
    ext = path.get_extents()
    pad = 0.4*size
    path = Affine2D().translate(-xlim + pad - ext.x0, ylim - pad - ext.y1).transform_path(path)
    patch = PathPatch(path, **kw)
    ax.add_patch(patch)
    art3d.pathpatch_2d_to_3d(patch, z=0., zdir="y")
    return patch


def place_3d(fig, ax, rect):
    # Position the 3D axes ax (limits, box aspect and view already set) so that the projection of its box
    # is as large as fits in rect = (left, bottom, right, top), in figure fractions, and centred in it.
    # A 3D axes draws in a square (in inches) centred in its position, and the projection does not
    # depend on where that square is: the box's extent in it follows from the view alone.
    corners = np.array(list(itertools.product(ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())))
    px, py, _ = proj3d.proj_transform(*corners.T, ax.get_proj())
    (vx0, vx1), (vy0, vy1) = ax.viewLim.intervalx, ax.viewLim.intervaly
    fx = (np.array([px.min(), px.max()]) - vx0)/(vx1 - vx0)     # box extent, in units of the square's side
    fy = (np.array([py.min(), py.max()]) - vy0)/(vy1 - vy0)
    W, H = fig.get_figwidth(), fig.get_figheight()
    left, bottom, right, top = rect
    side = min((right - left)*W/np.ptp(fx), (top - bottom)*H/np.ptp(fy))
    x0 = 0.5*(left + right)*W - side*fx.mean()
    y0 = 0.5*(bottom + top)*H - side*fy.mean()
    ax.set_position([x0/W, y0/H, side/W, side/H])


def draw_panel(ax, X, Y, F, norm, cmap, threshold, lines, shear, box, view, cblabel, fig, args, sign="both", cbrange=None, log=False,
               cax=None, orientation="vertical"):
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
    # t = 0 (spaced like the default axis ticks: twice as dense as the labelled ones) are now at z0 + D(x). Seen from above, the floor in front of the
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
    patches = plane_patches(X, Y, F, norm, cmap, threshold, sign)
    if patches is not None:
        patches.set_zorder(2.5)
        ax.add_collection3d(patches)
    ax.plot([-xlim, xlim, xlim, -xlim, -xlim], [0]*5, [0, 0, ylim, ylim, 0], color="0.5", lw=0.8, zorder=3)
    if args.domain_label:                       # in the plane (over its colours, under the field lines)
        plane_text(ax, args.domain_label, xlim, ylim, 0.03*ylim, facecolor="0.3", edgecolor="none").set_zorder(3.1)

    # Coordinate axes through the origin, on the bottom boundary: x (y = z = 0) and z (x = y = 0: the
    # polarity inversion line).
    ax.plot([-xlim, xlim], [0, 0], [0, 0], color="k", lw=1.0, zorder=3.2)
    floor_curve(np.zeros(3), np.array([-zlim, 0., zlim]), color="k", lw=1.0, zorder=3.2)

    # Shear profile: where the bottom-boundary plasma that lay on the x-axis at t = 0 is now,
    # z = D(x). The footpoints of the field lines lie on it while the evolution is ideal.
    if shear is not None:
        xs = np.linspace(-xlim, xlim, 401)      # includes x = 0, where D = 0
        zs = footpoint_shift(xs, shear)
        zs[np.abs(zs) > zlim] = np.nan
        floor_curve(xs, zs, color=args.shear_color, lw=2.0, zorder=3.4)

    for p, kind in lines:
        color = {"recon": args.recon_color or "k", "rope": args.rope_color}.get(kind, "k")
        q = clip(p, xlim, ylim, zlim)
        ax.plot(q[:,0], q[:,2], q[:,1], color=color, lw=args.lw, zorder=4)
        for f in (p[0], p[-1]):                 # footpoints on the bottom boundary
            if f[1] < 1e-9 and abs(f[0]) <= xlim and abs(f[2]) <= zlim:
                ax.scatter([f[0]], [f[2]], [0.], color=color, s=8, depthshade=False, zorder=4.1)

    ax.set_box_aspect((2*xlim, 2*zlim, ylim), zoom=args.zoom)
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_xticks(every_other_tick(ax.get_xticks(), -xlim, xlim))
    ax.set_yticks(every_other_tick(ax.get_yticks(), -zlim, zlim))
    ax.set_xlabel(r"$x/x_0$")
    ax.set_ylabel(r"$z/z_0$")
    ax.set_zticks([])                           # no axis for the height y: no ticks, label or line
    ax.zaxis.line.set_visible(False)
    # cbrange: show only this part of the colour scale (the values drawn).
    kw = {}
    if cbrange is not None:
        lo, hi = cbrange
        b = np.linspace(lo, hi, 257) if not log else np.sign(lo)*np.geomspace(abs(lo), abs(hi), 257)
        kw = {"boundaries": np.sort(b)}
    if cax is not None:
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, label=cblabel, orientation=orientation, **kw)
    else:
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, pad=0.07, label=cblabel, **kw)
    if cbrange is not None:                     # round ticks, and the cutoff
        a, b = sorted((abs(lo), abs(hi)))
        if log:                                 # 1, 3, 10, 30, ... and both ends
            m = [f*10.**e for e in range(-4, 5) for f in (1., 3.)]
            ticks = [t for t in m if a*1.2 < t < b/1.2] + [a, b]
        else:
            ticks = [t for t in MaxNLocator(5).tick_values(a, b) if a + 0.05*(b - a) < t <= b*(1 + 1e-9)] + [a]
        cb.set_ticks(sorted(np.sign(lo)*np.array(ticks)))
        if log:
            cb.set_ticklabels(["%g" % t for t in sorted(np.sign(lo)*np.array(ticks))])


def draw_jz_psi(ax, cax, xx, yy, state, win, xw, yw, args, tracer, shear, X, band):
    # The 2D panel: Jz and the contours of psi on the window, x < 0 filled in by symmetry (both even in x).
    psi, jz = state[:,:,iPSI], state[:,:,iJZ].copy()
    jz[1:,0] = jz[1:,1]                         # not computed on the bottom row (except at the origin)
    lo = np.interp(args.psi_span, xx, psi[:,0])
    levels = np.linspace(lo, psi[0,0], args.psi_levels + 2)[1:-1]
    x = mirror(xw, -1.)
    norm = colors.Normalize(args.jz_min, 0.)
    cmap = plt.get_cmap(args.jz_cmap).reversed() # Jz < 0: the strongest current at the colormap's dark end
    pc = ax.pcolormesh(x, yw, mirror(win(jz), +1.).T, cmap=cmap, norm=norm, shading="gouraud", rasterized=True)
    # The contours, each piece coloured by the kind of field line it is (computed on x >= 0, mirrored).
    color = {"line": "k", "recon": args.recon_color or "k", "rope": args.rope_color}
    kinds = {}
    for level in levels:
        for line in tracer.contours.lines(level):
            kind = tracer.classify(line, level, shear, args.recon_tol, X, band)
            kinds[kind] = kinds.get(kind, 0) + 1
            lw = args.psi_lw if kind == "line" else 1.4*args.psi_lw
            for sx in (1., -1.):
                ax.plot(sx*line[:,0], line[:,1], color=color[kind], lw=lw)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(yw[0], yw[-1])
    ax.set_aspect("equal")
    ax.set_xticks(every_other_tick(ax.get_xticks(), x[0], x[-1]))
    ax.set_yticks(every_other_tick(ax.get_yticks(), yw[0], yw[-1]))
    ax.set_xlabel(r"$x/x_0$")
    ax.set_ylabel(r"$y/y_0$")
    if args.domain_label:
        ax.text(0.025, 0.985, args.domain_label, transform=ax.transAxes, ha="left", va="top", fontsize=8, color="0.3",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
    Colorbar(cax, pc, extend="min", label=r"$J_z/J_0$  (contours: $\psi$)")
    return kinds


def frame_data(path, args):
    # What a frame shows, before any drawing: the record; its field lines, rooted at the t = 0 footpoints
    # (skipping those along a separatrix), and flux rope; the window on the plane z = 0 with the density
    # change on it and its colour scale; the current change (for the 3D J panel); a report of the lines.
    xx, yy, state, meta = load_state(path, args.grid_dir)
    shear = args.shear if args.shear is not None else (meta["shearMAX"] if meta else None)
    ref_path = args.ref or find_reference(path)
    _, _, ref, ref_meta = load_state(ref_path, args.grid_dir)

    tracer = FieldLineTracer(xx, yy, state)
    X_nulls, O = axis_nulls(state[0,:,iPSI], yy)
    band = args.xpoint_band*state[0,0,iPSI]
    lines, report = [], []
    for x0 in args.feet:
        psi0 = np.interp(x0, xx, state[:,0,iPSI])
        near = [yX for kX, yX, pX in X_nulls if abs(psi0 - pX) < band]
        if near:
            report.append("  x0=%-5g skipped: its flux is within %.3g of the X-point at y = %.2f" % (x0, band, near[0]))
            continue
        pieces, status, Z, D = tracer.anchored(x0, shear, args.recon_tol)
        if pieces is None:
            report.append("  x0=%-5g skipped: %s" % (x0, status))
            continue
        lines += [(p, "recon" if status == "reconnected" else "line") for p in pieces]
        top = max(np.max(p[:,1]) for p in pieces)
        line = "  x0=%-5g %-12s top y = %6.2f%s   half z-extent Z = %+.4f" % (x0, status, top, "" if top <= args.ymax else " (cut)", Z)
        if D is not None:
            line += "   footpoint displacement D = %+.4f   (Z/D - 1 = %+.0f%%)" % (D, 100*(Z/D - 1) if D else 0.)
        report.append(line)
    helices, rope_info, rope = flux_rope_lines(tracer, X_nulls, O, args.rope_levels, args.rope_turns, band)
    lines += [(h, "rope") for h in helices]
    if rope:
        report.append("  flux rope: O-point at y = %.2f (psi %.4f, separatrix %.4f); helices at psi = %s, z per turn = %s"
                      % (rope[0], rope[1], rope[2], ", ".join("%.4f" % l for l, P in rope_info), ", ".join("%.2f" % P for l, P in rope_info)))

    # The plane z = 0 on the window |x| <= xmax, y <= ymax: the grid nodes inside it, plus a last row
    # and column exactly on its edges, interpolated linearly between the grid nodes on either side.
    xlim, ylim = min(args.xmax, xx[-1]), min(args.ymax, yy[-1])
    wx, wy = window_weights(xx, xlim), window_weights(yy, ylim)
    xw, yw = clip_to_window(xx, wx), clip_to_window(yy, wy)
    X, Y = np.meshgrid(mirror(xw, -1.), yw, indexing="ij")
    win = lambda f: clip_to_window(clip_to_window(f, wx), wy, axis=1)

    rho, rho_ref = win(state[:,:,iRHO]), win(ref[:,:,iRHO])
    drho = mirror((rho - rho_ref)/rho_ref, +1.)

    J, J_ref = win(state[:,:,iJX:iJZ+1]), win(ref[:,:,iJX:iJZ+1])
    # (J is used by the 3D J panel only.)
    J[:,0,2], J_ref[:,0,2] = J[:,1,2], J_ref[:,1,2]     # the MHD code does not compute jz on the bottom row
    dJ = J - J_ref
    if args.jcomp == "mag":
        jfield = mirror(np.sqrt(np.sum(dJ**2, axis=-1)), +1.)
    else:
        k = "xyz".index(args.jcomp)
        jfield = mirror(dJ[:,:,k], (+1., -1., +1.)[k])

    zmax = args.zmax
    if zmax is None:
        zs = np.concatenate([clip(p, xlim, ylim, np.inf)[:,2] for p, kind in lines if kind != "rope"] or [[0.]])
        zs = np.abs(zs[np.isfinite(zs)])
        if shear is not None:                   # and the shear profile
            zs = np.append(zs, np.abs(footpoint_shift(np.linspace(-xlim, xlim, 401), shear)))
        zmax = max(0.5*xlim, 1.05*zs.max()) if zs.size else 0.5*xlim

    dmax = args.drho_max or (np.abs(drho).max() or 1.0)
    if args.rho_scale == "log":
        rho_norm = colors.SymLogNorm(linthresh=args.rho_margin, linscale=0.2, vmin=-dmax, vmax=dmax, base=10)
    else:
        rho_norm = colors.Normalize(-dmax, dmax)
    jmax = args.jmax or (np.abs(jfield).max() or 1.0)
    if args.jcomp == "mag":
        # The colour scale starts at the cutoff: only values above it are drawn.
        jmax = jmax if jmax > args.j_margin else args.j_margin + 1.0
        j_norm, j_cmap, jlabel = colors.Normalize(args.j_margin, jmax), plt.get_cmap(args.jcmap), r"$|J - J_{\rm ref}|$"
    else:
        j_norm, j_cmap = colors.Normalize(-jmax, jmax), plt.get_cmap("PuOr_r")
        jlabel = r"$J_%s - J_{%s,{\rm ref}}$" % (args.jcomp, args.jcomp)

    return SimpleNamespace(xx=xx, yy=yy, state=state, meta=meta, shear=shear, ref_path=ref_path, ref_meta=ref_meta,
                           tracer=tracer, X_nulls=X_nulls, band=band, lines=lines, rope=rope, report=report,
                           xlim=xlim, ylim=ylim, zmax=zmax, box=(xlim, ylim, zmax), view=(args.elev, args.azim),
                           xw=xw, yw=yw, win=win, X=X, Y=Y, drho=drho, dmax=dmax, rho_norm=rho_norm,
                           jfield=jfield, jmax=jmax, j_norm=j_norm, j_cmap=j_cmap, jlabel=jlabel)


def draw_density_3d(fig, ax, cax, d, args, orientation="vertical", label=None):
    # The 3D view of frame_data d: the field lines over the plane z = 0 coloured by the density change,
    # with its colorbar in cax (or beside the axes if cax is None), labelled label (default: the change
    # and where it is drawn).
    rlabel = r"$(\rho - \rho_{\rm ref})/\rho_{\rm ref}$"
    where = {"both": "$|\\cdot| > %g$", "positive": "$> %g$", "negative": "$< -%g$"}[args.rho_sign] % args.rho_margin
    cbrange = {"both": None, "positive": (args.rho_margin, d.dmax), "negative": (-d.dmax, -args.rho_margin)}[args.rho_sign]
    draw_panel(ax, d.X, d.Y, d.drho, d.rho_norm, plt.get_cmap("RdBu_r"), args.rho_margin, d.lines, d.shear, d.box, d.view,
               label or "%s at $z=0$  (drawn where %s)" % (rlabel, where), fig, args, sign=args.rho_sign,
               cbrange=cbrange, log=args.rho_scale == "log", cax=cax, orientation=orientation)


def plot_record(path, args):
    d = frame_data(path, args)
    report = d.report

    # Figure.
    fig = plt.figure(figsize=(16.0, 7.2))
    # Layout with the 2D panel, in figure fractions: the 3D box fills BOX3D (the x and z tick labels go
    # outside it, below and to the right), its colorbar right of it; the 2D panel and its colorbar.
    BOX3D, CBAR3D = (0.07, 0.11, 0.39, 0.95), (0.425, 0.18, 0.011, 0.64)
    PANEL2D = (0.56, 0.10, 0.80)                 # left, bottom, height (the width follows from the window)
    if args.jpanel == "3d":
        ax1, cax1 = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False), None
    else:
        ax1 = fig.add_axes([0.0, 0.0, 0.5, 1.0], projection="3d", computed_zorder=False)
        cax1 = fig.add_axes(CBAR3D)
    draw_density_3d(fig, ax1, cax1, d, args)
    if args.jpanel != "3d":
        place_3d(fig, ax1, BOX3D)
    if args.jpanel == "3d":
        ax2 = fig.add_subplot(1, 2, 2, projection="3d", computed_zorder=False)
        draw_panel(ax2, d.X, d.Y, d.jfield, d.j_norm, d.j_cmap, args.j_margin, d.lines, d.shear, d.box, d.view,
                   "%s at $z=0$  (drawn where $|\\cdot| > %g$)" % (d.jlabel, args.j_margin), fig, args)
    else:
        # The 2D panel (equal scales in x and y), its colorbar to its right.
        l, b, h = PANEL2D
        w = h*fig.get_figheight()/fig.get_figwidth()*(2*d.xlim)/d.ylim
        ax2 = fig.add_axes([l, b, w, h])
        cax = fig.add_axes([l + w + 0.02, b + 0.1*h, 0.011, 0.8*h])
        kinds = draw_jz_psi(ax2, cax, d.xx, d.yy, d.state, d.win, d.xw, d.yw, args, d.tracer, d.shear, d.X_nulls, d.band)
        report.append("  2D contour pieces: " + ", ".join("%i %s" % (n, k) for k, n in sorted(kinds.items())))

    name = os.path.basename(path)
    title = name + ("" if d.shear is None else "   shear = %.4f" % d.shear)
    if d.meta:
        title = "%s   step %i   t = %.2f   shear = %.4f" % (name, d.meta["nstep"], d.meta["timeSIM"], d.meta["shearMAX"])
    title += "        reference: %s" % os.path.basename(d.ref_path)
    if d.ref_meta:
        title += " (t = %.3g)" % d.ref_meta["timeSIM"]
    fig.suptitle(title, fontsize=14, y=0.985)
    if args.jpanel == "3d":
        fig.subplots_adjust(left=0.0, right=0.97, bottom=0.0, top=0.93, wspace=0.05)

    outdir = args.outdir or os.path.dirname(os.path.abspath(path))
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, name + ".png")
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)

    print("%s -> %s   (--zmax %.4g --drho-max %.4g%s)" % (name, out, d.zmax, d.dmax, " --jmax %.4g" % d.jmax if args.jpanel == "3d" else ""))
    print("\n".join(report))


def build_parser():
    # The command line (plot_reel.py builds on it).
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="+", help="record files written by the MHD code (e.g. V1.14_n30001)")
    ap.add_argument("--ref", help="reference record for the changes (default: the run's step-1 record, <run>_n1)")
    ap.add_argument("--grid-dir", help="directory with xxREC and yyREC (default: each record's directory)")
    ap.add_argument("--outdir", help="where to write <record>.png (default: each record's directory)")
    ap.add_argument("--feet", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4, 2.8],
                    help="t=0 footpoints x0 > 0 of the field lines drawn (default: %(default)s)")
    ap.add_argument("--shear", type=float, help="shear of the record, if it has no .json (needed to anchor the lines at their footpoints)")
    ap.add_argument("--recon-tol", type=float, default=0.3,
                    help="a line counts as reconnected when |Z - D| > recon_tol*D (default: %(default)s)")
    ap.add_argument("--recon-color", default="tab:blue", help="colour of the reconnected lines (default: %(default)s)")
    ap.add_argument("--xpoint-band", type=float, default=0.005,
                    help="skip lines whose flux is within this fraction of psi(0,0) of an X-point's (default: %(default)s)")
    ap.add_argument("--rope-levels", type=int, default=3, help="number of helical field lines drawn in the flux rope (0: none; default: %(default)s)")
    ap.add_argument("--rope-turns", type=int, default=2, help="turns drawn of each flux-rope line (default: %(default)s)")
    ap.add_argument("--rope-color", default="#6a1b9a", help="colour of the flux-rope lines (dark purple) (default: %(default)s)")
    ap.add_argument("--xmax", type=float, default=5.0, help="plot |x| <= xmax (default: %(default)s)")
    ap.add_argument("--ymax", type=float, default=12.0, help="plot 0 <= y <= ymax (default: %(default)s)")
    ap.add_argument("--zmax", type=float, help="plot |z| <= zmax (default: fit the field lines)")
    ap.add_argument("--rho-sign", choices=["both", "positive", "negative"], default="both",
                    help="draw the density change where its magnitude exceeds --rho-margin (both), or only where it is "
                         "above +margin (positive: e.g. the dense plasmoid) or below -margin (negative) (default: %(default)s)")
    ap.add_argument("--rho-scale", choices=["linear", "log"], default="linear",
                    help="density colour scale; log: logarithmic above --rho-margin (default: %(default)s)")
    ap.add_argument("--rho-margin", type=float, default=0.05,
                    help="draw the density change only where |rho - rho_ref|/rho_ref > this (default: %(default)s)")
    ap.add_argument("--jpanel", choices=["2d", "3d"], default="2d",
                    help="right panel: Jz and the psi contours in 2D, or the 3D view over the change of J (default: %(default)s)")
    ap.add_argument("--jz-min", type=float, default=-12.0, help="2D panel: colour range of Jz, jz_min..0 (default: %(default)s)")
    ap.add_argument("--psi-levels", type=int, default=40, help="2D panel: number of psi contours (default: %(default)s)")
    ap.add_argument("--psi-lw", type=float, default=0.9,
                    help="2D panel: width of the black psi contours; the coloured ones are 1.4x wider (default: %(default)s)")
    ap.add_argument("--jz-cmap", default="Reds",
                    help="2D panel: colormap of Jz, applied so that 0 is its light end and --jz-min its dark end (default: %(default)s)")
    ap.add_argument("--psi-span", type=float, default=12.0,
                    help="2D panel: the psi contours span psi(x, 0) for 0 < x < psi_span (default: %(default)s)")
    ap.add_argument("--j-margin", type=float, default=1.0,
                    help="draw the current change only where |J - J_ref| > this (default: %(default)s)")
    ap.add_argument("--drho-max", type=float, help="density change colour range: -max..max (default: this frame's max)")
    ap.add_argument("--jmax", type=float, help="colour range of |J - J_ref|: 0..jmax, or -jmax..jmax for a component (default: this frame's max)")
    ap.add_argument("--jcmap", default="YlOrBr", help="colormap of |J - J_ref| in the 3D J panel (default: %(default)s)")
    ap.add_argument("--jcomp", choices=["mag", "x", "y", "z"], default="mag",
                    help="|J - J_ref|, or the change of one component (default: %(default)s)")
    ap.add_argument("--elev", type=float, default=22.0, help="view elevation in degrees (default: %(default)s)")
    ap.add_argument("--azim", type=float, default=-70.0, help="view azimuth in degrees (default: %(default)s)")
    ap.add_argument("--zoom", type=float, default=0.95, help="size of the 3D box in its panel (default: %(default)s)")
    ap.add_argument("--domain-label", default="simulation plane",
                    help="label in the top right corner of the plane z = 0 ('' for none; default: %(default)s)")
    ap.add_argument("--shear-color", default="red", help="colour of the shear profile (default: %(default)s)")
    ap.add_argument("--tint-alpha", type=float, default=0.35, help="opacity of the faint tint marking the rest of the plane (default: %(default)s)")
    ap.add_argument("--lw", type=float, default=1.15, help="field line width (default: %(default)s)")
    ap.add_argument("--dpi", type=int, default=120, help="(default: %(default)s)")
    return ap


def main():
    args = build_parser().parse_args()

    for path in args.records:
        try:
            plot_record(path, args)
        except (FileNotFoundError, ValueError) as err:
            raise SystemExit("%s: %s" % (os.path.basename(path), err))


if __name__ == "__main__":
    main()
