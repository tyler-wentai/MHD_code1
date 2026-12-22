"""2D frames of recorded MHD_codeV1.14 states: the current density Jz (colour) and the field lines
(contours of psi) in the x-y plane. Left: a close-up of the current sheet; right: a wide view of
the arcade and the erupting flux rope (the dashed box marks the close-up).

    python plot_jz_psi.py V1.14_n30001                                  # writes V1.14_n30001_2D.png
    python plot_jz_psi.py <records in order> --numbered --outdir movie  # frame_0000.png, ... + frames.txt

Everything is fixed from frame to frame, for movies: the colour range of Jz (--jmin .. 0) and the
psi levels, which are psi on the bottom boundary (fixed in time) at evenly spaced values, so each
contour is the field line through a fixed footpoint and the line density shows the field strength.
x < 0 is filled in by symmetry (Jz and psi are even in x). The MHD code does not compute Jz on the
bottom row (except at the origin); the row above is shown there.

Record files hold [:,:,4] = psi and [:,:,11] = Jz; the grid is read from xxREC and yyREC (written by
the MHD code next to the records).
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Rectangle

iPSI, iJZ = 4, 11


def load_state(path, grid_dir=None):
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


def mirrored(xx, yy, f, xmax, ymax):
    # f(x >= 0, y) on the full window -xmax..xmax, 0..ymax (one grid point beyond, so it is filled).
    ix = min(np.searchsorted(xx, xmax) + 1, len(xx))
    jy = min(np.searchsorted(yy, ymax) + 1, len(yy))
    X = np.concatenate((-xx[1:ix][::-1], xx[:ix]))
    F = np.concatenate((f[1:ix][::-1], f[:ix]), axis=0)[:, :jy]
    return X, yy[:jy], F


def plot_record(path, k, args, levels_cache):
    xx, yy, state, meta = load_state(path, args.grid_dir)
    psi, jz = state[:,:,iPSI], state[:,:,iJZ].copy()
    jz[1:,0] = jz[1:,1]                                         # not computed on the bottom row

    if "levels" not in levels_cache:
        # psi on the bottom boundary decreases from the origin outwards and never changes: contours at
        # evenly spaced values between its values at the wide window's edge and at the origin.
        lo = np.interp(args.wide[0], xx, psi[:,0])
        levels_cache["levels"] = np.linspace(lo, psi[0,0], args.levels + 2)[1:-1]
    levels = levels_cache["levels"]

    norm = colors.Normalize(args.jmin, 0.)
    cmap = plt.get_cmap(args.jcmap).reversed()                  # Jz < 0: the strongest current at the colormap's dark end
    fig, axs = plt.subplots(1, 2, figsize=(15.0, 7.5), layout="constrained",
                            gridspec_kw={"width_ratios": [args.zoom[0]/args.zoom[1], args.wide[0]/args.wide[1]]})
    for ax, (xm, ym) in zip(axs, (args.zoom, args.wide)):
        X, Y, J = mirrored(xx, yy, jz, xm, ym)
        _, _, P = mirrored(xx, yy, psi, xm, ym)
        pc = ax.pcolormesh(X, Y, J.T, cmap=cmap, norm=norm, shading="gouraud", rasterized=True)
        ax.contour(X, Y, P.T, levels=levels, colors="k", linewidths=0.5)
        ax.set_xlim(-xm, xm)
        ax.set_ylim(0., ym)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x/L_0$")
        ax.set_ylabel(r"$y/L_0$")
    axs[1].add_patch(Rectangle((-args.zoom[0], 0.), 2*args.zoom[0], args.zoom[1], fill=False, ec="0.3", ls="--", lw=1.0))
    fig.colorbar(pc, ax=axs, shrink=0.9, aspect=30, extend="min", label=r"$J_z/J_0$")

    name = os.path.basename(path)
    if meta:
        eta = meta.get("eta", 0.)
        title = "t = %.1f      shear = %.2f      $\\eta$ = %.1e      (step %i)" % (meta["timeSIM"], meta["shearMAX"], eta, meta["nstep"])
    else:
        title = name
    fig.suptitle(title, fontsize=15)

    outdir = args.outdir or os.path.dirname(os.path.abspath(path))
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, ("frame_%04d.png" % k) if args.numbered else (name + "_2D.png"))
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)
    return out, name, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="+", help="record files written by the MHD code, in movie order")
    ap.add_argument("--grid-dir", help="directory with xxREC and yyREC (default: each record's directory)")
    ap.add_argument("--outdir", help="output directory (default: each record's directory)")
    ap.add_argument("--numbered", action="store_true", help="name the frames frame_0000.png, ... in the order given, and write frames.txt")
    ap.add_argument("--jmin", type=float, default=-12., help="colour range of Jz: jmin..0 (default: %(default)s)")
    ap.add_argument("--jcmap", default="YlOrBr", help="colormap, applied so that 0 is its light end and jmin its dark end (default: %(default)s)")
    ap.add_argument("--levels", type=int, default=60, help="number of psi contours (default: %(default)s)")
    ap.add_argument("--zoom", type=float, nargs=2, default=[5., 10.], metavar=("XMAX", "YMAX"), help="close-up window (default: %(default)s)")
    ap.add_argument("--wide", type=float, nargs=2, default=[12., 30.], metavar=("XMAX", "YMAX"), help="wide window (default: %(default)s)")
    ap.add_argument("--dpi", type=int, default=120, help="(default: %(default)s)")
    args = ap.parse_args()

    levels_cache = {}
    index = ["frame  record          step    time      shear    eta"]
    for k, path in enumerate(args.records):
        out, name, meta = plot_record(path, k, args, levels_cache)
        print("%s -> %s" % (name, out))
        if meta:
            index.append("%04d   %-14s  %6d  %8.2f  %7.4f  %.1e" % (k, name, meta["nstep"], meta["timeSIM"], meta["shearMAX"], meta.get("eta", 0.)))
    if args.numbered:
        with open(os.path.join(args.outdir or ".", "frames.txt"), "w") as f:
            f.write("\n".join(index) + "\n")


if __name__ == "__main__":
    main()
