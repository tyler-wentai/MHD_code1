"""Magnetic energy of recorded MHD_codeV1.14 states relative to the total at t = 0:

    E_B(t) = integral of B^2/2 = (Bx^2 + By^2 + Bz^2)/2 over the simulation plane (per unit length in z),

and its split into the poloidal part, the integral of (Bx^2 + By^2)/2 (the field in the plane, from psi),
and the Bz part, the integral of Bz^2/2 (the sheared, axial field), each divided by E_B(0) (with
--total-only, the total alone). Integrals on the code's (non-uniform) grid by the trapezoidal rule. The code computes x >= 0 only; the full
arcade has twice the energy, which does not change the ratio. The reference is the first record given
(its time should be 0) unless --ref names another.

    python plot_energy.py <records in time order> --out magnetic_energy.png
    python plot_energy.py $(cat records.txt) --mark 1080 "shear stops, resistivity on" --phases 1080

Records of several runs (e.g. a run and its restart) can be given together, each with xxREC and yyREC
in its directory. A table of t and the energies over E_B(0) is printed (and written with --csv).
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

iBZ, iBX, iBY = 5, 7, 8

# Colours: categorical slots 1-3 of the reference palette (total, poloidal, Bz), text inks, recessive grid.
TOTAL, POLOIDAL, AXIAL = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def magnetic_energy(path):
    # (step, time, E_B, poloidal part, Bz part) of a record; the grid is read from xxREC and yyREC next to it.
    d = os.path.dirname(os.path.abspath(path))
    with open(os.path.join(d, "xxREC"), "rb") as f:
        xx = np.load(f)
    with open(os.path.join(d, "yyREC"), "rb") as f:
        yy = np.load(f)
    with open(path, "rb") as f:
        s = np.load(f)
    with open(path + ".json") as f:
        meta = json.load(f)
    if not np.isfinite(s).all():
        raise ValueError("%s holds non-finite values" % path)
    integral = lambda f: np.trapz(np.trapz(f, yy, axis=1), xx)
    pol, axial = integral(0.5*(s[:,:,iBX]**2 + s[:,:,iBY]**2)), integral(0.5*s[:,:,iBZ]**2)
    return meta["nstep"], meta["timeSIM"], pol + axial, pol, axial


def spread(ys, gap):
    # ys moved apart as little as needed so neighbours are at least gap apart (for labels).
    order = np.argsort(ys)
    out = np.array(ys, float)[order]
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i-1] + gap)
    res = np.empty_like(out)
    res[order] = out
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="+", help="record files written by the MHD code, in time order")
    ap.add_argument("--ref", help="reference record (default: the first one given)")
    ap.add_argument("--out", default="magnetic_energy.png", help="output image (default: %(default)s)")
    ap.add_argument("--csv", help="also write the table to this file")
    ap.add_argument("--mark", nargs=2, action="append", default=[], metavar=("T", "LABEL"),
                    help="dashed vertical line at time T, labelled (repeatable)")
    ap.add_argument("--phases", type=float, nargs="*", default=[],
                    help="times that split the run into phases, named by --phase-names at the top of the plot")
    ap.add_argument("--phase-names", nargs="*", default=[], help="names of the phases (one more than --phases)")
    ap.add_argument("--note", default="", help="small print under the title")
    ap.add_argument("--total-only", action="store_true", help="plot the total alone, without the poloidal and Bz parts")
    ap.add_argument("--dpi", type=int, default=150, help="(default: %(default)s)")
    args = ap.parse_args()

    rows = np.array([magnetic_energy(p) for p in args.records])
    E0 = magnetic_energy(args.ref)[2] if args.ref else rows[0,2]
    step, t = rows[:,0].astype(int), rows[:,1]
    e, e_pol, e_z = rows[:,2]/E0, rows[:,3]/E0, rows[:,4]/E0

    print("  step         t   total  poloidal     B_z   (over E_B(0))")
    print("\n".join("%6d  %8.2f  %6.4f    %6.4f  %6.4f" % r for r in zip(step, t, e, e_pol, e_z)))
    if args.csv:
        with open(args.csv, "w") as f:
            f.write("step,t,E_B_over_E_B0,poloidal_over_E_B0,Bz_over_E_B0\n")
            f.write("".join("%d,%.6f,%.6f,%.6f,%.6f\n" % r for r in zip(step, t, e, e_pol, e_z)))

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
                         "axes.labelcolor": TEXT})
    fig, ax = plt.subplots(figsize=(9.0, 5.0), layout="constrained")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    tmax = t[-1]
    ax.set_xlim(0., tmax*1.01)
    ax.set_ylim(0., np.ceil(e.max()*1.08*2)/2)

    # Reference: the value at t = 0.
    ax.axhline(1.0, color=TEXT2, lw=1.1, ls=(0, (6, 4)), zorder=1)
    ax.text(tmax*0.99, 1.0, "t = 0 (potential field): 1", color=TEXT2, fontsize=9, ha="right", va="bottom")

    for tm, label in args.mark:
        tm = float(tm)
        ax.axvline(tm, color=TEXT2, lw=1.1, ls=(0, (6, 4)), zorder=1)
        ax.text(tm, ax.get_ylim()[1]*0.03, " " + label, color=TEXT2, fontsize=9, ha="left", va="bottom")

    # Phase names along the top, centred over each phase.
    edges = [0.] + list(args.phases) + [tmax]
    for (a, b), name in zip(zip(edges[:-1], edges[1:]), args.phase_names):
        ax.text(0.5*(a + b), ax.get_ylim()[1], name, color=TEXT2, fontsize=10, ha="center", va="top")

    series = [(e, TOTAL, "total")]
    if not args.total_only:
        series += [(e_pol, POLOIDAL, "poloidal"), (e_z, AXIAL, "$B_z$")]
    for y, color, name in series:
        ax.plot(t, y, color=color, lw=2.0, solid_capstyle="round", solid_joinstyle="round", zorder=3)

    # Direct labels: each line named, with its last value, at its end (in the text colour; the dot
    # carries the line's colour), and the total's peak.
    ylab = spread([y[-1] for y, c, n in series], 0.06*ax.get_ylim()[1])
    for (y, color, name), yl in zip(series, ylab):
        ax.plot(t[-1], y[-1], "o", ms=6, color=color, mec="white", mew=1.5, zorder=4, clip_on=False)
        ax.annotate("%s  %.2f" % (name, y[-1]), (t[-1], y[-1]), xytext=(t[-1] + 0.012*tmax, yl), textcoords="data",
                    ha="left", va="center", fontsize=10, color=TEXT, annotation_clip=False)
    k = int(np.argmax(e))
    ax.plot(t[k], e[k], "o", ms=6, color=TOTAL, mec="white", mew=1.5, zorder=4)
    ax.annotate("peak %.2f at t = %.0f" % (e[k], t[k]), (t[k], e[k]), xytext=(-6, 7), textcoords="offset points",
                ha="right", va="bottom", fontsize=9, color=TEXT)

    ax.set_xlabel(r"$t/t_0$")
    ax.set_ylabel(r"$E\,/\,E_B(0)$")
    fig.suptitle("Magnetic energy relative to the total at t = 0" if not args.total_only else
                 "Total magnetic energy relative to t = 0", x=0.01, ha="left", fontsize=13, color=TEXT)
    if args.note:
        ax.set_title(args.note, loc="left", fontsize=9, color=TEXT2, pad=12)
    fig.savefig(args.out, dpi=args.dpi)
    print("->", args.out)


if __name__ == "__main__":
    main()
