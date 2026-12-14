"""Plot per-step trajectories saved by eval_drawer.py --traj_dir.

Two settings of the same episode (e.g. KUKA without / with the speed limit inside the solver):
    python decision_core/plot_traj.py --a logs/traj/kuka_novbox/..._ep000.npz --b logs/traj/kuka_vbox/..._ep000.npz \
        --labels "rate-limit after" "speed limit in solver" --out figs/kuka_ep000.png
  -> top view (x-y) and side view (x-z) of the core's target (dashed) and the actual gripper (solid), handle and target
     tape marked, plus the tracking error |actual - target| over time (gripper closed = shaded).

One panel, every episode (clearest): add --paired to the --dir_a/--dir_b call below.

All episodes of two runs (distribution instead of one example):
    python decision_core/plot_traj.py --dir_a logs/traj/kuka_novbox --dir_b logs/traj/kuka_vbox \
        --labels "rate-limit after" "speed limit in solver" --out figs/kuka_cdf.png
  -> cumulative distribution of the per-step tracking error over every step of every episode, p90 / p99 marked.
"""
import argparse
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = ["#8A969C", "#106245"]                                            # grey = before, green = after (slide colours)


def load(p):
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def episode_plot(A, B, labels, out, title):
    fig = plt.figure(figsize=(15, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.28)
    ax_xy, ax_xz, ax_e = (fig.add_subplot(gs[0, i]) for i in range(3))
    for Z, lab, c in zip((A, B), labels, COL):
        if Z is None:
            continue
        tgt, tcp = Z["target"] * 1000, Z["tcp"] * 1000                 # mm
        for ax, (i, j) in ((ax_xy, (0, 1)), (ax_xz, (0, 2))):
            ax.plot(tgt[:, i], tgt[:, j], "--", color=c, lw=1.2, alpha=0.8)
            ax.plot(tcp[:, i], tcp[:, j], "-", color=c, lw=2.0, label=f"{lab} ({'success' if bool(Z['ok']) else str(Z['cause'])})")
        err = np.linalg.norm(Z["tcp"] - Z["target"], axis=1) * 1000
        ts = Z["t"] / float(Z.get("control_hz", 30))
        ax_e.plot(ts, err, color=c, lw=1.6, label=f"{lab}: p90 {np.percentile(err, 90):.1f} mm, max {err.max():.0f} mm")
        cl = Z["closed"] > 0.5                                           # shade where the gripper is closed
        if cl.any():
            ax_e.fill_between(ts, 0, 1, where=cl, color=c, alpha=0.08, transform=ax_e.get_xaxis_transform(), step="mid")
    Z0 = A if A is not None else B
    h0, pl = Z0["handle"][0] * 1000, Z0["place"] * 1000
    for ax, (i, j) in ((ax_xy, (0, 1)), (ax_xz, (0, 2))):
        ax.plot(h0[i], h0[j], "s", color="#C05010", ms=9, label="handle (start)")
        ax.plot(pl[i], pl[j], "*", color="#D4A017", ms=14, label="target tape")
        ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=0.25)
    ax_xy.set_xlabel("x [mm]"); ax_xy.set_ylabel("y [mm]"); ax_xy.set_title("Top view")
    ax_xz.set_xlabel("x [mm]"); ax_xz.set_ylabel("z [mm]"); ax_xz.set_title("Side view")
    h_, l_ = ax_xy.get_legend_handles_labels()                      # one legend under the two path views
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.33, -0.10), ncol=2, fontsize=11, frameon=False)
    ax_e.set_xlabel("time [s]"); ax_e.set_ylabel("|actual − target| [mm]"); ax_e.set_title("Tracking error (shaded: gripper closed)")
    ax_e.set_ylim(bottom=0); ax_e.grid(alpha=0.25); ax_e.legend(fontsize=10, frameon=False)
    fig.text(0.33, -0.05, "dashed = the brain's target, solid = the actual gripper", ha="center", fontsize=11, color="#595959")
    if title:
        fig.suptitle(title, fontsize=15, fontweight="bold")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight"); print("saved", out)


def cdf_plot(dirs, labels, out, title):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for dname, lab, c in zip(dirs, labels, COL):
        errs, n_ok, n = [], 0, 0
        for f in sorted(glob.glob(os.path.join(dname, "*.npz"))):
            Z = load(f); n += 1; n_ok += int(bool(Z["ok"]))
            errs.append(np.linalg.norm(Z["tcp"] - Z["target"], axis=1) * 1000)
        if not errs:
            print("no npz in", dname); continue
        e = np.sort(np.concatenate(errs)); y = np.arange(1, len(e) + 1) / len(e)
        p90, p99 = np.percentile(e, 90), np.percentile(e, 99)
        ax.plot(e, y, color=c, lw=2.2, label=f"{lab}: success {n_ok}/{n}, p90 {p90:.1f} mm, p99 {p99:.0f} mm")
        for p_, yy in ((p90, 0.90), (p99, 0.99)):
            ax.plot([p_], [yy], "o", color=c, ms=6)
    ax.set_xscale("log"); ax.set_xlabel("per-step tracking error |actual − target| [mm] (log)")
    ax.set_ylabel("fraction of steps"); ax.set_ylim(0, 1.01); ax.grid(alpha=0.25, which="both")
    ax.axhline(0.9, color="#BBBBBB", lw=0.8, ls=":"); ax.axhline(0.99, color="#BBBBBB", lw=0.8, ls=":")
    ax.legend(fontsize=10, frameon=False, loc="lower right")
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight"); print("saved", out)


def paired_plot(dirs, labels, out, title):
    """ONE panel: for every episode, the largest gap between the actual gripper and the brain's target under setting A
    (grey) and B (green), joined by a line; hollow marker = the episode failed."""
    import re
    per = []
    for dname in dirs:
        d_ = {}
        for f in sorted(glob.glob(os.path.join(dname, "*.npz"))):
            Z = load(f); ep = int(re.search(r"_ep(\d+)\.npz$", f).group(1))
            d_[ep] = (float(np.linalg.norm(Z["tcp"] - Z["target"], axis=1).max() * 1000), bool(Z["ok"]))
        per.append(d_)
    eps = sorted(set(per[0]) & set(per[1]))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, ep in enumerate(eps):
        (ea, oa), (eb, ob) = per[0][ep], per[1][ep]
        ax.plot([i, i], [ea, eb], color="#CCCCCC", lw=1.5, zorder=1)
        for e_, o_, c in ((ea, oa, COL[0]), (eb, ob, COL[1])):
            ax.scatter([i], [e_], s=90, zorder=2, color=c if o_ else "white", edgecolors=c, linewidths=2)
    for k, (lab, c) in enumerate(zip(labels, COL)):
        n_ok = sum(per[k][e][1] for e in eps)
        med = np.median([per[k][e][0] for e in eps])
        ax.scatter([], [], s=90, color=c, label=f"{lab}: success {n_ok}/{len(eps)}, median {med:.0f} mm")
    ax.scatter([], [], s=90, color="white", edgecolors="#595959", linewidths=2, label="hollow = episode failed")
    ax.set_xticks(range(len(eps))); ax.set_xticklabels([str(e) for e in eps])
    ax.set_xlabel("episode"); ax.set_ylabel("largest gap to the brain's target [mm]")
    ax.set_ylim(bottom=0); ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=11, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.18), ncol=2)
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold", pad=42)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight"); print("saved", out)


def error_plot(A, B, labels, out, title, tmax=None):
    """ONE panel, one episode, few words: gap between the actual gripper and the brain's target over time."""
    with plt.rc_context({"font.size": 17}):
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for Z, lab, c in zip((A, B), labels, COL):
            err = np.linalg.norm(Z["tcp"] - Z["target"], axis=1) * 1000
            ts = Z["t"] / float(Z.get("control_hz", 30))
            ax.plot(ts, err, color=c, lw=2.6, label=lab)
            i = int(err.argmax())                                       # peak value, written next to the peak
            ax.annotate(f"{err[i]:.0f} mm", (ts[i], err[i]), xytext=(10, -6 if err[i] > 30 else 6), textcoords="offset points",
                        color=c, fontweight="bold")
            ok = bool(Z["ok"])                                           # end of the episode: ✓ / ✗
            ax.plot(ts[-1], err[-1], "o" if ok else "X", color=c, ms=11, mew=0)
            ax.annotate("done" if ok else "failed", (ts[-1], err[-1]), xytext=(-6, 12), textcoords="offset points",
                        ha="right", color=c, fontweight="bold")
        if tmax:
            ax.set_xlim(0, tmax)
        ax.set_xlabel("time (s)"); ax.set_ylabel("gap to target (mm)")
        ax.set_ylim(bottom=0); ax.grid(alpha=0.25)
        ax.legend(frameon=False, loc="upper right")
        if title:
            ax.set_title(title, fontweight="bold")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight"); print("saved", out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", help="npz of setting A (one episode)")
    ap.add_argument("--b", help="npz of setting B (same episode)")
    ap.add_argument("--dir_a", help="directory of npz files, setting A (all episodes)")
    ap.add_argument("--dir_b", help="directory of npz files, setting B")
    ap.add_argument("--labels", nargs=2, default=["A", "B"])
    ap.add_argument("--title", default="")
    ap.add_argument("--paired", action="store_true", help="with --dir_a/--dir_b: one dot pair per episode (largest gap)")
    ap.add_argument("--error_only", action="store_true", help="with --a/--b: only the tracking gap over time (one panel)")
    ap.add_argument("--tmax", type=float, default=None, help="--error_only: show only the first TMAX seconds")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.paired:
        paired_plot([a.dir_a, a.dir_b], a.labels, a.out, a.title)
    elif a.dir_a or a.dir_b:
        cdf_plot([d for d in (a.dir_a, a.dir_b) if d], a.labels, a.out, a.title)
    elif a.error_only:
        error_plot(load(a.a), load(a.b), a.labels, a.out, a.title, a.tmax)
    else:
        episode_plot(load(a.a) if a.a else None, load(a.b) if a.b else None, a.labels, a.out, a.title)