"""Figures for the v1 task: (1) the schematic with the CORRECTED Stefan condition, (2) one trajectory each of
bang-bang, the model-aware PID and a constant action, on the same initial condition.

The schematic is the submitted figure, regenerated from the submitted drawing code with one change: the printed
Stefan condition (K1 u_x + K2 v_x) is replaced by the correct -K1 u_x + K2 v_x.
"""
import inspect
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _preview  # noqa: F401  (optional PNG previews when STEFAN_PREVIEW_DIR is set)
from stefan_rl import legacy_v1

lg = legacy_v1.load()
FIG = os.path.join(HERE, "..", "paper", "figures")
OLD = r"$\rho\lambda\,\dot{s}=K_1u_x(s^-)+K_2v_x(s^+)$"
NEW = r"$\rho\lambda\,\dot{s}=-K_1u_x(s^-)+K_2v_x(s^+)$"


def schematic():
    src = inspect.getsource(lg.figure_schematic)
    assert OLD in src, "submitted schematic label not found"
    ns = lg.__dict__
    exec(src.replace(OLD, NEW), ns)
    ns["figure_schematic"](os.path.join(FIG, "fig_schematic.pdf"))


def trajectories():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.dpi": 300})
    seed = 9_000_000
    # (name, colour, controller, line width, dashes) -- the PID is drawn last and dashed because it coincides with the constant
    runs = [("Bang-bang (no model)", "#CC79A7", lg.bang_bang, 1.3, "-"),
            ("Constant action 7 (q = 2.225)", "#D55E00", lambda o, s, rng, eps: 7, 2.6, "-"),
            ("PID with feed-forward q* (fresh controller)", "#0072B2", lg.PIDController().act, 1.2, (0, (3, 2)))]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.0, 1.0]})
    for name, col, fn, lw, ls in runs:
        _, _, _, st, qt = lg.run_episode(fn, seed=seed, eps=0.0)
        t = np.arange(len(st)) * lg.DT
        axes[0].plot(t, st, color=col, lw=lw, ls=ls, label=name)
        axes[1].plot(t[-len(qt):][-60:], np.abs(np.array(st[1:])[-60:] - lg.ST), color=col, lw=lw, ls=ls)
    ax = axes[0]
    ax.axhline(lg.ST, color="k", lw=0.7, ls="--")
    ax.fill_between([0, 6.0], lg.ST - lg.EPS_DONE, lg.ST + lg.EPS_DONE, color="0.85", lw=0)
    ax.set_xlabel("Time"); ax.set_ylabel("Interface position s(t)"); ax.set_xlim(0, 6.0)
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)
    ax = axes[1]
    ax.axhline(lg.EPS_DONE, color="k", lw=0.7, ls="--")
    ax.set_yscale("log"); ax.set_ylim(5e-4, 0.1)
    ax.set_xlabel("Time (last 60 steps)"); ax.set_ylabel("|s(t) - s*|")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_v1_trajectories.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    schematic()
    trajectories()
    print("wrote paper/figures/fig_schematic.pdf and fig_v1_trajectories.pdf")
