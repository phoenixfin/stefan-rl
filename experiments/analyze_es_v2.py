"""ES and Stefan-Track sections of experiments/analyze.py (kept separate to keep that file short)."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from analyze import C, FIG, RES, TAB, boot_ci, summarize


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300})
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    return plt


# ------------------------------------------------------------------------------------------------ ES
def es_section(summary):
    plt = _setup()
    bud = pd.read_csv(os.path.join(RES, "es_budget.csv"))
    sat = pd.read_csv(os.path.join(RES, "es_saturation.csv"))
    const = pd.read_csv(os.path.join(RES, "audit_constant.csv"))
    const_mae = const["mae"].to_numpy()
    out = {"budget": {}, "saturation": {}}
    widths = sorted(bud.hidden.unique())
    for h in widths:
        cell = {}
        for b in ("matched", "generous"):
            d = bud[(bud.hidden == h) & (bud.budget == b)].sort_values("seed")
            cell[b] = summarize(d.SR.to_numpy())
            cell[b]["mae_mean"] = float(d.MAE.mean())
        m = bud[(bud.hidden == h) & (bud.budget == "matched")].sort_values("seed")
        g = bud[(bud.hidden == h) & (bud.budget == "generous")].sort_values("seed")
        same = (np.abs(m.SR.to_numpy() - g.SR.to_numpy()) < 1e-12) & (np.abs(m.MAE.to_numpy() - g.MAE.to_numpy()) < 1e-9)
        cell["n_identical_outcome_between_budgets"] = int(same.sum())
        cell["n_seeds"] = int(len(m))
        out["budget"][str(h)] = cell
    # how many learned-policy outcomes coincide with the outcome of SOME constant-action policy?
    tol = 2e-5                      # audit_constant.csv stores errors rounded to 5 decimals; distinct outcomes differ by >> tol
    def is_const(mae): return bool((np.abs(const_mae - mae) < tol).any())
    flags = np.array([is_const(x) for x in bud.MAE.to_numpy()])
    out["share_outcomes_equal_to_a_constant_policy"] = float(flags.mean())
    out["n_outcomes"] = int(len(flags))
    succ = bud[bud.SR >= 0.999].MAE.to_numpy()
    out["n_successful_outcomes"] = int(len(succ))
    out["share_success_outcomes_equal_to_const7"] = float(np.mean([abs(x - const_mae[7]) < tol for x in succ]))
    out["n_success_equal_const7"] = int(sum(abs(x - const_mae[7]) < tol for x in succ))
    fail = bud[bud.SR <= 0.001].MAE.to_numpy()
    out["n_failed_outcomes"] = int(len(fail))
    out["share_failed_outcomes_equal_to_a_constant"] = float(np.mean([is_const(x) for x in fail])) if len(fail) else None
    out["n_failed_equal_a_constant"] = int(sum(is_const(x) for x in fail))
    out["n_partial_outcomes"] = int(((bud.SR > 0.001) & (bud.SR < 0.999)).sum())
    # saturation diagnostic (generation 30 vs 150 of one 150-generation, population-40 run)
    sat["pattern"] = np.where(~sat.identical_outcome, "different outcome",
                              np.where(sat.grid_agreement >= 0.95, "identical everywhere", "identical on trajectory only"))
    out["saturation"] = dict(
        n=int(len(sat)), n_identical=int(sat.identical_outcome.sum()),
        n_identical_everywhere=int(((sat.pattern == "identical everywhere")).sum()),
        n_on_trajectory_only=int(((sat.pattern == "identical on trajectory only")).sum()),
        mean_dtheta=float(sat.dtheta.mean()),
        on_traj_agreement_when_identical=[float(x) for x in sat[sat.identical_outcome].on_trajectory_agreement],
        on_traj_agreement_when_different=[float(x) for x in sat[~sat.identical_outcome].on_trajectory_agreement],
        rows=sat.to_dict(orient="records"))
    summary["es"] = out

    # ---- figure
    rng = np.random.default_rng(2)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    for b, col, dx, mk in (("matched", C["es_m"], -0.09, "o"), ("generous", C["es_g"], 0.09, "s")):
        xs = np.arange(len(widths)) + dx
        m = [out["budget"][str(h)][b]["mean"] for h in widths]
        lo = [out["budget"][str(h)][b]["lo"] for h in widths]
        hi = [out["budget"][str(h)][b]["hi"] for h in widths]
        for i, h in enumerate(widths):
            v = out["budget"][str(h)][b]["values"]
            ax.scatter(xs[i] + rng.uniform(-0.04, 0.04, len(v)), v, s=6, color=col, alpha=0.3, linewidths=0)
        lab = "1,200 episodes (population 40)" if b == "matched" else "15,000 episodes (population 100)"
        ax.errorbar(xs, m, yerr=[np.array(m) - lo, np.array(hi) - m], color=col, marker=mk, ms=4, lw=1.2, capsize=2,
                    label=lab)
    ax.set_xticks(range(len(widths))); ax.set_xticklabels(widths)
    ax.set_xlabel("Hidden units per layer"); ax.set_ylabel("Success rate (100 evaluation episodes)")
    ax.set_ylim(-0.05, 1.12)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=6.5, borderaxespad=0.2)
    ax = axes[1]
    ident = sat.identical_outcome.to_numpy()
    jit = rng.uniform(-0.012, 0.012, (2, len(sat)))
    ax.scatter(sat.grid_agreement[ident] + jit[0][ident], sat.on_trajectory_agreement[ident] + jit[1][ident], s=22,
               color=C["es_g"], label="same outcome at generation 30 and 150")
    ax.scatter(sat.grid_agreement[~ident] + jit[0][~ident], sat.on_trajectory_agreement[~ident] + jit[1][~ident], s=22,
               facecolor="none", edgecolor=C["rf"], label="different outcome")
    ax.set_xlabel("Action agreement on 50 states spanning the domain")
    ax.set_ylabel("Action agreement on visited states")
    ax.set_xlim(-0.06, 1.06); ax.set_ylim(-0.06, 1.06)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=6.5, borderaxespad=0.2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_es.pdf"), bbox_inches="tight"); plt.close(fig)

    with open(os.path.join(TAB, "tab_es.tex"), "w") as f:
        f.write("\\begin{tabular}{rcccc}\n\\toprule\n$h$ & 1,200 episodes & 15,000 episodes & seeds with identical outcome & mean abs.\\ error (1,200 / 15,000) \\\\\n\\midrule\n")
        for h in widths:
            c = out["budget"][str(h)]
            f.write(f"{h} & {c['matched']['mean']:.2f} [{c['matched']['lo']:.2f}, {c['matched']['hi']:.2f}] & "
                    f"{c['generous']['mean']:.2f} [{c['generous']['lo']:.2f}, {c['generous']['hi']:.2f}] & "
                    f"{c['n_identical_outcome_between_budgets']}/{c['n_seeds']} & {c['matched']['mae_mean']:.4f} / {c['generous']['mae_mean']:.4f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------------------------------ Stefan-Track
V2_LABELS = {
    "PPO_MLP64": "PPO, MLP 64", "PPO_MLP16": "PPO, MLP 16", "PPO_linear": "PPO, linear",
    "PPO_MLP64_nocritic": "PPO without critic, MLP 64", "PPO_MLP64_noclip": "PPO without clipping, MLP 64",
    "REINFORCE_MLP64": "REINFORCE (on-policy), MLP 64", "REINFORCE_MLP16": "REINFORCE (on-policy), MLP 16",
    "REINFORCE_linear": "REINFORCE (on-policy), linear",
    "PPO_MLP64_integral": "PPO, MLP 64 + integral feature", "PPO_linear_integral": "PPO, linear + integral feature",
}
V2_COLORS = {"PPO_MLP64": C["ppo"], "PPO_MLP16": "#6AA6D6", "PPO_linear": C["linear"], "PPO_MLP64_nocritic": "#8FB8DE",
             "PPO_MLP64_noclip": "#B3CDE8", "REINFORCE_MLP64": C["rf"], "REINFORCE_MLP16": "#E88F5F",
             "REINFORCE_linear": "#F1B896", "PPO_MLP64_integral": C["es_g"], "PPO_linear_integral": "#66C2A5"}


def v2_section(summary):
    plt = _setup()
    runs = pd.read_csv(os.path.join(RES, "v2_runs.csv"))
    curves = pd.read_csv(os.path.join(RES, "v2_curves.csv"))
    for tag in ("_integral",):
        p = os.path.join(RES, f"v2_runs{tag}.csv")
        if os.path.exists(p):
            runs = pd.concat([runs, pd.read_csv(p)]); curves = pd.concat([curves, pd.read_csv(os.path.join(RES, f"v2_curves{tag}.csv"))])
    base = json.load(open(os.path.join(RES, "v2_baselines.json")))
    slug = {"constant (mid)": "constant", "constant (best level, hindsight)": "constant_best", "bang-bang": "bangbang",
            "PI[none]": "pi_none", "PI[nominal]": "pi_nominal",
            "PI[oracle]": "pi_oracle", "open-loop nominal feed-forward": "openloop"}
    out = {"baselines": base["results"], "methods": {},
           "baseline": {slug[r["method"]]: {k: v for k, v in r.items() if k != "method"} for r in base["results"]},
           "gains": {slug[k]: v for k, v in base["tuned_gains"].items() if k in slug}}
    ref = runs[runs.method == "PPO_MLP64"].sort_values("seed").success.to_numpy()
    for m, g in runs.groupby("method"):
        g = g.sort_values("seed")
        s = summarize(g.success.to_numpy()); t = summarize(g.tail_err.to_numpy())
        out["methods"][m] = dict(success=s, tail_err=t,
                                 vs_ppo_mlp64_mwu_p=float(stats.mannwhitneyu(g.success.to_numpy(), ref).pvalue) if m != "PPO_MLP64" else None)
    summary["v2"] = out

    order = [m for m in V2_LABELS if m in out["methods"]]
    # ---- table
    pi = next(r for r in base["results"] if r["method"] == "PI[none]")
    with open(os.path.join(TAB, "tab_v2.tex"), "w") as f:
        f.write("\\begin{tabular}{lcc}\n\\toprule\nController & Success rate & Settled tracking error \\\\\n\\midrule\n")
        for r in base["results"]:
            name = {"constant (mid)": "Constant mid-range control",
                    "constant (best level, hindsight)": "Best constant level (chosen in hindsight)", "bang-bang": "Bang-bang",
                    "PI[none]": "PI, no model (tuned)", "PI[nominal]": "PI + nominal feed-forward (tuned)",
                    "PI[oracle]": "PI + oracle feed-forward (tuned)",
                    "open-loop nominal feed-forward": "Open-loop nominal feed-forward"}[r["method"]]
            f.write(f"{name} & {r['success']:.3f} & {r['tail_err']:.4f} \\\\\n")
        f.write("\\midrule\n")
        for m in order:
            s, t = out["methods"][m]["success"], out["methods"][m]["tail_err"]
            f.write(f"{V2_LABELS[m]} & {s['mean']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}] & {t['mean']:.4f} [{t['lo']:.4f}, {t['hi']:.4f}] \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- figure: learning curves + final per-seed success
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"width_ratios": [1.0, 1.0]})
    ax = axes[0]
    ends = {}
    for m in order:
        cur = curves[curves.method == m].groupby("episodes").success.agg(["mean"]).reset_index()
        ax.plot(cur.episodes, cur["mean"], color=V2_COLORS[m], lw=1.4)
        ends[m] = (cur.episodes.iloc[-1], cur["mean"].iloc[-1])
    # direct labels at the right end, pushed apart so that they do not overlap
    ys = {m: ends[m][1] for m in order}
    ranked = sorted(order, key=lambda k: ys[k])
    gap = 0.058
    for a, b in zip(ranked[:-1], ranked[1:]):
        if ys[b] - ys[a] < gap:
            ys[b] = ys[a] + gap
    for m in order:
        ax.annotate(V2_LABELS[m], xy=ends[m], xytext=(ends[m][0] + 250, ys[m]), color=V2_COLORS[m], fontsize=6,
                    va="center", arrowprops=dict(arrowstyle="-", color=V2_COLORS[m], lw=0.5, shrinkA=0, shrinkB=1))
    ax.axhline(pi["success"], color=C["pi"], lw=1.0, ls="--")
    ax.text(30, pi["success"] - 0.03, "tuned PI, no model", color=C["pi"], fontsize=6.5, va="top")
    ax.set_xlim(0, 8200); ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel("Training episodes"); ax.set_ylabel("Success rate (mean of 10 seeds)")
    ax = axes[1]
    for i, m in enumerate(order):
        v = out["methods"][m]["success"]["values"]
        y = len(order) - 1 - i
        ax.scatter(v, y + rng.uniform(-0.14, 0.14, len(v)), s=7, color=V2_COLORS[m], alpha=0.5, linewidths=0)
        s = out["methods"][m]["success"]
        ax.errorbar([s["mean"]], [y], xerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]], color=V2_COLORS[m], marker="D", ms=4,
                    capsize=2, lw=1.2)
    ax.axvline(pi["success"], color=C["pi"], lw=1.0, ls="--")
    ax.text(pi["success"] - 0.01, len(order) - 0.35, "tuned PI, no model", color=C["pi"], fontsize=6.5, ha="right", va="bottom")
    ax.set_yticks(range(len(order))); ax.set_yticklabels([V2_LABELS[m] for m in order][::-1], fontsize=6.5)
    ax.set_ylim(-0.6, len(order) - 0.1 + 0.45)
    ax.set_xlim(-0.02, 1.06); ax.set_xlabel("Final success rate per seed (greedy, 200 episodes)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_v2.pdf"), bbox_inches="tight"); plt.close(fig)
