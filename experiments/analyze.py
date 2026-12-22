"""Turn results/*.csv into the numbers (results/summary.json), LaTeX tables and figures used in the paper.

    python experiments/analyze.py --section audit|es|v2|all

Statistics used throughout
  * unit of replication = training seed (never checkpoint or evaluation episode);
  * per-seed value = mean of the last three checkpoints (the submitted protocol), greedy evaluation unless stated;
  * 95 % CI = percentile bootstrap over seeds (10,000 resamples); with n = 10 these intervals are wide on purpose;
  * between-arm comparison = Fisher exact test on "seed succeeded" (per-seed SR >= 0.8) counts, plus Mann-Whitney U
    on the per-seed success rates; no multiple-comparison correction (all p-values are descriptive).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import _preview  # noqa: F401  (optional PNG previews when STEFAN_PREVIEW_DIR is set)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "paper", "figures")
TAB = os.path.join(HERE, "..", "paper", "tables")

# Okabe-Ito palette (colour-blind safe); one colour per entity across all figures
C = dict(rf="#D55E00", rf_noeps="#E69F00", ppo="#0072B2", linear="#7F7F7F", es_m="#56B4E9", es_g="#009E73",
         pi="#CC79A7", ref="#444444")


def boot_ci(v, n=10000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return (np.nan, np.nan)
    b = np.random.default_rng(seed).choice(v, (n, len(v))).mean(axis=1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def summarize(v):
    v = np.asarray(v, float)
    lo, hi = boot_ci(v)
    return dict(mean=float(v.mean()), sd=float(v.std()), lo=float(lo), hi=float(hi), n=int(len(v)),
                n_ok=int((v >= 0.8).sum()), values=[float(x) for x in v])


def compare(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ka, kb = int((a >= 0.8).sum()), int((b >= 0.8).sum())
    p_f = stats.fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1]
    p_u = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
    return dict(fisher_p=float(p_f), mwu_p=float(p_u))


def per_seed(df, col, upto=None, **flt):
    d = df
    for k, v in flt.items():
        d = d[d[k] == v]
    if upto is not None:
        d = d[d["episodes"] <= upto]
    out = {}
    for seed, g in d.groupby("seed"):
        g = g.sort_values("episodes")
        out[int(seed)] = float(g[col].iloc[-3:].mean())
    return out


def vec(d, seeds=None):
    ks = sorted(d) if seeds is None else [s for s in seeds if s in d]
    return np.array([d[k] for k in ks])


# --------------------------------------------------------------------------------------------- audit
SUBMITTED = {   # numbers printed in the submitted manuscript (Table 2), mean, sd
    8: dict(rf=(0.697, 0.120), ppo=(1.000, 0.000)), 16: dict(rf=(0.800, 0.400), ppo=(1.000, 0.000)),
    32: dict(rf=(0.210, 0.397), ppo=(0.933, 0.249)), 64: dict(rf=(0.000, 0.000), ppo=(1.000, 0.000)),
}
BRIDGE_LABELS = [   # (config, hidden, label, family)
    ("RF_SUBMITTED", "REINFORCE (epsilon-greedy, lr 3e-3)", "REINFORCE"),
    ("RF_noeps", "REINFORCE without epsilon-greedy", "REINFORCE"),
    ("RF_lr3e-4", "REINFORCE with lr 3e-4", "REINFORCE"),
    ("RF_lr1e-3", "REINFORCE with lr 1e-3", "REINFORCE"),
    ("PG_std_noclip_1ep", "Batch of 16, 1 step, no critic, no clipping", "batch"),
    ("PG_std_noclip_4ep", "Batch of 16, 4 epochs, no critic, no clipping", "batch"),
    ("PG_std_clip_4ep", "PPO without critic (clipping kept)", "batch"),
    ("PG_gae_noclip_4ep", "PPO without clipping (critic kept)", "batch"),
    ("PPO_SUBMITTED", "PPO (critic, GAE, clipping)", "PPO"),
    ("PG_gae_clip_1ep", "PPO with 1 epoch instead of 4", "PPO"),
    ("PG_gae_clip_4ep_b4", "PPO with batch of 4 instead of 16", "PPO"),
    ("PG_gae_clip_noent", "PPO without entropy bonus", "PPO"),
]


def audit(summary):
    diag = pd.read_csv(os.path.join(RES, "audit_diag.csv"))
    bridge = pd.read_csv(os.path.join(RES, "audit_bridge.csv"))
    const = pd.read_csv(os.path.join(RES, "audit_constant.csv"))
    out = {}
    out["constant"] = const.to_dict(orient="records")
    cl = pd.read_csv(os.path.join(RES, "audit_classical.csv"))
    out["classical"] = {r.method: dict(success=float(r.success), mae=float(r.mae)) for r in cl.itertuples()}
    out["const_best"] = dict(success=float(const.success.max()), mae=float(const.loc[const.success.idxmax(), "mae"]))
    pr = pd.read_csv(os.path.join(RES, "audit_pid_reset.csv"))
    out["pid_reset"] = dict(carried=dict(success=float(pr.success[0]), mae=float(pr.mae[0])),
                            fresh=dict(success=float(pr.success[1]), mae=float(pr.mae[1])))

    # --- replication of the submitted width ablation + corrected protocol (10 seeds)
    rows = {}
    for h in (8, 16, 32, 64):
        r = {}
        rf = diag[(diag.method == "rf") & (diag.hidden == h)]
        pp = diag[(diag.method == "ppo") & (diag.hidden == h)]
        a = per_seed(rf, "sampled_SR", upto=600)
        r["rf600_samp_s04"] = summarize(vec(a, range(5)))
        r["rf600_samp"] = summarize(vec(a))
        r["rf1200_samp"] = summarize(vec(per_seed(rf, "sampled_SR", upto=1200)))
        r["rf1200_greedy"] = summarize(vec(per_seed(rf, "greedy_SR", upto=1200)))
        r["ppo_greedy_s04"] = summarize(vec(per_seed(pp, "greedy_SR"), range(5)))
        r["ppo_greedy"] = summarize(vec(per_seed(pp, "greedy_SR")))
        r["ppo_sampled"] = summarize(vec(per_seed(pp, "sampled_SR")))
        r["cmp_rf1200g_vs_ppo"] = compare(vec(per_seed(rf, "greedy_SR", upto=1200)), vec(per_seed(pp, "greedy_SR")))
        rows[h] = r
    lin = diag[(diag.method == "rf") & (diag.hidden == 0)]
    rows["linear"] = dict(rf600_samp=summarize(vec(per_seed(lin, "sampled_SR", upto=600))),
                          rf1200_samp=summarize(vec(per_seed(lin, "sampled_SR", upto=1200))),
                          rf1200_greedy=summarize(vec(per_seed(lin, "greedy_SR", upto=1200))))
    out["width"] = {str(k): v for k, v in rows.items()}
    out["submitted"] = {str(k): v for k, v in SUBMITTED.items()}

    # --- bridge ablation
    br = {}
    for h in (64, 32):
        rf_sub = per_seed(diag[(diag.method == "rf") & (diag.hidden == h)], "greedy_SR", upto=1200)
        pp_sub = per_seed(diag[(diag.method == "ppo") & (diag.hidden == h)], "greedy_SR")
        cell = {"RF_SUBMITTED": rf_sub, "PPO_SUBMITTED": pp_sub}
        for cfg in bridge.config.unique():
            sub = bridge[(bridge.config == cfg) & (bridge.hidden == h)]
            if len(sub):
                cell[cfg] = per_seed(sub, "greedy_SR")
        br[str(h)] = {k: summarize(vec(v)) for k, v in cell.items()}
        br[str(h)]["_cmp_vs_submitted_rf"] = {k: compare(vec(v), vec(rf_sub)) for k, v in cell.items()}
        br[str(h)]["_cmp_vs_submitted_ppo"] = {k: compare(vec(v), vec(pp_sub)) for k, v in cell.items()}
    out["bridge"] = br

    # --- grid (only if the stage has been run)
    gpath = os.path.join(RES, "audit_grid.csv")
    if os.path.exists(gpath):
        grid = pd.read_csv(gpath)
        g = {}
        for (cfg, h), sub in grid.groupby(["config", "hidden"]):
            g[f"{cfg}|{h}"] = summarize(vec(per_seed(sub, "greedy_SR")))
        out["grid"] = g
        for key, s in g.items():                       # RF_noeps at the narrow widths feeds the width figure
            cfg, h = key.split("|")
            if cfg == "RF_noeps":
                out["bridge"].setdefault(h, {})["RF_noeps"] = s

    # --- 30-seed confirmation of the three arms that carry the central claim (h = 64)
    xd, xb = os.path.join(RES, "audit_diag_extra.csv"), os.path.join(RES, "audit_bridge_extra.csv")
    if os.path.exists(xd) and os.path.exists(xb):
        dd = pd.concat([diag, pd.read_csv(xd)]); bb = pd.concat([bridge, pd.read_csv(xb)])
        arms = {
            "RF_SUBMITTED": per_seed(dd[(dd.method == "rf") & (dd.hidden == 64)], "greedy_SR", upto=1200),
            "RF_noeps": per_seed(bb[(bb.config == "RF_noeps") & (bb.hidden == 64)], "greedy_SR"),
            "PPO_SUBMITTED": per_seed(dd[(dd.method == "ppo") & (dd.hidden == 64)], "greedy_SR"),
        }
        out["extra30"] = {k: summarize(vec(v)) for k, v in arms.items()}
        out["extra30"]["cmp_noeps_vs_rf"] = compare(vec(arms["RF_noeps"]), vec(arms["RF_SUBMITTED"]))
        out["extra30"]["cmp_noeps_vs_ppo"] = compare(vec(arms["RF_noeps"]), vec(arms["PPO_SUBMITTED"]))
        out["extra30"]["cmp_ppo_vs_rf"] = compare(vec(arms["PPO_SUBMITTED"]), vec(arms["RF_SUBMITTED"]))
    summary["audit"] = out
    audit_figures(out, diag, bridge)
    audit_tables(out)


def audit_figures(out, diag, bridge):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300})
    os.makedirs(FIG, exist_ok=True)
    widths = [8, 16, 32, 64]
    rng = np.random.default_rng(1)

    # ---- Figure: width ablation, submitted vs corrected
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ser = [("rf1200_greedy", "REINFORCE (epsilon-greedy)", C["rf"], "s", -0.07),
           ("ppo_greedy", "PPO", C["ppo"], "o", 0.07)]
    for key, label, col, mk, dx in ser:
        xs = np.arange(4) + dx
        m = [out["width"][str(h)][key]["mean"] for h in widths]
        lo = [out["width"][str(h)][key]["lo"] for h in widths]
        hi = [out["width"][str(h)][key]["hi"] for h in widths]
        for i, h in enumerate(widths):
            v = out["width"][str(h)][key]["values"]
            ax.scatter(xs[i] + rng.uniform(-0.04, 0.04, len(v)), v, s=6, color=col, alpha=0.25, linewidths=0)
        ax.errorbar(xs, m, yerr=[np.array(m) - lo, np.array(hi) - m], color=col, marker=mk, ms=4, lw=1.2, capsize=2,
                    label=label)
    if "RF_noeps" in out["bridge"]["64"]:
        pts = []
        for h in widths:
            b = out["bridge"].get(str(h), {})
            pts.append(b.get("RF_noeps"))
        xs = [i for i, p in enumerate(pts) if p]
        ax.errorbar(np.array(xs), [pts[i]["mean"] for i in xs],
                    yerr=[[pts[i]["mean"] - pts[i]["lo"] for i in xs], [pts[i]["hi"] - pts[i]["mean"] for i in xs]],
                    color=C["rf_noeps"], marker="^", ms=4, lw=1.2, capsize=2, ls="--",
                    label="REINFORCE without epsilon-greedy (only change)")
    ax.axhline(1.0, color=C["ref"], lw=0.8, ls=":")
    ax.text(3.45, 1.015, "constant action 7: 1.00", ha="right", va="bottom", fontsize=6.5, color=C["ref"])
    ax.set_xticks(range(4)); ax.set_xticklabels(widths)
    ax.set_xlabel("Hidden units per layer"); ax.set_ylabel("Success rate (greedy evaluation)")
    ax.set_ylim(-0.05, 1.12); ax.set_xlim(-0.4, 3.45)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=6.5, ncol=1,
              borderaxespad=0.2, handlelength=2.2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_width_ablation.pdf"), bbox_inches="tight"); plt.close(fig)

    # ---- Figure: bridge ablation (h = 64 and h = 32)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True, gridspec_kw={"width_ratios": [1.0, 0.62]})
    fam_col = {"REINFORCE": C["rf"], "batch": C["ref"], "PPO": C["ppo"]}
    labels = [(c, l, f) for c, l, f in BRIDGE_LABELS if c in out["bridge"]["64"]]   # one row set for both panels
    for ax, h in zip(axes, ("64", "32")):
        for i, (cfg, label, fam) in enumerate(labels):
            y = len(labels) - 1 - i
            if cfg not in out["bridge"][h]:
                ax.text(0.5, y, "not run", ha="center", va="center", fontsize=6, color="0.6")
                continue
            s = out["bridge"][h][cfg]
            ax.scatter(s["values"], y + rng.uniform(-0.14, 0.14, len(s["values"])), s=7, color=fam_col[fam], alpha=0.35,
                       linewidths=0)
            ax.errorbar([s["mean"]], [y], xerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]], color=fam_col[fam],
                        marker="D", ms=4, capsize=2, lw=1.2)
        ax.set_xlim(-0.05, 1.08); ax.set_xlabel("Success rate per seed (greedy)")
        ax.set_title(f"{h} hidden units", loc="left", fontsize=8)
        ax.axvline(1.0, color=C["ref"], lw=0.6, ls=":")
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels([l for _, l, _ in labels][::-1], fontsize=6.5)
    axes[0].set_ylim(-0.7, len(labels) - 0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_bridge.pdf")); plt.close(fig)


def fmt(s, d=2):
    return f"{s['mean']:.{d}f} [{s['lo']:.{d}f}, {s['hi']:.{d}f}]"


def audit_tables(out):
    os.makedirs(TAB, exist_ok=True)
    # constant-action table
    with open(os.path.join(TAB, "tab_constant.tex"), "w") as f:
        f.write("\\begin{tabular}{rrrcc}\n\\toprule\nAction & $q$ & $s_{eq}(q)$ & Success rate & Mean abs.\\ error \\\\\n\\midrule\n")
        for r in out["constant"]:
            f.write(f"{int(r['action'])} & {r['q']:.3f} & {r['s_eq']:.4f} & {r['success']:.3f} & {r['mae']:.4f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    # replication table
    with open(os.path.join(TAB, "tab_width.tex"), "w") as f:
        f.write("\\begin{tabular}{rccccc}\n\\toprule\n & \\multicolumn{3}{c}{REINFORCE} & \\multicolumn{2}{c}{PPO} \\\\\n"
                "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n$h$ & 600 ep., sampled & 1,200 ep., sampled & 1,200 ep., greedy & greedy & sampled \\\\\n\\midrule\n")
        for h in (8, 16, 32, 64):
            w = out["width"][str(h)]
            f.write(f"{h} & {fmt(w['rf600_samp'])} & {fmt(w['rf1200_samp'])} & {fmt(w['rf1200_greedy'])} & "
                    f"{fmt(w['ppo_greedy'])} & {fmt(w['ppo_sampled'])} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def _fmt_value(key, v):
    if isinstance(v, bool):
        return [("", str(v))]
    if isinstance(v, int):
        return [("", str(v))]
    if isinstance(v, float):
        if key.endswith("_p"):
            return [("", "$<$0.001" if v < 0.001 else f"{v:.3f}")]
        return [("", f"{v:.3f}"), (".2", f"{v:.2f}"), (".4", f"{v:.4f}")]
    return []


def numbers_tex(summary, path):
    """Flatten summary.json into \\N{key} macros so that every number in the paper text comes from results/."""
    lines = ["% Generated by experiments/analyze.py -- do not edit by hand.",
             "\\makeatletter",
             "\\newcommand{\\N}[1]{\\@ifundefined{num@#1}{\\textbf{??}}{\\csname num@#1\\endcsname}}"]

    def walk(prefix, obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("values", "rows"):
                    continue
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        elif isinstance(obj, list):
            return
        else:
            for suffix, text in _fmt_value(prefix, obj):
                lines.append(f"\\expandafter\\def\\csname num@{prefix}{suffix}\\endcsname{{{text}}}")

    walk("", summary)
    lines.append("\\makeatother")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="all", choices=["audit", "es", "v2", "all"])
    a = ap.parse_args()
    path = os.path.join(RES, "summary.json")
    summary = json.load(open(path)) if os.path.exists(path) else {}
    if a.section in ("audit", "all"):
        audit(summary)
    if a.section in ("es", "all") and os.path.exists(os.path.join(RES, "es_budget.csv")):
        from analyze_es_v2 import es_section
        es_section(summary)
    if a.section in ("v2", "all") and os.path.exists(os.path.join(RES, "v2_runs.csv")):
        from analyze_es_v2 import v2_section
        v2_section(summary)
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    numbers_tex(summary, os.path.join(HERE, "..", "paper", "numbers.tex"))
    print("wrote results/summary.json and paper/numbers.tex")


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
