#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures directly from verified results/ artifacts."""
from __future__ import annotations

import gzip
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import cellgemma_runner as runner
import safety_and_rank as sr

RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling (colorblind-safe Okabe-Ito palette)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#0072B2"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GRAY = "#7F7F7F"
DARK = "#222222"


def _partial_pearson_df(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Partial Pearson r controlling for z with exact df = n - 3."""
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = len(x) - 3
    t_stat = r * np.sqrt(df / max(1e-15, 1.0 - r * r))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    return r, p_val


def make_fig1() -> None:
    bm = json.loads((RESULTS_DIR / "benchmark_metrics.json").read_text(encoding="utf-8"))
    joined = pd.read_csv(RESULTS_DIR / "benchmark_l1000_joined.csv")
    bm_raw = pd.DataFrame(
        [json.loads(l) for l in (RESULTS_DIR / "benchmark_l1000_mcf7.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    )
    bm_raw["n_degs"] = bm_raw["n_up_genes"] + bm_raw["n_down_genes"]
    joined = joined.merge(bm_raw[["inchikey", "n_degs"]], on="inchikey", how="left")
    nz = joined[joined["cg_erbb2_srr"] != 0.0].copy()
    sparsity_pct = (1.0 - len(nz) / len(joined)) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Benchmark comparison (Spearman rho with 95% CIs)
    labels = [
        "B0: Mean-Shift",
        "B1: ECFP4 Ridge",
        "B2: MOA-Mean",
        "CellGemma S1\n(all n=400)",
        "CellGemma S2\n(all n=400)",
        f"CellGemma S1\n(non-zero n={len(nz)})",
        f"CellGemma S2\n(non-zero n={len(nz)})",
    ]
    rhos = [
        bm["B0_mean_shift"]["spearman_rho"],
        bm["B1_morgan_ridge"]["spearman_rho"],
        bm["B2_moa_mean"]["spearman_rho"],
        bm["CellGemma_Stage1_SRR_L1000"]["spearman_rho"],
        bm["CellGemma_Stage2_LFC_L1000"]["spearman_rho"],
        float(stats.spearmanr(nz["ERBB2_modz"], nz["cg_erbb2_srr"])[0]),
        float(stats.spearmanr(nz["ERBB2_modz"], nz["cg_erbb2_lfc"])[0]),
    ]
    # Bootstrap 95% CI for conditional n=86
    rng = np.random.default_rng(20515)
    cond_cis = []
    for col in ("cg_erbb2_srr", "cg_erbb2_lfc"):
        yt = nz["ERBB2_modz"].values
        yp = nz[col].values
        boots = []
        for _ in range(1000):
            idx = rng.integers(0, len(yt), len(yt))
            boots.append(float(stats.spearmanr(yt[idx], yp[idx])[0]))
        cond_cis.append([float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))])

    cis = [
        bm["B0_mean_shift"]["spearman_ci95"],
        bm["B1_morgan_ridge"]["spearman_ci95"],
        bm["B2_moa_mean"]["spearman_ci95"],
        bm["CellGemma_Stage1_SRR_L1000"]["spearman_ci95"],
        bm["CellGemma_Stage2_LFC_L1000"]["spearman_ci95"],
        cond_cis[0],
        cond_cis[1],
    ]
    colors = [GRAY, ORANGE, ORANGE, BLUE, BLUE, GREEN, GREEN]
    y_pos = np.arange(len(labels))
    xerr_low = [max(0.0, r - c[0]) for r, c in zip(rhos, cis)]
    xerr_hi = [max(0.0, c[1] - r) for r, c in zip(rhos, cis)]

    ax1.barh(y_pos, rhos, xerr=[xerr_low, xerr_hi], color=colors, alpha=0.88, capsize=3, height=0.62, edgecolor=DARK, linewidth=0.5)
    ax1.axvline(0.0, color=DARK, linewidth=0.8, linestyle="--")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Spearman rank correlation $\\rho$ (95% bootstrap CI)")
    ax1.set_title("(a) L1000 MCF-7 ERBB2 Benchmark (400 unseen-scaffold drugs)")
    ax1.set_xlim(-0.04, 0.48)
    for i, (r, c) in enumerate(zip(rhos, cis)):
        ax1.text(c[1] + 0.012, i, f"{r:.3f}", va="center", fontsize=8)

    # Panel B: Conditional n=86 Stage 2 LFC vs Experimental ERBB2 modz
    x = nz["cg_erbb2_lfc"].values
    y = nz["ERBB2_modz"].values
    z_degs = nz["n_degs"].values
    up_mask = nz["cg_erbb2_srr"].values > 0
    ax2.scatter(x[up_mask], y[up_mask], color=BLUE, alpha=0.78, s=26, edgecolor="white", linewidth=0.4, label=f"Stage 1 +ERBB2 (n={int(up_mask.sum())})")
    ax2.scatter(x[~up_mask], y[~up_mask], color=VERMILION, alpha=0.78, s=26, edgecolor="white", linewidth=0.4, label=f"Stage 1 -ERBB2 (n={int((~up_mask).sum())})")
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    ax2.plot(xs, slope * xs + intercept, color=DARK, linewidth=1.2, linestyle="-")
    ax2.axhline(0.0, color=GRAY, linewidth=0.7, linestyle=":")
    ax2.axhline(1.5, color=GREEN, linewidth=0.7, linestyle="--", alpha=0.75)
    ax2.text(x.max() + 0.12, 1.66, "ERBB2 up threshold (z = +1.5)", ha="right", fontsize=7.4, color=GREEN)
    ax2.set_xlim(x.min() - 0.45, x.max() + 0.35)
    ax2.set_ylim(y.min() - 0.45, y.max() + 2.55)
    ax2.set_xlabel("CellGemma Stage 2 predicted ERBB2 LFC (l1000 decoder)")
    ax2.set_ylabel("Experimental L1000 MCF-7 ERBB2 z-score")
    ax2.set_title(f"(b) Conditional concordance on non-zero emissions (n = {len(nz)} / {len(joined)})")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    r_val, p_val = stats.pearsonr(x, y)
    pr_s2, pp_s2 = _partial_pearson_df(x, y, z_degs)
    pr_s1_rho, pp_s1_rho = _partial_pearson_df(
        stats.rankdata(nz["cg_erbb2_srr"].values),
        stats.rankdata(y),
        stats.rankdata(z_degs),
    )
    ax2.text(
        0.025, 0.975,
        (
            f"S2 r = {r_val:.4f} (p = {p_val:.4f})\n"
            f"S2 partial r | DEGs = {pr_s2:.4f} (p = {pp_s2:.4f})\n"
            f"S1 partial $\\rho$ | DEGs = {pr_s1_rho:.4f} (p = {pp_s1_rho:.4f})\n"
            f"{sparsity_pct:.1f}% zero-emission sparsity"
        ),
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CCCCCC", alpha=0.94),
    )

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG_DIR / "fig1_benchmark_calibration.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_benchmark_calibration.pdf")


def make_fig2() -> None:
    saf_raw = pd.DataFrame([json.loads(l) for l in (RESULTS_DIR / "safety_screen_raw.jsonl").read_text().splitlines() if l.strip()])
    cm = saf_raw[saf_raw["tissue_key"] == "cardiomyocyte_healthy"].copy()
    cm["tox_score"] = cm["tracked_genes"].apply(lambda tg: sr.compute_cardiotox_score(tg)[0])

    # Compute full-set seed-to-seed Jaccard from safety_raw_tokens.jsonl.gz
    full_sets: dict[tuple[str, str], list[set[str]]] = {}
    with gzip.open(RESULTS_DIR / "safety_raw_tokens.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            up, dn = runner.parse_stage1_residual(rec["raw_text"])
            gset = {f"+{g}" for g in up} | {f"-{g}" for g in dn}
            full_sets.setdefault((rec["tissue_key"], rec["drug_key"]), []).append(gset)

    jac_by_tissue: dict[str, list[float]] = {}
    for (tk, dk), slist in full_sets.items():
        for i in range(len(slist)):
            for j in range(i + 1, len(slist)):
                u = len(slist[i] | slist[j])
                if u > 0:
                    jac_by_tissue.setdefault(tk, []).append(len(slist[i] & slist[j]) / u)

    for tk, vals in jac_by_tissue.items():
        print(f"  Full-set seed Jaccard ({tk:22s}): mean={np.mean(vals):.3f}, median={np.median(vals):.3f}")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.6))

    # Panel A: Token-length log10 histogram comparing CM vs MCF-7
    mcf = saf_raw[saf_raw["tissue_key"] == "mcf7_tahoe_proxy"]
    bins = np.linspace(0.4, 4.0, 26)
    ax1.hist(np.log10(np.maximum(1, cm["n_generated_tokens"])), bins=bins, color=VERMILION, alpha=0.72, label="Cardiomyocytes (n=177)")
    ax1.hist(np.log10(np.maximum(1, mcf["n_generated_tokens"])), bins=bins, color=BLUE, alpha=0.55, label="MCF-7 (n=177)")
    ax1.axvline(np.log10(50), color=DARK, linestyle="--", linewidth=1.0)
    ax1.axvline(np.log10(500), color=GREEN, linestyle=":", linewidth=1.1)
    ax1.text(np.log10(50) + 0.06, 95, "<50 tok\n(52.0% CM)", fontsize=7.5, color=DARK)
    ax1.text(np.log10(500) + 0.05, 70, "500 tok\ngate", fontsize=7.5, color=GREEN)
    ax1.set_xlabel("$\\log_{10}$(generated tokens)")
    ax1.set_ylabel("Run count")
    ax1.set_title("(a) OOD CM Premature-EOS Collapse")
    ax1.legend(loc="upper center", frameon=True, framealpha=0.9, fontsize=7.5)

    # Panel B: CM tokens vs raw cardiotox score
    x_tok = np.maximum(1, cm["n_generated_tokens"].values)
    y_tox = cm["tox_score"].values
    coll_mask = x_tok < 500
    ax2.scatter(x_tok[coll_mask], y_tox[coll_mask], color=VERMILION, alpha=0.65, s=20, label="Collapsed (<500 tok)")
    ax2.scatter(x_tok[~coll_mask], y_tox[~coll_mask], color=BLUE, alpha=0.65, s=20, label="Non-collapsed (>=500)")
    ax2.set_xscale("log")
    ax2.set_ylim(-0.01, 0.215)
    ax2.axvline(500, color=GREEN, linestyle=":", linewidth=1.1)
    # Annotate key examples (median across seeds)
    for dname, dx, dy in [("doravirine", 1.25, 0.020), ("doxorubicin", 1.35, 0.044), ("dyphylline", 0.09, 0.024)]:
        sub = cm[cm["drug_name"].str.lower() == dname]
        if len(sub) > 0:
            xm = float(sub["n_generated_tokens"].median())
            ym = float(sub["tox_score"].median())
            ax2.annotate(
                dname,
                xy=(xm, ym),
                xytext=(xm * dx, ym + dy),
                fontsize=7.3,
                arrowprops=dict(arrowstyle="->", color=DARK, lw=0.65),
            )
    rho_t, p_t = stats.spearmanr(x_tok, y_tox)
    exp_p = int(np.floor(np.log10(p_t)))
    mant_p = p_t / (10.0 ** exp_p)
    ax2.text(
        0.03, 0.97,
        f"Spearman $\\rho$ = {rho_t:.4f}\n($p = {mant_p:.2f} \\times 10^{{{exp_p}}}$)",
        transform=ax2.transAxes, va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )
    ax2.set_xlabel("CM generated tokens (log scale)")
    ax2.set_ylabel("Raw CM cardiotoxicity score")
    ax2.set_title("(b) Length-Confounded Cardiotoxicity")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel C: Cross-seed Jaccard boxplots across 4 tissues
    t_order = ["mcf7_tahoe_proxy", "cardiomyocyte_healthy", "lung_at1_healthy", "lung_at2_healthy"]
    t_labels = ["MCF-7", "CM", "Lung AT1", "Lung AT2"]
    data_j = [jac_by_tissue.get(tk, [0.0]) for tk in t_order]
    bp = ax3.boxplot(data_j, tick_labels=t_labels, patch_artist=True, widths=0.52, medianprops=dict(color=DARK, lw=1.3))
    for patch, col in zip(bp["boxes"], [BLUE, VERMILION, ORANGE, GREEN]):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    ax3.set_ylabel("Pairwise full-DEG Jaccard (seeds 20515\u201320517)")
    ax3.set_ylim(-0.02, 0.88)
    ax3.set_title("(c) Cross-Seed Sampling Instability")
    for idx, vals in enumerate(data_j, 1):
        ax3.text(idx, np.median(vals) + 0.03, f"{np.median(vals):.2f}", ha="center", fontsize=7.5, color=DARK)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig2_failure_modes.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_failure_modes.pdf")


def make_fig3() -> None:
    all_df = pd.read_csv(RESULTS_DIR / "safety_ranked_all.csv")

    # Compute exact Gate V3 sequential attrition counts from safety_ranked_all.csv
    n_59 = len(all_df)
    s1 = all_df[all_df["pass_not_control"]]
    s2 = s1[s1["pass_mcf7_multiseed"]]
    s3 = s2[s2["pass_l1000_not_refuted"]]
    s4 = s3[s3["pass_organic_medchem"] & s3["pass_systemic_route"]]
    s5 = s4[s4["pass_not_cytotoxin"] & s4["pass_moa_audit"] & s4["pass_cm_erbb2_neutral"] & s4["pass_lung_erbb2_safe"] & s4["pass_cm_tox_clean"]]
    s6 = s5[s5["cm_safety_evaluable"]]

    stages = [
        "Repurposing Hub (sci_check clean)",
        "Exp 3 screened on MCF-7",
        "Predicted ERBB2 up (SRR > 0)",
        "Exp 4 safety panel (top 50 + controls)",
        "Exclude reference controls",
        "MCF-7 multi-seed (>=2/3 pos)",
        "L1000 not refuted (z >= 0.5)",
        "Organic medchem + systemic route",
        "All Gate V3 filters (exploratory)",
        "CM-evaluable (>=2 non-collapsed)",
    ]
    counts = [2719, 2251, 281, n_59, len(s1), len(s2), len(s3), len(s4), len(s5), len(s6)]
    print("Gate V3 Attrition Funnel:", list(zip(stages, counts)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Horizontal log-scale attrition bar chart (anchor left=0.5 so log-scale bars render cleanly)
    y = np.arange(len(stages))
    bar_cols = [GRAY, GRAY, BLUE, BLUE, ORANGE, ORANGE, ORANGE, ORANGE, PURPLE, GREEN]
    left_base = 0.5
    widths = [c - left_base for c in counts]
    ax1.barh(y, widths, left=left_base, color=bar_cols, alpha=0.85, height=0.66, edgecolor=DARK, linewidth=0.5)
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(stages)
    ax1.invert_yaxis()
    ax1.set_xlim(left_base, 9000)
    ax1.set_xlabel("Compound count (log scale)")
    ax1.set_title("(a) Gate V3 Sequential Filtering Attrition")
    for i, c in enumerate(counts):
        ax1.text(c * 1.18, i, str(c), va="center", fontsize=8, fontweight="bold" if i >= 8 else "normal")

    # Panel B: Profile of 4 hardened survivors vs 4 prominent rejected compounds
    show_names = ["dyphylline", "doravirine", "cenobamate", "conivaptan", "resveratrol", "sunitinib", "roxarsone", "doxorubicin"]
    sub = all_df.set_index(all_df["drug_name"].str.lower()).loc[show_names].reset_index(drop=True)
    y2 = np.arange(len(show_names))
    mcf_srr = sub["mcf7_erbb2_srr_mean"].values * 1000.0  # scaled x1e3 for readability
    c_cols = [
        GREEN if (bool(r["all_filters_pass"]) and bool(r["cm_safety_evaluable"]))
        else (ORANGE if bool(r["all_filters_pass"]) else VERMILION)
        for _, r in sub.iterrows()
    ]
    ax2.barh(y2, mcf_srr, color=c_cols, alpha=0.85, height=0.62, edgecolor=DARK, linewidth=0.5)
    ax2.axvline(0.0, color=DARK, linewidth=0.8)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([n for n in show_names])
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean MCF-7 ERBB2 Stage 1 SRR ($\\times 10^{-3}$)")
    ax2.set_title("(b) Hardened Shortlist vs. Rejected Controls/False Positives")
    ax2.set_xlim(-4, 52)

    tags = [
        "PASS (CM eval., ILD 0.042)",
        "PASS* (CM collapsed)",
        "PASS* (CM collapsed)",
        "PASS* (mixed, L1000 +1.17)",
        "REJ: L1000 +0.37 < 0.5",
        "REJ: cardiotox TKI ctrl",
        "REJ: 1/3 seeds; As metal",
        "REJ: anthracycline ctrl",
    ]
    for i, (val, tag) in enumerate(zip(mcf_srr, tags)):
        xpos = max(val, 0.0) + 0.8
        ax2.text(xpos, i, tag, va="center", fontsize=7.3, color=DARK)

    legend_handles = [
        Patch(facecolor=GREEN, edgecolor=DARK, alpha=0.85, label="PASS: CM-evaluable"),
        Patch(facecolor=ORANGE, edgecolor=DARK, alpha=0.85, label="PASS*: CM collapsed (unassessed)"),
        Patch(facecolor=VERMILION, edgecolor=DARK, alpha=0.85, label="REJ: Control / filter fail"),
    ]
    ax2.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.19),
        ncol=2,
        frameon=True,
        framealpha=0.94,
        fontsize=7.2,
    )

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "fig3_filtering_and_shortlist.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_filtering_and_shortlist.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("All 3 publication figures generated successfully.")
