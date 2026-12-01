#!/usr/bin/env python3
"""Track 3: Tumor-selectivity scoring, cardiomyocyte + lung ILD safety filtering,
HLTH-20177 PRISM viability cross-check, HDAC6/HSP90 MOA audit, and sci_check-compliant shortlist export.

Safety invariants enforced:
  1. Complete tissue coverage required (mcf7, cardiomyocyte, lung_at1, lung_at2 >= 1 seed each);
     missing tissues fail filtering rather than silently defaulting to 0.0.
  2. Two-sided cardiomyocyte ERBB2 neutrality uses mean(|srr_seed|) (`cm_erbb2_abs_srr_mean`)
     so opposite-sign Monte Carlo seeds (+0.08 and -0.08) cannot cancel to 0.0.
  3. HLTH-20177 media + growth-rate adjusted PRISM viability (`pancancer_adj_median_lfc` and
     `MCF7_adj_lfc`) is enforced directly; unmeasured compounds are explicitly tagged
     `prism_status = "unmeasured"` rather than silently zero-filled.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# Literature-verified 7-module cardiomyocyte toxicity panel (Burridge 2016, Sharma 2017, Kitani 2019, D'Uva 2015)
# bad_dir: +1 means upregulation is toxic; -1 means downregulation is toxic; 0 means BOTH directions are unsafe
CARDIOTOX_PANEL: dict[str, tuple[str, int, float]] = {
    "NPPA": ("wall_stress", +1, 1.5),
    "NPPB": ("wall_stress", +1, 1.5),
    "MYH7": ("hypertrophy", +1, 1.2),
    "MYH6": ("hypertrophy", -1, 1.0),
    "TNNT2": ("sarcomere", -1, 1.2),
    "TNNI3": ("sarcomere", -1, 1.2),
    "TTN": ("sarcomere", -1, 1.0),
    "ACTN2": ("sarcomere", -1, 1.0),
    "MYBPC3": ("sarcomere", -1, 1.0),
    "PPARGC1A": ("mitochondrial", -1, 1.5),
    "CPT1B": ("mitochondrial", -1, 1.2),
    "SLC2A4": ("mitochondrial", -1, 1.0),
    "GDF15": ("injury", +1, 1.5),
    "HSPA1A": ("proteotoxic", +1, 1.0),
    "CDKN1A": ("apoptosis", +1, 1.2),
    "BAX": ("apoptosis", +1, 1.5),
    "BBC3": ("apoptosis", +1, 1.5),
    "CASP3": ("apoptosis", +1, 1.5),
    "FAS": ("apoptosis", +1, 1.0),
    "MDM2": ("apoptosis", +1, 0.8),
    "DDIT3": ("er_stress", +1, 1.3),
    "ATF3": ("er_stress", +1, 1.0),
    "ATF4": ("er_stress", +1, 1.0),
    "HSPA5": ("er_stress", +1, 1.0),
    "ERBB2": ("erbb_axis", 0, 2.5),
    "ERBB4": ("erbb_axis", -1, 2.0),
    "NRG1": ("erbb_axis", -1, 1.5),
}

EXCLUDED_LIABILITIES = {
    "hdac6_hsp90_trap",
    "hsp90_degrader",
    "irreversible_pan_her",
    "anthracycline_cardiotox",
}


def compute_cardiotox_score(tracked_genes: dict[str, dict[str, Any]]) -> tuple[float, list[str]]:
    """Compute weighted cardiomyocyte toxicity violation score from Stage 1 tracked_genes dict."""
    score = 0.0
    hits: list[str] = []
    for gene, (module, bad_dir, weight) in CARDIOTOX_PANEL.items():
        info = tracked_genes.get(gene)
        if not info:
            continue
        srr = float(info.get("srr", 0.0))
        if bad_dir == 0 and abs(srr) > 0:
            score += weight * abs(srr)
            hits.append(f"{'+' if srr > 0 else '-'}{gene}({module})")
        elif bad_dir == +1 and srr > 0:
            score += weight * srr
            hits.append(f"+{gene}({module})")
        elif bad_dir == -1 and srr < 0:
            score += weight * abs(srr)
            hits.append(f"-{gene}({module})")
    return round(score, 6), hits


def compute_tsi(
    mcf7_erbb2_srr: float,
    cm_erbb2_abs_srr: float,
    lung_at1_erbb2_up: float,
    lung_at2_erbb2_up: float,
) -> dict[str, float]:
    """Two-sided cardiomyocyte TSI (penalizes |ERBB2| in CM) + one-sided Lung ILD TSI."""
    cm_pen = abs(float(cm_erbb2_abs_srr))
    tsi_cm = float(mcf7_erbb2_srr) - cm_pen
    lung_max_up = max(0.0, float(lung_at1_erbb2_up), float(lung_at2_erbb2_up))
    tsi_lung = float(mcf7_erbb2_srr) - lung_max_up
    tsi_combined = float(mcf7_erbb2_srr) - cm_pen - 0.5 * lung_max_up
    return {
        "tsi_cm": round(tsi_cm, 6),
        "tsi_lung": round(tsi_lung, 6),
        "tsi_combined": round(tsi_combined, 6),
        "lung_max_erbb2_up": round(lung_max_up, 6),
    }


def has_blocking_liability(liability_flag: str) -> bool:
    if not liability_flag or pd.isna(liability_flag):
        return False
    parts = {p.strip() for p in str(liability_flag).split(";") if p.strip()}
    return bool(parts & EXCLUDED_LIABILITIES)


def aggregate_safety_jsonl(jsonl_path: pathlib.Path) -> pd.DataFrame:
    recs = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not recs:
        raise ValueError(f"Empty safety JSONL: {jsonl_path}")

    by_drug: dict[str, dict[str, list[dict[str, Any]]]] = {}
    meta: dict[str, dict[str, str]] = {}
    for r in recs:
        dk = str(r["drug_key"])
        tk = str(r["tissue_key"])
        by_drug.setdefault(dk, {}).setdefault(tk, []).append(r)
        meta[dk] = {
            "drug_key": dk,
            "drug_name": str(r["drug_name"]),
            "inchikey": str(r.get("inchikey", "")),
            "smiles": str(r["smiles"]),
        }

    rows = []
    for dk, tdict in by_drug.items():
        def tissue_stats(tk: str) -> tuple[float, float, float, float, int]:
            items = tdict.get(tk, [])
            if not items:
                return np.nan, np.nan, np.nan, np.nan, 0
            vals = [float(x["erbb2_srr"]) for x in items]
            abs_mean = float(np.mean([abs(v) for v in vals]))
            pos_mean = float(np.mean([max(0.0, v) for v in vals]))
            return round(float(np.mean(vals)), 6), round(float(np.std(vals)), 6), round(abs_mean, 6), round(pos_mean, 6), len(vals)

        mcf7_m, mcf7_sd, _, _, mcf7_n = tissue_stats("mcf7_tahoe_proxy")
        cm_m, cm_sd, cm_abs_m, _, cm_n = tissue_stats("cardiomyocyte_healthy")
        at1_m, _, _, at1_pos_m, at1_n = tissue_stats("lung_at1_healthy")
        at2_m, _, _, at2_pos_m, at2_n = tissue_stats("lung_at2_healthy")

        complete_tissues = (mcf7_n >= 1) and (cm_n >= 1) and (at1_n >= 1) and (at2_n >= 1)

        cm_items = tdict.get("cardiomyocyte_healthy", [])
        if cm_items:
            cm_tox_scores = []
            cm_tox_flags: list[str] = []
            for it in cm_items:
                sc, fl = compute_cardiotox_score(it.get("tracked_genes", {}))
                cm_tox_scores.append(sc)
                cm_tox_flags.extend(fl)
            cm_tox_mean = round(float(np.mean(cm_tox_scores)), 6)
        else:
            cm_tox_mean = np.nan
            cm_tox_flags = ["MISSING_CM_RECORD"]

        if complete_tissues:
            tsi = compute_tsi(mcf7_m, cm_abs_m, at1_pos_m, at2_pos_m)
        else:
            tsi = {
                "tsi_cm": np.nan,
                "tsi_lung": np.nan,
                "tsi_combined": np.nan,
                "lung_max_erbb2_up": np.nan,
            }

        rows.append({
            **meta[dk],
            "mcf7_erbb2_srr_mean": mcf7_m,
            "mcf7_erbb2_srr_sd": mcf7_sd,
            "mcf7_n_seeds": mcf7_n,
            "cm_erbb2_srr_mean": cm_m,
            "cm_erbb2_abs_srr_mean": cm_abs_m,
            "cm_erbb2_srr_sd": cm_sd,
            "cm_n_seeds": cm_n,
            "lung_at1_erbb2_srr_mean": at1_m,
            "lung_at1_erbb2_up_mean": at1_pos_m,
            "lung_at1_n_seeds": at1_n,
            "lung_at2_erbb2_srr_mean": at2_m,
            "lung_at2_erbb2_up_mean": at2_pos_m,
            "lung_at2_n_seeds": at2_n,
            "complete_tissues": complete_tissues,
            "cm_cardiotox_score": cm_tox_mean,
            "cm_cardiotox_markers": "; ".join(sorted(set(cm_tox_flags))),
            **tsi,
        })
    return pd.DataFrame(rows)


def rank_and_filter(
    safety_df: pd.DataFrame,
    hub_df: pd.DataFrame,
    prism_df: pd.DataFrame | None = None,
    l1000_df: pd.DataFrame | None = None,
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hub_dedup = hub_df.drop_duplicates("inchikey")
    merged = safety_df.merge(
        hub_dedup[[
            "inchikey", "clinical_phase", "moa", "target", "indication",
            "control_tag", "liability_flag", "qed", "sa_score",
            "lipinski_violations", "pains_count", "sci_check_pass",
        ]],
        on="inchikey",
        how="left",
    )
    merged["name_low"] = merged["drug_name"].str.lower().str.strip()

    # Merge HLTH-20177 media + proliferation adjusted PRISM viability (never silently zero-fill unmeasured drugs)
    if prism_df is not None and len(prism_df) > 0:
        p = prism_df.copy()
        p["name_low"] = p["pert_iname"].str.lower().str.strip()
        p_cols = [
            c for c in (
                "name_low", "MCF7_raw_lfc", "MCF7_adj_lfc", "MCF7_media_id",
                "pancancer_median_lfc", "pancancer_adj_median_lfc", "is_pan_cytotoxin",
            )
            if c in p.columns
        ]
        merged = merged.merge(p[p_cols].drop_duplicates("name_low"), on="name_low", how="left")
        merged["prism_status"] = np.where(merged["pancancer_adj_median_lfc"].notna(), "measured", "unmeasured")
    else:
        merged["MCF7_adj_lfc"] = np.nan
        merged["pancancer_adj_median_lfc"] = np.nan
        merged["is_pan_cytotoxin"] = np.nan
        merged["prism_status"] = "unmeasured"

    # Merge experimental L1000 MCF7 ground truth if measured
    if l1000_df is not None and len(l1000_df) > 0:
        l1 = l1000_df[["inchikey", "ERBB2_modz", "n_sigs"]].drop_duplicates("inchikey").rename(
            columns={"ERBB2_modz": "l1000_exp_erbb2_modz", "n_sigs": "l1000_n_sigs"}
        )
        merged = merged.merge(l1, on="inchikey", how="left")

    # Calibrate cardiotoxicity cutoff using doxorubicin/sunitinib controls if present, else 0.08
    ctrl_tox = merged[merged["name_low"].isin(["doxorubicin", "epirubicin", "sunitinib"])]["cm_cardiotox_score"].dropna()
    tox_cutoff = float(max(0.05, min(0.15, 0.5 * ctrl_tox.median()))) if len(ctrl_tox) > 0 and ctrl_tox.median() > 0 else 0.08

    merged["pass_complete_tissues"] = merged["complete_tissues"].fillna(False).astype(bool)
    merged["pass_erbb2_up"] = merged["mcf7_erbb2_srr_mean"].gt(0.0).fillna(False)
    # Anti-cancellation: enforce neutrality on mean(|srr_seed|) across seeds!
    merged["pass_cm_erbb2_neutral"] = merged["cm_erbb2_abs_srr_mean"].le(0.015).fillna(False)
    merged["pass_lung_erbb2_safe"] = merged["lung_max_erbb2_up"].le(0.015).fillna(False)
    merged["pass_cm_tox_clean"] = merged["cm_cardiotox_score"].le(tox_cutoff).fillna(False)

    # HLTH-20177 adjusted viability check: reject measured pan-cytotoxins or strong adjusted cytotoxins;
    # unmeasured drugs remain tagged prism_status='unmeasured' and are not silently treated as 0.0 LFC.
    is_raw_pan = merged["is_pan_cytotoxin"].eq(1).fillna(False)
    is_adj_pan = merged["pancancer_adj_median_lfc"].lt(-1.0).fillna(False)
    is_adj_mcf7_toxic = merged["MCF7_adj_lfc"].lt(-2.0).fillna(False)
    merged["pass_not_cytotoxin"] = ~(is_raw_pan | is_adj_pan | is_adj_mcf7_toxic)

    merged["pass_moa_audit"] = ~merged["liability_flag"].apply(has_blocking_liability)
    merged["pass_sci_check"] = merged["sci_check_pass"].astype(str).str.lower().isin(["true", "1"])

    merged["all_filters_pass"] = (
        merged["pass_complete_tissues"]
        & merged["pass_erbb2_up"]
        & merged["pass_cm_erbb2_neutral"]
        & merged["pass_lung_erbb2_safe"]
        & merged["pass_cm_tox_clean"]
        & merged["pass_not_cytotoxin"]
        & merged["pass_moa_audit"]
        & merged["pass_sci_check"]
    )
    merged["composite_score"] = np.where(
        merged["pass_complete_tissues"],
        np.round(merged["tsi_combined"] - 0.5 * merged["cm_cardiotox_score"], 6),
        np.nan,
    )

    merged = merged.sort_values(
        ["all_filters_pass", "composite_score"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)
    shortlist = merged[merged["all_filters_pass"]].head(top_n).copy().reset_index(drop=True)
    return merged, shortlist


def write_smi(shortlist: pd.DataFrame, smi_path: pathlib.Path) -> None:
    """Write sci_check.py-compliant .smi file (single parent fragment SMILES + drug name)."""
    lines = []
    for _, r in shortlist.iterrows():
        smi = str(r["smiles"]).strip()
        name = str(r["drug_name"]).strip().replace(" ", "_")
        if smi and "." not in smi:
            lines.append(f"{smi}\t{name}")
    smi_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Score safety screen and generate final repurposing shortlist")
    ap.add_argument("--safety-jsonl", default=str(RESULTS_DIR / "safety_screen_raw.jsonl"))
    ap.add_argument("--top-n", type=int, default=10)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safety_df = aggregate_safety_jsonl(pathlib.Path(args.safety_jsonl))
    hub_df = pd.read_csv(DATA_DIR / "repurposing_hub_candidates.csv", dtype=str).fillna("")
    prism_p = DATA_DIR / "prism_breast_viability.csv"
    prism_df = pd.read_csv(prism_p) if prism_p.exists() else None
    l1000_p = DATA_DIR / "l1000_mcf7_24h_10uM.csv"
    l1000_df = pd.read_csv(l1000_p) if l1000_p.exists() else None

    full_ranked, shortlist = rank_and_filter(safety_df, hub_df, prism_df, l1000_df, top_n=args.top_n)
    full_ranked.to_csv(RESULTS_DIR / "safety_ranked_all.csv", index=False)
    shortlist.to_csv(RESULTS_DIR / "shortlist_final.csv", index=False)
    write_smi(shortlist, RESULTS_DIR / "shortlist_candidates.smi")

    summary = {
        "n_evaluated": int(len(full_ranked)),
        "n_complete_tissues": int(full_ranked["pass_complete_tissues"].sum()),
        "n_passed_all_filters": int(full_ranked["all_filters_pass"].sum()),
        "shortlist_count": int(len(shortlist)),
        "top_candidates": shortlist[[
            "drug_name", "clinical_phase", "moa", "tsi_combined",
            "cm_erbb2_abs_srr_mean", "cm_cardiotox_score", "prism_status",
        ]].to_dict(orient="records"),
    }
    (RESULTS_DIR / "safety_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
