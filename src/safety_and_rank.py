#!/usr/bin/env python3
"""Track 3 (Gate V3 Hardened): Tumor-selectivity scoring, CM output-length collapse gating,
control separation, multi-seed consistency, L1000 concordance, RDKit organic medchem &
systemic-route filtering, post-hoc raw-token Lung/MCF-7 marker extraction, and .smi export.

Hardened invariants:
  1. Complete 4-tissue coverage required (MCF7, CM, Lung AT1, Lung AT2 >= 1 seed each).
  2. CM OOD premature-EOS collapse gating: tracks cm_median_tokens, cm_min_tokens,
     cm_n_noncollapsed_seeds (n_generated_tokens >= 500), cm_safety_evaluable (>= 2),
     cm_safety_status ('evaluable' vs 'ood_collapsed_unassessed'), and
     cm_cardiotox_score_noncollapsed. Collapsed 0.0 CM runs never outrank evaluable runs.
  3. Reference controls (control_tag != '') are excluded from shortlist_final.csv / .smi
     and exported separately to results/safety_controls_audit.csv; cardiotox_ctrl_tki added
     to EXCLUDED_LIABILITIES.
  4. Multi-seed MCF-7 consistency (mcf7_n_pos_seeds >= 2, mcf7_mixed_sign flagged) and
     L1000 concordance (measured l1000_exp_erbb2_modz >= 0.5).
  5. RDKit organic medicinal chemistry filter (strictly {C,H,N,O,S,P,F,Cl,Br,I}, zero Brenk
     heavy_metal, QED >= 0.25, Lipinski <= 1) + documented non-systemic/non-repurposable
     exclusion list with explicit exclusion_reason column.
  6. Post-hoc Lung AT1/AT2 ILD markers (COL1A1, GDF15, TGFB1, SERPINE1, CDKN1A, IL6, CTSB)
     and MCF-7 proliferation/axis markers (MKI67, TOP2A, CDKN1A, ERBB3) parsed directly from
     results/safety_raw_tokens.jsonl.gz.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

RDLogger.DisableLog("rdApp.*")

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import cellgemma_runner as runner

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

CM_NONCOLLAPSED_MIN_TOKENS = 500
CM_EVALUABLE_MIN_SEEDS = 2
L1000_CONCORDANCE_MIN_MODZ = 0.5
ALLOWED_ORGANIC_ELEMENTS = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}

# Literature-verified 7-module cardiomyocyte toxicity panel (Burridge 2016, Sharma 2017, Kitani 2019, D'Uva 2015)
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

LUNG_ILD_MARKERS = ("COL1A1", "GDF15", "TGFB1", "SERPINE1", "CDKN1A", "IL6", "CTSB")
MCF7_AXIS_MARKERS = ("MKI67", "TOP2A", "CDKN1A", "ERBB3")

EXCLUDED_LIABILITIES = {
    "hdac6_hsp90_trap",
    "hsp90_degrader",
    "irreversible_pan_her",
    "anthracycline_cardiotox",
    "cardiotox_ctrl_tki",
    "vegfr_pdgfr_cardiotox",
}

# Documented non-systemic / non-repurposable clinical-route artifacts visible in the 59-drug safety set
NON_SYSTEMIC_EXCLUSIONS: dict[str, str] = {
    "roxarsone": "veterinary_arsenical_feed_additive",
    "aklomide": "veterinary_coccidiostat",
    "caprylic-acid": "dietary_medium_chain_fatty_acid",
    "succinylcholine-chloride": "neuromuscular_blocking_paralytic",
    "diethyltoluamide": "topical_insect_repellent",
    "tacalcitol": "topical_psoriasis_ointment",
    "carbachol": "ophthalmic_miotic",
    "ripasudil": "ophthalmic_glaucoma_drops",
    "acetylcholine": "endogenous_neurotransmitter_intraocular",
    "nadide": "endogenous_cofactor_nad",
    "antioxine": "unannotated_non_systemic_entry",
    "rose-bengal": "diagnostic_stain",
    "cefditoren-pivoxil": "rapidly_hydrolyzed_ester_prodrug_antibiotic",
    "cefotiam-cilexetil": "rapidly_hydrolyzed_ester_prodrug_antibiotic",
    "cefuroxime-axetil": "rapidly_hydrolyzed_ester_prodrug_antibiotic",
    "doconexent-ethyl-ester": "dietary_omega3_fatty_acid_ester",
}

_BRENK_CAT: FilterCatalog | None = None


def _get_brenk_catalog() -> FilterCatalog:
    global _BRENK_CAT
    if _BRENK_CAT is None:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
        _BRENK_CAT = FilterCatalog(params)
    return _BRENK_CAT


def audit_organic_medchem(smiles: str) -> dict[str, Any]:
    """Deterministic RDKit audit: organic elements only, zero Brenk heavy_metal, QED >= 0.25, Ro5 <= 1."""
    mol = Chem.MolFromSmiles(str(smiles or "").strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return {
            "pass_organic_medchem": False,
            "non_organic_elements": "UNPARSABLE",
            "has_brenk_heavy_metal": False,
            "rdkit_qed": np.nan,
            "rdkit_lipinski_violations": np.nan,
        }
    elems = {a.GetSymbol() for a in mol.GetAtoms()}
    bad_elems = sorted(elems - ALLOWED_ORGANIC_ELEMENTS)
    brenk_desc = [e.GetDescription() for e in _get_brenk_catalog().GetMatches(mol)]
    has_heavy_metal = any("heavy_metal" in d.lower() for d in brenk_desc)
    mw = float(Descriptors.MolWt(mol))
    logp = float(Crippen.MolLogP(mol))
    hbd = int(rdMolDescriptors.CalcNumLipinskiHBD(mol))
    hba = int(rdMolDescriptors.CalcNumLipinskiHBA(mol))
    lip = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    try:
        qed_val = round(float(QED.qed(mol)), 3)
    except Exception:
        qed_val = 0.0
    ok = (len(bad_elems) == 0) and (not has_heavy_metal) and (qed_val >= 0.25) and (lip <= 1)
    return {
        "pass_organic_medchem": bool(ok),
        "non_organic_elements": ";".join(bad_elems),
        "has_brenk_heavy_metal": bool(has_heavy_metal),
        "rdkit_qed": qed_val,
        "rdkit_lipinski_violations": lip,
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


def has_blocking_liability(liability_flag: str, control_tag: str = "", moa: str = "") -> bool:
    parts = set()
    if liability_flag and not pd.isna(liability_flag):
        parts |= {p.strip() for p in str(liability_flag).split(";") if p.strip()}
    if control_tag and not pd.isna(control_tag):
        parts.add(str(control_tag).strip())
    if parts & EXCLUDED_LIABILITIES:
        return True
    low_moa = str(moa or "").lower()
    if "vegfr inhibitor" in low_moa and "pdgfr" in low_moa:
        return True
    return False


def extract_posthoc_raw_markers(raw_tokens_gz: pathlib.Path | None) -> pd.DataFrame:
    """Parse Lung AT1/AT2 ILD markers and MCF-7 proliferation/axis markers from safety_raw_tokens.jsonl.gz."""
    if raw_tokens_gz is None or not raw_tokens_gz.is_file():
        return pd.DataFrame()
    by_drug: dict[str, dict[str, list[dict[str, float]]]] = {}
    with gzip.open(raw_tokens_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            dk = str(rec["drug_key"])
            tk = str(rec["tissue_key"])
            up, down = runner.parse_stage1_residual(str(rec.get("raw_text", "")))
            if tk in ("lung_at1_healthy", "lung_at2_healthy"):
                scores = {g: runner.signed_reciprocal_rank(up, down, g) for g in LUNG_ILD_MARKERS}
                by_drug.setdefault(dk, {}).setdefault("lung", []).append(scores)
            elif tk == "mcf7_tahoe_proxy":
                scores = {g: runner.signed_reciprocal_rank(up, down, g) for g in MCF7_AXIS_MARKERS}
                by_drug.setdefault(dk, {}).setdefault("mcf7", []).append(scores)

    rows = []
    for dk, td in by_drug.items():
        row: dict[str, Any] = {"drug_key": dk}
        lung_list = td.get("lung", [])
        if lung_list:
            up_hits = []
            ild_score = 0.0
            for g in LUNG_ILD_MARKERS:
                mean_pos = float(np.mean([max(0.0, d[g]) for d in lung_list]))
                row[f"lung_{g}_up_srr"] = round(mean_pos, 6)
                ild_score += mean_pos
                if mean_pos > 0:
                    up_hits.append(f"+{g}({mean_pos:.4f})")
            row["lung_ild_score"] = round(ild_score, 6)
            row["lung_ild_up_count"] = len(up_hits)
            row["lung_ild_markers"] = "; ".join(up_hits)
        else:
            row["lung_ild_score"] = np.nan
            row["lung_ild_up_count"] = 0
            row["lung_ild_markers"] = ""

        mcf_list = td.get("mcf7", [])
        if mcf_list:
            axis_hits = []
            for g in MCF7_AXIS_MARKERS:
                mean_srr = float(np.mean([d[g] for d in mcf_list]))
                row[f"mcf7_{g}_srr"] = round(mean_srr, 6)
                if abs(mean_srr) > 0:
                    axis_hits.append(f"{'+' if mean_srr > 0 else '-'}{g}({abs(mean_srr):.4f})")
            row["mcf7_axis_markers"] = "; ".join(axis_hits)
        else:
            for g in MCF7_AXIS_MARKERS:
                row[f"mcf7_{g}_srr"] = np.nan
            row["mcf7_axis_markers"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_safety_jsonl(jsonl_path: pathlib.Path, raw_tokens_gz: pathlib.Path | None = None) -> pd.DataFrame:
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

        mcf7_items = tdict.get("mcf7_tahoe_proxy", [])
        mcf7_vals = [float(x["erbb2_srr"]) for x in mcf7_items]
        mcf7_n_pos = int(sum(1 for v in mcf7_vals if v > 0.0))
        mcf7_n_neg = int(sum(1 for v in mcf7_vals if v < 0.0))

        mcf7_m, mcf7_sd, _, _, mcf7_n = tissue_stats("mcf7_tahoe_proxy")
        cm_m, cm_sd, cm_abs_m, _, cm_n = tissue_stats("cardiomyocyte_healthy")
        at1_m, _, _, at1_pos_m, at1_n = tissue_stats("lung_at1_healthy")
        at2_m, _, _, at2_pos_m, at2_n = tissue_stats("lung_at2_healthy")

        complete_tissues = (mcf7_n >= 1) and (cm_n >= 1) and (at1_n >= 1) and (at2_n >= 1)

        # Blocker V3-1: CM OOD premature-EOS collapse gating
        cm_items = tdict.get("cardiomyocyte_healthy", [])
        if cm_items:
            # Default token count to 8192 ONLY when legacy mock tests omit n_generated_tokens
            cm_toks = [int(it.get("n_generated_tokens", 8192)) for it in cm_items]
            cm_median_tokens = float(np.median(cm_toks))
            cm_min_tokens = int(np.min(cm_toks))
            noncoll_items = [it for it, t in zip(cm_items, cm_toks) if t >= CM_NONCOLLAPSED_MIN_TOKENS]
            cm_n_noncoll = len(noncoll_items)
            cm_safety_evaluable = cm_n_noncoll >= CM_EVALUABLE_MIN_SEEDS
            cm_safety_status = "evaluable" if cm_safety_evaluable else "ood_collapsed_unassessed"

            all_tox_scores, all_tox_flags = [], []
            for it in cm_items:
                sc, fl = compute_cardiotox_score(it.get("tracked_genes", {}))
                all_tox_scores.append(sc)
                all_tox_flags.extend(fl)
            cm_tox_mean = round(float(np.mean(all_tox_scores)), 6)

            if noncoll_items:
                nc_scores = [compute_cardiotox_score(it.get("tracked_genes", {}))[0] for it in noncoll_items]
                cm_tox_noncoll = round(float(np.mean(nc_scores)), 6)
                cm_abs_noncoll = round(float(np.mean([abs(float(it["erbb2_srr"])) for it in noncoll_items])), 6)
            else:
                cm_tox_noncoll = np.nan
                cm_abs_noncoll = np.nan
        else:
            cm_median_tokens = np.nan
            cm_min_tokens = np.nan
            cm_n_noncoll = 0
            cm_safety_evaluable = False
            cm_safety_status = "missing_cm_record"
            cm_tox_mean = np.nan
            cm_tox_noncoll = np.nan
            cm_abs_noncoll = np.nan
            all_tox_flags = ["MISSING_CM_RECORD"]

        if complete_tissues:
            cm_pen_for_tsi = cm_abs_noncoll if (cm_safety_evaluable and np.isfinite(cm_abs_noncoll)) else cm_abs_m
            tsi = compute_tsi(mcf7_m, cm_pen_for_tsi, at1_pos_m, at2_pos_m)
        else:
            tsi = {"tsi_cm": np.nan, "tsi_lung": np.nan, "tsi_combined": np.nan, "lung_max_erbb2_up": np.nan}

        rows.append({
            **meta[dk],
            "mcf7_erbb2_srr_mean": mcf7_m,
            "mcf7_erbb2_srr_sd": mcf7_sd,
            "mcf7_n_seeds": mcf7_n,
            "mcf7_n_pos_seeds": mcf7_n_pos,
            "mcf7_n_neg_seeds": mcf7_n_neg,
            "mcf7_mixed_sign": bool(mcf7_n_neg > 0),
            "cm_erbb2_srr_mean": cm_m,
            "cm_erbb2_abs_srr_mean": cm_abs_m,
            "cm_erbb2_abs_srr_noncollapsed": cm_abs_noncoll,
            "cm_erbb2_srr_sd": cm_sd,
            "cm_n_seeds": cm_n,
            "cm_median_tokens": cm_median_tokens,
            "cm_min_tokens": cm_min_tokens,
            "cm_n_noncollapsed_seeds": cm_n_noncoll,
            "cm_safety_evaluable": cm_safety_evaluable,
            "cm_safety_status": cm_safety_status,
            "lung_at1_erbb2_srr_mean": at1_m,
            "lung_at1_erbb2_up_mean": at1_pos_m,
            "lung_at1_n_seeds": at1_n,
            "lung_at2_erbb2_srr_mean": at2_m,
            "lung_at2_erbb2_up_mean": at2_pos_m,
            "lung_at2_n_seeds": at2_n,
            "complete_tissues": complete_tissues,
            "cm_cardiotox_score": cm_tox_mean,
            "cm_cardiotox_score_noncollapsed": cm_tox_noncoll,
            "cm_cardiotox_markers": "; ".join(sorted(set(all_tox_flags))),
            **tsi,
        })

    df = pd.DataFrame(rows)
    if raw_tokens_gz is not None and raw_tokens_gz.is_file():
        m_df = extract_posthoc_raw_markers(raw_tokens_gz)
        if len(m_df) > 0:
            df = df.merge(m_df, on="drug_key", how="left")
    return df


def rank_and_filter(
    safety_df: pd.DataFrame,
    hub_df: pd.DataFrame,
    prism_df: pd.DataFrame | None = None,
    l1000_df: pd.DataFrame | None = None,
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (full_ranked_df, hardened_shortlist_df, controls_audit_df)."""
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
    merged["control_tag"] = merged["control_tag"].fillna("").astype(str).str.strip()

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
    else:
        merged["l1000_exp_erbb2_modz"] = np.nan

    # Deterministic RDKit organic medicinal-chemistry audit (Blocker V3-4)
    medchem_records = [audit_organic_medchem(smi) for smi in merged["smiles"].tolist()]
    mc_df = pd.DataFrame(medchem_records)
    for col in mc_df.columns:
        merged[col] = mc_df[col].values

    # Calibrate cardiotoxicity cutoff strictly over non-collapsed cardiotoxic controls if available, else 0.08
    ctrl_tox = merged[
        merged["name_low"].isin(["doxorubicin", "epirubicin", "sunitinib"]) & merged["cm_safety_evaluable"]
    ]["cm_cardiotox_score_noncollapsed"].dropna()
    tox_cutoff = float(max(0.05, min(0.15, 0.5 * ctrl_tox.median()))) if len(ctrl_tox) > 0 and ctrl_tox.median() > 0 else 0.08

    # Filter predicates
    merged["pass_complete_tissues"] = merged["complete_tissues"].fillna(False).astype(bool)
    merged["pass_not_control"] = merged["control_tag"] == ""
    merged["pass_erbb2_up"] = merged["mcf7_erbb2_srr_mean"].gt(0.0).fillna(False)
    merged["pass_mcf7_multiseed"] = merged["mcf7_n_pos_seeds"].ge(2).fillna(False)
    merged["pass_l1000_not_refuted"] = (
        merged["l1000_exp_erbb2_modz"].isna()
        | merged["l1000_exp_erbb2_modz"].ge(L1000_CONCORDANCE_MIN_MODZ)
    )
    # Two-sided cardiomyocyte ERBB2 neutrality (using non-collapsed score when evaluable)
    cm_abs_check = np.where(
        merged["cm_safety_evaluable"],
        merged["cm_erbb2_abs_srr_noncollapsed"],
        merged["cm_erbb2_abs_srr_mean"],
    )
    merged["pass_cm_erbb2_neutral"] = pd.Series(cm_abs_check, index=merged.index).le(0.015).fillna(False)
    merged["pass_lung_erbb2_safe"] = merged["lung_max_erbb2_up"].le(0.015).fillna(False)
    # Evaluable CM runs must satisfy non-collapsed toxicity cutoff; collapsed runs are explicitly flagged unassessed
    merged["pass_cm_tox_clean"] = np.where(
        merged["cm_safety_evaluable"],
        merged["cm_cardiotox_score_noncollapsed"].le(tox_cutoff).fillna(False),
        True,
    )

    # HLTH-20177 adjusted PRISM cytotoxicity check
    is_raw_pan = merged["is_pan_cytotoxin"].eq(1).fillna(False)
    is_adj_pan = merged["pancancer_adj_median_lfc"].lt(-1.0).fillna(False)
    is_adj_mcf7_toxic = merged["MCF7_adj_lfc"].lt(-2.0).fillna(False)
    merged["pass_not_cytotoxin"] = ~(is_raw_pan | is_adj_pan | is_adj_mcf7_toxic)

    merged["pass_moa_audit"] = [
        not has_blocking_liability(lf, ct, moa)
        for lf, ct, moa in zip(merged["liability_flag"], merged["control_tag"], merged["moa"])
    ]
    merged["pass_sci_check"] = merged["sci_check_pass"].astype(str).str.lower().isin(["true", "1"])
    merged["non_systemic_reason"] = merged["name_low"].map(NON_SYSTEMIC_EXCLUSIONS).fillna("")
    merged["pass_systemic_route"] = merged["non_systemic_reason"] == ""

    merged["all_filters_pass"] = (
        merged["pass_complete_tissues"]
        & merged["pass_not_control"]
        & merged["pass_erbb2_up"]
        & merged["pass_mcf7_multiseed"]
        & merged["pass_l1000_not_refuted"]
        & merged["pass_cm_erbb2_neutral"]
        & merged["pass_lung_erbb2_safe"]
        & merged["pass_cm_tox_clean"]
        & merged["pass_not_cytotoxin"]
        & merged["pass_moa_audit"]
        & merged["pass_organic_medchem"]
        & merged["pass_systemic_route"]
        & merged["pass_sci_check"]
    )

    # Explicit documented exclusion_reason column for every row
    reasons_col = []
    for _, r in merged.iterrows():
        rs = []
        if not r["pass_complete_tissues"]:
            rs.append("incomplete_tissues")
        if not r["pass_not_control"]:
            rs.append(f"reference_control:{r['control_tag']}")
        if not r["pass_erbb2_up"]:
            rs.append("mcf7_erbb2_not_up")
        if not r["pass_mcf7_multiseed"]:
            rs.append(f"mcf7_low_seed_consistency({int(r['mcf7_n_pos_seeds'])}/3)")
        if not r["pass_l1000_not_refuted"]:
            rs.append(f"l1000_refuted({float(r['l1000_exp_erbb2_modz']):+.2f}<0.5)")
        if not r["pass_cm_erbb2_neutral"]:
            rs.append("cm_erbb2_not_neutral")
        if not r["pass_lung_erbb2_safe"]:
            rs.append("lung_erbb2_elevated")
        if not r["pass_cm_tox_clean"]:
            rs.append("cm_cardiotox_exceeded")
        if not r["pass_not_cytotoxin"]:
            rs.append("prism_cytotoxin")
        if not r["pass_moa_audit"]:
            rs.append("moa_liability")
        if not r["pass_organic_medchem"]:
            extra = f"non_organic:{r['non_organic_elements']}" if r["non_organic_elements"] else "qed_or_lipinski"
            rs.append(f"medchem_fail({extra})")
        if not r["pass_systemic_route"]:
            rs.append(f"non_systemic:{r['non_systemic_reason']}")
        if not r["pass_sci_check"]:
            rs.append("sci_check_fail")
        if not rs and not r["cm_safety_evaluable"]:
            rs.append("NOTE:cm_ood_collapsed_unassessed")
        if not rs and r["mcf7_mixed_sign"]:
            rs.append("NOTE:mcf7_mixed_sign")
        reasons_col.append("; ".join(rs))
    merged["exclusion_reason"] = reasons_col

    # Blocker V3-1: composite_score is ONLY populated for cm_safety_evaluable rows using non-collapsed CM score!
    # Collapsed CM rows get NaN composite_score so they NEVER outrank evaluable rows as "verified cardiac-safe".
    merged["composite_score"] = np.where(
        merged["pass_complete_tissues"] & merged["cm_safety_evaluable"],
        np.round(merged["tsi_combined"] - 0.5 * merged["cm_cardiotox_score_noncollapsed"], 6),
        np.nan,
    )

    merged = merged.sort_values(
        ["all_filters_pass", "cm_safety_evaluable", "mcf7_mixed_sign", "composite_score", "mcf7_erbb2_srr_mean"],
        ascending=[False, False, True, False, False],
        na_position="last",
    ).reset_index(drop=True)

    shortlist = merged[merged["all_filters_pass"]].head(top_n).copy().reset_index(drop=True)
    controls_audit = merged[~merged["pass_not_control"]].copy().reset_index(drop=True)
    return merged, shortlist, controls_audit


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
    ap = argparse.ArgumentParser(description="Score safety screen and generate hardened repurposing shortlist")
    ap.add_argument("--safety-jsonl", default=str(RESULTS_DIR / "safety_screen_raw.jsonl"))
    ap.add_argument("--raw-tokens-gz", default=str(RESULTS_DIR / "safety_raw_tokens.jsonl.gz"))
    ap.add_argument("--top-n", type=int, default=10)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_gz = pathlib.Path(args.raw_tokens_gz)
    safety_df = aggregate_safety_jsonl(
        pathlib.Path(args.safety_jsonl),
        raw_tokens_gz=raw_gz if raw_gz.is_file() else None,
    )
    hub_df = pd.read_csv(DATA_DIR / "repurposing_hub_candidates.csv", dtype=str).fillna("")
    prism_p = DATA_DIR / "prism_breast_viability.csv"
    prism_df = pd.read_csv(prism_p) if prism_p.exists() else None
    l1000_p = DATA_DIR / "l1000_mcf7_24h_10uM.csv"
    l1000_df = pd.read_csv(l1000_p) if l1000_p.exists() else None

    full_ranked, shortlist, controls_audit = rank_and_filter(
        safety_df, hub_df, prism_df, l1000_df, top_n=args.top_n
    )
    full_ranked.to_csv(RESULTS_DIR / "safety_ranked_all.csv", index=False)
    shortlist.to_csv(RESULTS_DIR / "shortlist_final.csv", index=False)
    controls_audit.to_csv(RESULTS_DIR / "safety_controls_audit.csv", index=False)
    write_smi(shortlist, RESULTS_DIR / "shortlist_candidates.smi")

    cand_cols = [
        c for c in (
            "drug_name", "clinical_phase", "moa", "mcf7_n_pos_seeds", "mcf7_n_neg_seeds",
            "mcf7_mixed_sign", "cm_safety_status", "cm_n_noncollapsed_seeds",
            "cm_median_tokens", "cm_cardiotox_score_noncollapsed", "tsi_combined",
            "composite_score", "l1000_exp_erbb2_modz", "prism_status",
            "lung_ild_score", "mcf7_axis_markers",
        )
        if c in shortlist.columns
    ]
    def _clean_json(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _clean_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean_json(v) for v in obj]
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj

    summary = _clean_json({
        "n_evaluated": int(len(full_ranked)),
        "n_complete_tissues": int(full_ranked["pass_complete_tissues"].sum()),
        "n_cm_evaluable": int(full_ranked["cm_safety_evaluable"].sum()),
        "n_cm_ood_collapsed": int((full_ranked["cm_safety_status"] == "ood_collapsed_unassessed").sum()),
        "n_controls_audited": int(len(controls_audit)),
        "n_passed_all_filters": int(full_ranked["all_filters_pass"].sum()),
        "n_passed_evaluable": int((full_ranked["all_filters_pass"] & full_ranked["cm_safety_evaluable"]).sum()),
        "n_passed_ood_collapsed": int((full_ranked["all_filters_pass"] & (~full_ranked["cm_safety_evaluable"])).sum()),
        "shortlist_count": int(len(shortlist)),
        "top_candidates": shortlist[cand_cols].to_dict(orient="records"),
    })
    (RESULTS_DIR / "safety_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
