#!/usr/bin/env python3
"""Track 4: Independent mechanical verification suite for HLTH-20515 (CellGemma x HER2-Low).

Verifies:
  1. Verbatim google/cellgemma-e4b prompt format, turn wrapper, section order, and residual parsing.
  2. Strict L1000 dose/timepoint stratification (zero pooling leakage per HLTH-20586) & ERBB2 landmark status.
  3. Zero Murcko-scaffold overlap between train and test splits for Ridge baseline B1.
  4. HLTH-20177 DepMap/PRISM culture-media & growth-rate covariate presence and adjustment.
  5. Two-sided cardiomyocyte TSI, 7-module cardiotoxicity scoring, HDAC6/HSP90 liability exclusion.
  6. End-to-end dry-run checkpoint/resume idempotency and RDKit sci_check.py compatibility.
  7. repro.json validation against Okidoki9903/unsolved-science/schemas/repro-manifest.schema.json + SHA-256 check.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

import jsonschema
import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import build_repro_manifest as repro_mod
import cellgemma_runner as runner
import evaluate_benchmark as eval_mod
import safety_and_rank as safety_mod

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
UNSOLVED_SCHEMA = pathlib.Path("/home/ifeigen/unsolved-science/schemas/repro-manifest.schema.json")


# --------------------------------------------------------------------------- 1. CellGemma prompt & parsing
def test_verbatim_cellgemma_prompt_format():
    pert = runner.format_small_molecule_perturbation("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5)
    assert pert == (
        "Drug name: Panobinostat\n"
        "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
        "Concentration: 0.5 uM"
    )
    src = ["ACTB", "GAPDH", "ERBB2"]
    mg = ["ACTB", "ERBB2", "GAPDH"]
    prompt = runner.build_prompt(pert, src, mg)
    # Exact section ordering required by google/cellgemma-e4b README.md
    idx_pre = prompt.index(runner.PREAMBLE)
    idx_pert = prompt.index("Drug name: Panobinostat")
    idx_src = prompt.index("Source: ACTB GAPDH ERBB2")
    idx_mg = prompt.index("Mean Global prediction: ACTB ERBB2 GAPDH")
    idx_tgt = prompt.index("Target: ")
    assert idx_pre < idx_pert < idx_src < idx_mg < idx_tgt
    assert prompt.endswith("Target: ")

    wrapped = runner.wrap_gemma4_turn(prompt)
    assert wrapped.startswith("<bos><|turn>user\n")
    assert wrapped.endswith("<turn|>\n<|turn>model\n")
    assert "<|think|>" not in wrapped


def test_stage1_residual_parsing_and_srr():
    raw = "+ERBB2 +ERBB3 +ERBB2 -MYC -TP53 +NOTAGENE"
    up, down = runner.parse_stage1_residual(raw, valid_genes={"ERBB2", "ERBB3", "MYC", "TP53"})
    assert up == ["ERBB2", "ERBB3"]  # deduplicated, rank order preserved
    assert down == ["MYC", "TP53"]
    assert runner.signed_reciprocal_rank(up, down, "ERBB2") == pytest.approx(1.0 / 10.0)
    assert runner.signed_reciprocal_rank(up, down, "ERBB3") == pytest.approx(1.0 / 11.0)
    assert runner.signed_reciprocal_rank(up, down, "MYC") == pytest.approx(-1.0 / 10.0)
    assert runner.signed_reciprocal_rank(up, down, "GAPDH") == 0.0


def test_pinned_cellgemma_revision_and_weights():
    assert re.fullmatch(r"[0-9a-f]{40}", runner.PINNED_REVISION)
    for k, sha in runner.PINNED_WEIGHT_SHA256.items():
        assert re.fullmatch(r"[0-9a-f]{64}", sha), f"Invalid SHA-256 for {k}"


# --------------------------------------------------------------------------- 2. Safety & TSI math
def test_two_sided_cardiomyocyte_tsi_and_lung_penalty():
    # Ideal drug: strong MCF7 ERBB2 up (+0.10), CM neutral (0.0), Lung neutral (0.0)
    ideal = safety_mod.compute_tsi(0.10, 0.0, 0.0, 0.0)
    # Bad drug 1: spikes ERBB2 in CM (+0.08 -> D'Uva 2015 dedifferentiation + T-DXd cardiac payload)
    cm_up = safety_mod.compute_tsi(0.10, +0.08, 0.0, 0.0)
    # Bad drug 2: suppresses ERBB2 in CM (-0.08 -> Crone/Ozcelik 2002 DCM risk)
    cm_dn = safety_mod.compute_tsi(0.10, -0.08, 0.0, 0.0)
    # Bad drug 3: spikes ERBB2 in Lung AT2 (+0.08 -> T-DXd ILD risk)
    lung_up = safety_mod.compute_tsi(0.10, 0.0, 0.0, +0.08)
    # Lung ERBB2 downregulation does NOT increase on-target T-DXd binding
    lung_dn = safety_mod.compute_tsi(0.10, 0.0, -0.05, -0.05)

    assert ideal["tsi_cm"] == pytest.approx(0.10)
    assert cm_up["tsi_cm"] == pytest.approx(0.02)
    assert cm_dn["tsi_cm"] == pytest.approx(0.02)
    assert lung_up["tsi_lung"] == pytest.approx(0.02)
    assert lung_dn["tsi_lung"] == pytest.approx(0.10)
    assert ideal["tsi_combined"] > lung_up["tsi_combined"] > cm_up["tsi_combined"]


def test_cardiotox_panel_and_hdac6_liability_audit():
    dox_like = {
        "NPPA": {"dir": 1, "rank": 0, "srr": 0.10},
        "GDF15": {"dir": 1, "rank": 2, "srr": 0.0833},
        "BAX": {"dir": 1, "rank": 5, "srr": 0.0667},
        "PPARGC1A": {"dir": -1, "rank": 4, "srr": -0.0714},
    }
    clean = {
        "NPPA": {"dir": -1, "rank": 5, "srr": -0.0667},  # down NPPA is NOT toxic
        "PPARGC1A": {"dir": 1, "rank": 2, "srr": 0.0833},  # up PPARGC1A is NOT toxic
    }
    sc_bad, hits_bad = safety_mod.compute_cardiotox_score(dox_like)
    sc_clean, hits_clean = safety_mod.compute_cardiotox_score(clean)
    assert sc_bad > 0.35
    assert len(hits_bad) == 4
    assert sc_clean == 0.0
    assert hits_clean == []

    assert safety_mod.has_blocking_liability("hdac6_hsp90_trap")
    assert safety_mod.has_blocking_liability("hsp90_degrader")
    assert safety_mod.has_blocking_liability("irreversible_pan_her")
    assert safety_mod.has_blocking_liability("anthracycline_cardiotox")
    assert not safety_mod.has_blocking_liability("")


# --------------------------------------------------------------------------- 3. Track 1 locked data audits
def test_repurposing_hub_candidates_locked_and_clean():
    p = DATA_DIR / "repurposing_hub_candidates.csv"
    assert p.is_file(), "Run Track 1 (--step hub) first"
    df = pd.read_csv(p, dtype=str).fillna("")
    assert len(df) >= 2000
    # Zero disconnected salts in canonical_smiles (required by sci_check.py)
    assert not df["canonical_smiles"].str.contains(r"\.", regex=True).any()
    # Biological positive/negative/trap controls tagged
    assert "fulvestrant" in set(df["pert_iname"].str.lower())
    vor = df[df["pert_iname"].str.lower() == "vorinostat"]
    assert len(vor) >= 1 and "hdac6_hsp90_trap" in vor.iloc[0]["liability_flag"]


def test_l1000_zero_timepoint_dose_pooling_and_scaffold_disjoint():
    full_p = DATA_DIR / "l1000_mcf7_24h_10uM.csv"
    eval_p = DATA_DIR / "l1000_eval_panel.csv"
    assert full_p.is_file() and eval_p.is_file(), "Run Track 1 (--step l1000) first"
    df = pd.read_csv(full_p)
    ev = pd.read_csv(eval_p)
    # HLTH-20586: strict single cell_id, single timepoint, single dose stratum
    assert set(df["cell_id"].unique()) == {"MCF7"}
    assert set(df["pert_itime"].unique()) == {"24 h"}
    assert len(df["pert_idose"].str.lower().unique()) == 1
    # Zero Murcko scaffold leakage between train and test
    train_scafs = set(df[df["ridge_split"] == "train"]["murcko_scaffold"])
    test_scafs = set(df[df["ridge_split"] == "test"]["murcko_scaffold"])
    assert len(train_scafs) >= 50 and len(test_scafs) >= 50
    assert len(train_scafs & test_scafs) == 0, "Murcko scaffold leakage detected!"
    assert len(ev) == int((df["ridge_split"] == "test").sum())


def test_prism_hlth20177_covariates_present():
    p = DATA_DIR / "prism_breast_viability.csv"
    assert p.is_file(), "Run Track 1 (--step prism) first"
    df = pd.read_csv(p)
    assert len(df) >= 3000
    for col in ("MCF7_raw_lfc", "MCF7_adj_lfc", "MCF7_media_id", "MCF7_growth_pattern", "is_pan_cytotoxin"):
        assert col in df.columns, f"Missing HLTH-20177 column: {col}"
    # Verify adjustment actually alters raw LFCs (not a no-op)
    valid = df[["MCF7_raw_lfc", "MCF7_adj_lfc"]].dropna()
    assert len(valid) >= 1000
    assert not np.allclose(valid["MCF7_raw_lfc"].values, valid["MCF7_adj_lfc"].values)


def test_tissue_baselines_complete_and_valid():
    p = DATA_DIR / "baselines_tissues.json"
    assert p.is_file(), "Run Track 1 (--step tissues) first"
    prof = json.loads(p.read_text(encoding="utf-8"))
    for key in ("cardiomyocyte_healthy", "lung_at1_healthy", "lung_at2_healthy", "mcf7_tahoe_proxy", "mcf7_l1000_proxy"):
        assert key in prof, f"Missing baseline profile: {key}"
        assert len(prof[key]["source_top1000"]) == 1000
        assert len(prof[key]["mean_global_top1000"]) == 1000
        assert prof[key]["erbb2_ctrl_log1p"] is not None and prof[key]["erbb2_ctrl_log1p"] > 0


# --------------------------------------------------------------------------- 4. End-to-end dry-run & checkpointing
def test_dry_run_checkpoint_resume_and_ranking(tmp_path):
    baselines = json.loads((DATA_DIR / "baselines_tissues.json").read_text(encoding="utf-8"))
    hub_df = pd.read_csv(DATA_DIR / "repurposing_hub_candidates.csv", dtype=str).fillna("")
    jobs = runner.build_smoke_jobs(hub_df)[:4]
    out_jsonl = tmp_path / "smoke_test.jsonl"

    n1 = runner.run_batch(None, jobs, baselines, out_jsonl, checkpoint_every=2, dry_run=True)
    assert n1 == len(jobs)
    # Second call must skip all completed records (0 written)
    n2 = runner.run_batch(None, jobs, baselines, out_jsonl, checkpoint_every=2, dry_run=True)
    assert n2 == 0

    # Verify safety ranking + .smi writer on synthetic safety JSONL
    safety_jobs = []
    for j in jobs:
        for tk in ("mcf7_tahoe_proxy", "cardiomyocyte_healthy", "lung_at1_healthy", "lung_at2_healthy"):
            safety_jobs.append({**j, "tissue_key": tk, "seed": 20515, "use_stage2": False})
    safety_jsonl = tmp_path / "safety_test.jsonl"
    runner.run_batch(None, safety_jobs, baselines, safety_jsonl, checkpoint_every=4, dry_run=True)
    agg = safety_mod.aggregate_safety_jsonl(safety_jsonl)
    assert len(agg) == len(jobs)
    ranked, shortlist = safety_mod.rank_and_filter(agg, hub_df, top_n=5)
    assert "composite_score" in ranked.columns
    smi_out = tmp_path / "cands.smi"
    safety_mod.write_smi(shortlist, smi_out)
    for line in smi_out.read_text(encoding="utf-8").splitlines():
        if line.strip():
            assert "." not in line.split()[0]


# --------------------------------------------------------------------------- 5. Bootstrap metric math & repro.json schema
def test_bootstrap_metrics_deterministic():
    rng = np.random.default_rng(123)
    yt = rng.normal(0.0, 1.5, size=100)
    yp = yt + rng.normal(0.0, 0.3, size=100)
    m1 = eval_mod.compute_metrics(yt, yp, n_boot=200, seed=20515)
    m2 = eval_mod.compute_metrics(yt, yp, n_boot=200, seed=20515)
    assert m1 == m2
    assert m1["spearman_rho"] > 0.85
    assert m1["auroc_up"] > 0.90


def test_repro_manifest_and_pinned_requirements():
    # Verify requirements.txt satisfies sci_check.py strict pinning regex
    pin_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?==[A-Za-z0-9.!+_-]+$")
    req_lines = [
        l.split(" #", 1)[0].strip()
        for l in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    ]
    req_lines = [l for l in req_lines if l and not l.startswith("#")]
    assert len(req_lines) >= 8
    for ln in req_lines:
        assert pin_re.match(ln), f"Unpinned requirement line: {ln}"

    repro = repro_mod.build_repro_manifest(ROOT)
    if UNSOLVED_SCHEMA.is_file():
        schema = json.loads(UNSOLVED_SCHEMA.read_text(encoding="utf-8"))
        jsonschema.validate(instance=repro, schema=schema)
    # Verify every listed file exists and SHA-256 matches exactly
    for entry in repro["files"]:
        fp = ROOT / entry["path"]
        assert fp.is_file()
        assert fp.stat().st_size <= 5 * 1024 * 1024
        h = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert h == entry["sha256"]
