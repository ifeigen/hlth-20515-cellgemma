#!/usr/bin/env python3
"""Track 4: Independent mechanical verification & pre-GPU regression suite for HLTH-20515.

Verifies:
  1. Verbatim google/cellgemma-e4b prompt format, Gemma 4 EOS=[eos, <turn|>] (106), pad_token_id=0,
     default max_new_tokens=8192, default batch_size=4, and transformers>=5.18.0 GPU pin.
  2. Stage 2 ExpressionDecoder universe filtering BEFORE computing rank and len(up)/len(down).
  3. Companion gzipped full raw Stage 1 token archive & non-overwriting per-stage provenance.
  4. Calibrated baseline scales: mcf7_l1000_proxy L1000 Level 3 (mean~7.73, std~2.74, overlap>900/1000)
     and tahoe profiles sum(expm1(expr)) == 1543.0.
  5. Strict L1000 dose/timepoint stratification (HLTH-20586), zero duplicate sig_ids/persistent_ids,
     and zero Murcko-scaffold overlap between Ridge train and test splits.
  6. B0 constant predictor top_k_precision equals expected random base rate (no sort artifact).
  7. HLTH-20177 DepMap/PRISM culture-media & growth-rate adjustment + prism_status='unmeasured'.
  8. Anti-cancellation cardiomyocyte neutrality (mean |srr_seed|), complete-tissue requirement,
     7-module cardiotoxicity scoring, HDAC6/HSP90 liability exclusion, and repro.json CI validation.
"""
from __future__ import annotations

import gzip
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


# --------------------------------------------------------------------------- 1. CellGemma prompt, EOS/EOT, defaults & GPU pin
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


def test_eos_turn_token_pad_id_and_8192_defaults():
    # Blocker 1: eos_token_id must include <turn|> (106) and pad_token_id must be 0 (not eos_token_id=1)
    kw = runner.build_generate_kwargs(eos_token_id=1, eot_token_id=106, pad_token_id=0)
    assert kw["eos_token_id"] == [1, 106]
    assert 106 in kw["eos_token_id"]
    assert kw["pad_token_id"] == 0
    assert kw["pad_token_id"] != 1
    assert kw["max_new_tokens"] == 8192
    assert kw["do_sample"] is True
    assert kw["temperature"] == pytest.approx(0.7)

    # Blocker 2 & 7: CLI defaults max_new_tokens=8192 and batch_size=4
    ap = runner.build_arg_parser()
    parsed = ap.parse_args(["--stage", "smoke"])
    assert parsed.max_new_tokens == 8192
    assert parsed.batch_size == 4

    # Blocker 6: transformers>=5.18.0 for Gemma 4 Gemma4ForCausalLM
    gpu_reqs = (ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
    m = re.search(r"transformers>=([0-9]+)\.([0-9]+)", gpu_reqs)
    assert m is not None
    assert (int(m.group(1)), int(m.group(2))) >= (5, 18)


def test_stage1_residual_parsing_and_decoder_universe_filtering():
    raw = "+OOD_GENE1 +ERBB2 +OOD_GENE2 +ERBB3 -OOD_DN -MYC"
    up, down = runner.parse_stage1_residual(raw)
    assert up == ["OOD_GENE1", "ERBB2", "OOD_GENE2", "ERBB3"]
    assert down == ["OOD_DN", "MYC"]

    # Blocker 4: decoder-universe filtering MUST occur BEFORE rank and len(up)/len(down)
    decoder_genes = {"ERBB2", "ERBB3", "MYC", "TP53"}
    up_f, down_f = runner.filter_stage1_for_decoder(up, down, decoder_genes)
    assert up_f == ["ERBB2", "ERBB3"]
    assert down_f == ["MYC"]

    feat_erbb2 = runner.build_decoder_gene_features(up, down, decoder_genes, "ERBB2")
    assert feat_erbb2 is not None
    assert len(feat_erbb2) == 12
    # [is_up=1.0, rank=0.0 (NOT 1.0!), len(up_f)=2.0 (NOT 4.0!), len(down_f)=1.0 (NOT 2.0!), 0*7, 1]
    assert feat_erbb2[:4] == [1.0, 0.0, 2.0, 1.0]
    assert feat_erbb2[4:] == [0.0] * 7 + [1.0]

    feat_erbb3 = runner.build_decoder_gene_features(up, down, decoder_genes, "ERBB3")
    assert feat_erbb3[:4] == [1.0, 1.0, 2.0, 1.0]

    feat_myc = runner.build_decoder_gene_features(up, down, decoder_genes, "MYC")
    assert feat_myc[:4] == [0.0, 0.0, 2.0, 1.0]

    assert runner.build_decoder_gene_features(up, down, decoder_genes, "OOD_GENE1") is None


def test_pinned_cellgemma_revision_and_weights():
    assert re.fullmatch(r"[0-9a-f]{40}", runner.PINNED_REVISION)
    for k, sha in runner.PINNED_WEIGHT_SHA256.items():
        assert re.fullmatch(r"[0-9a-f]{64}", sha), f"Invalid SHA-256 for {k}"


# --------------------------------------------------------------------------- 2. Calibrated baseline scales (Blocker 3)
def test_tissue_baselines_calibrated_l1000_and_tahoe_1543():
    p = DATA_DIR / "baselines_tissues.json"
    assert p.is_file(), "Run Track 1 (--step tissues) first"
    prof = json.loads(p.read_text(encoding="utf-8"))

    # L1000 Level 3 quantile-mapped MCF7 scale (mean ~7.73, std ~2.74, overlap > 900/1000)
    l1 = prof["mcf7_l1000_proxy"]
    assert l1["scale_mode"] == "l1000_level3"
    assert 7.2 <= l1["ctrl_mean"] <= 8.2
    assert 2.4 <= l1["ctrl_std"] <= 3.1
    assert l1["source_vs_mg_overlap"] > 900
    assert l1["erbb2_ctrl_log1p"] > 5.0  # L1000 Level 3 scale, NOT ~0.37!
    assert len(l1["source_top1000"]) == 1000
    assert len(l1["mean_global_top1000"]) == 1000

    # Tahoe single-cell library-size normalization == 1543.0
    for key in ("cardiomyocyte_healthy", "lung_at1_healthy", "lung_at2_healthy", "mcf7_tahoe_proxy"):
        assert key in prof, f"Missing baseline profile: {key}"
        item = prof[key]
        assert item["scale_mode"] == "tahoe_1543"
        assert item["sum_expm1_ctrl"] == pytest.approx(1543.0, rel=1e-3)
        assert len(item["source_top1000"]) == 1000
        assert len(item["mean_global_top1000"]) == 1000
        assert item["erbb2_ctrl_log1p"] is not None and item["erbb2_ctrl_log1p"] > 0


# --------------------------------------------------------------------------- 3. L1000 dedup, HLTH-20586, scaffold-disjoint, PRISM HLTH-20177
def test_repurposing_hub_candidates_locked_and_clean():
    p = DATA_DIR / "repurposing_hub_candidates.csv"
    assert p.is_file(), "Run Track 1 (--step hub) first"
    df = pd.read_csv(p, dtype=str).fillna("")
    assert len(df) >= 2000
    assert not df["canonical_smiles"].str.contains(r"\.", regex=True).any()
    assert "fulvestrant" in set(df["pert_iname"].str.lower())
    vor = df[df["pert_iname"].str.lower() == "vorinostat"]
    assert len(vor) >= 1 and "hdac6_hsp90_trap" in vor.iloc[0]["liability_flag"]


def test_l1000_dedup_zero_pooling_and_scaffold_disjoint():
    breast_p = DATA_DIR / "l1000_breast_erbb2.csv"
    full_p = DATA_DIR / "l1000_mcf7_24h_10uM.csv"
    eval_p = DATA_DIR / "l1000_eval_panel.csv"
    assert breast_p.is_file() and full_p.is_file() and eval_p.is_file()

    # Zero duplicate sig_ids or persistent_ids after SigCom pagination dedup
    b_df = pd.read_csv(breast_p, dtype=str)
    assert b_df["sig_id"].nunique() == len(b_df), "Duplicate sig_id found in l1000_breast_erbb2.csv!"
    assert b_df["persistent_id"].nunique() == len(b_df), "Duplicate persistent_id found in l1000_breast_erbb2.csv!"

    # HLTH-20586: strict single cell_id, timepoint, dose
    df = pd.read_csv(full_p)
    ev = pd.read_csv(eval_p)
    assert set(df["cell_id"].unique()) == {"MCF7"}
    assert set(df["pert_itime"].unique()) == {"24 h"}
    assert len(df["pert_idose"].str.lower().unique()) == 1

    # Zero Murcko scaffold leakage
    train_scafs = set(df[df["ridge_split"] == "train"]["murcko_scaffold"])
    test_scafs = set(df[df["ridge_split"] == "test"]["murcko_scaffold"])
    assert len(train_scafs) >= 50 and len(test_scafs) >= 50
    assert len(train_scafs & test_scafs) == 0
    assert len(ev) == int((df["ridge_split"] == "test").sum())


def test_prism_hlth20177_covariates_present():
    p = DATA_DIR / "prism_breast_viability.csv"
    assert p.is_file()
    df = pd.read_csv(p)
    assert len(df) >= 3000
    for col in ("MCF7_raw_lfc", "MCF7_adj_lfc", "MCF7_media_id", "MCF7_growth_pattern", "pancancer_adj_median_lfc", "is_pan_cytotoxin"):
        assert col in df.columns
    valid = df[["MCF7_raw_lfc", "MCF7_adj_lfc"]].dropna()
    assert len(valid) >= 1000
    assert not np.allclose(valid["MCF7_raw_lfc"].values, valid["MCF7_adj_lfc"].values)


# --------------------------------------------------------------------------- 4. B0 top-k base rate & bootstrap determinism
def test_b0_constant_top_k_precision_base_rate_and_bootstrap():
    y_bin = np.array([1] * 25 + [0] * 175)
    y_const = np.full(200, -0.31, dtype=float)
    base_rate = 25.0 / 200.0
    assert eval_mod.top_k_precision(y_bin, y_const, 10) == pytest.approx(base_rate)
    assert eval_mod.top_k_precision(y_bin, y_const, 20) == pytest.approx(base_rate)

    rng = np.random.default_rng(123)
    yt = rng.normal(0.0, 1.5, size=100)
    yp = yt + rng.normal(0.0, 0.3, size=100)
    m1 = eval_mod.compute_metrics(yt, yp, n_boot=200, seed=20515)
    m2 = eval_mod.compute_metrics(yt, yp, n_boot=200, seed=20515)
    assert m1 == m2
    assert m1["spearman_rho"] > 0.85


# --------------------------------------------------------------------------- 5. Safety anti-cancellation, completeness & PRISM status
def test_safety_rejects_incomplete_tissues_and_sign_canceling_cm_seeds(tmp_path):
    hub_df = pd.read_csv(DATA_DIR / "repurposing_hub_candidates.csv", dtype=str).fillna("")
    # Pick 3 clean sci_check_pass non-liability non-control systemic organic drugs
    clean_pool = hub_df[
        (hub_df["sci_check_pass"].str.lower() == "true")
        & (hub_df["liability_flag"] == "")
        & (hub_df["control_tag"] == "")
        & (~hub_df["pert_iname"].str.lower().isin(safety_mod.NON_SYSTEMIC_EXCLUSIONS.keys()))
        & (hub_df["qed"].astype(float) >= 0.5)
        & (hub_df["lipinski_violations"].astype(int) <= 1)
    ].head(3).reset_index(drop=True)
    d_good, d_cancel, d_incomp = clean_pool.iloc[0], clean_pool.iloc[1], clean_pool.iloc[2]

    def rec(row, tk, seed, srr, n_tok=4000):
        return {
            "drug_key": row["inchikey"],
            "drug_name": row["pert_iname"],
            "inchikey": row["inchikey"],
            "smiles": row["canonical_smiles"],
            "tissue_key": tk,
            "seed": seed,
            "n_generated_tokens": n_tok,
            "erbb2_srr": srr,
            "tracked_genes": {},
        }

    records = [
        # d_good: complete, >=2 pos MCF7 seeds, >=2 non-collapsed neutral CM seeds & Lung
        rec(d_good, "mcf7_tahoe_proxy", 20515, +0.08),
        rec(d_good, "mcf7_tahoe_proxy", 20516, +0.07),
        rec(d_good, "cardiomyocyte_healthy", 20515, 0.0, n_tok=4000),
        rec(d_good, "cardiomyocyte_healthy", 20516, 0.0, n_tok=4000),
        rec(d_good, "lung_at1_healthy", 20515, 0.0),
        rec(d_good, "lung_at2_healthy", 20515, 0.0),
        # d_cancel: CM seeds are +0.08 and -0.08 -> signed mean 0.0, but mean(|srr|) = 0.08 -> MUST FAIL!
        rec(d_cancel, "mcf7_tahoe_proxy", 20515, +0.09),
        rec(d_cancel, "mcf7_tahoe_proxy", 20516, +0.09),
        rec(d_cancel, "cardiomyocyte_healthy", 20515, +0.08, n_tok=4000),
        rec(d_cancel, "cardiomyocyte_healthy", 20516, -0.08, n_tok=4000),
        rec(d_cancel, "lung_at1_healthy", 20515, 0.0),
        rec(d_cancel, "lung_at2_healthy", 20515, 0.0),
        # d_incomp: missing lung_at2_healthy -> MUST FAIL complete_tissues!
        rec(d_incomp, "mcf7_tahoe_proxy", 20515, +0.09),
        rec(d_incomp, "mcf7_tahoe_proxy", 20516, +0.09),
        rec(d_incomp, "cardiomyocyte_healthy", 20515, 0.0, n_tok=4000),
        rec(d_incomp, "cardiomyocyte_healthy", 20516, 0.0, n_tok=4000),
        rec(d_incomp, "lung_at1_healthy", 20515, 0.0),
    ]
    jpath = tmp_path / "safety_edge.jsonl"
    jpath.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    agg = safety_mod.aggregate_safety_jsonl(jpath)
    fake_prism = pd.DataFrame([{
        "pert_iname": d_good["pert_iname"],
        "MCF7_raw_lfc": -0.2,
        "MCF7_adj_lfc": -0.1,
        "MCF7_media_id": "DMEM",
        "pancancer_median_lfc": -0.1,
        "pancancer_adj_median_lfc": -0.05,
        "is_pan_cytotoxin": 0,
    }])
    ranked, shortlist, controls = safety_mod.rank_and_filter(agg, hub_df, prism_df=fake_prism, top_n=5)
    by_ik = ranked.set_index("inchikey")

    assert bool(by_ik.loc[d_good["inchikey"], "all_filters_pass"]) is True
    assert bool(by_ik.loc[d_good["inchikey"], "cm_safety_evaluable"]) is True
    assert by_ik.loc[d_good["inchikey"], "prism_status"] == "measured"

    # Sign-canceling CM seeds MUST fail pass_cm_erbb2_neutral
    assert by_ik.loc[d_cancel["inchikey"], "cm_erbb2_srr_mean"] == pytest.approx(0.0)
    assert by_ik.loc[d_cancel["inchikey"], "cm_erbb2_abs_srr_mean"] == pytest.approx(0.08)
    assert bool(by_ik.loc[d_cancel["inchikey"], "pass_cm_erbb2_neutral"]) is False
    assert bool(by_ik.loc[d_cancel["inchikey"], "all_filters_pass"]) is False
    assert by_ik.loc[d_cancel["inchikey"], "prism_status"] == "unmeasured"

    # Incomplete tissue record MUST fail pass_complete_tissues & all_filters_pass
    assert bool(by_ik.loc[d_incomp["inchikey"], "pass_complete_tissues"]) is False
    assert bool(by_ik.loc[d_incomp["inchikey"], "all_filters_pass"]) is False


def test_gate_v3_hardened_shortlist_controls_and_cm_collapse():
    short_p = RESULTS_DIR / "shortlist_final.csv"
    smi_p = RESULTS_DIR / "shortlist_candidates.smi"
    all_p = RESULTS_DIR / "safety_ranked_all.csv"
    ctrl_p = RESULTS_DIR / "safety_controls_audit.csv"
    if not short_p.is_file():
        pytest.skip("Post-compute safety artifacts not present")

    short_df = pd.read_csv(short_p)
    all_df = pd.read_csv(all_p)
    ctrl_df = pd.read_csv(ctrl_p)
    smi_names = {
        line.strip().split()[-1].lower()
        for line in smi_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    short_names = set(short_df["drug_name"].astype(str).str.lower())

    # (a) Controls, arsenic/non-organic, L1000-refuted, and low-seed-consistency drugs MUST be absent
    forbidden = {
        "sunitinib", "lovastatin", "alpelisib", "lapatinib", "doxorubicin",
        "roxarsone", "resveratrol", "sonidegib", "tinidazole", "riociguat",
        "rivastigmine", "flucytosine", "piroxicam", "caprylic-acid",
    }
    assert (short_names & forbidden) == set(), f"Forbidden drugs found in shortlist_final.csv: {short_names & forbidden}"
    assert (smi_names & forbidden) == set(), f"Forbidden drugs found in shortlist_candidates.smi: {smi_names & forbidden}"
    assert (short_df["control_tag"].isna() | (short_df["control_tag"].astype(str) == "")).all()
    assert (short_df["mcf7_n_pos_seeds"] >= 2).all()
    assert short_df["pass_organic_medchem"].all()
    measured_l1000 = short_df["l1000_exp_erbb2_modz"].dropna()
    assert (measured_l1000 >= 0.5).all()

    # Controls exported cleanly to safety_controls_audit.csv
    ctrl_names = set(ctrl_df["drug_name"].astype(str).str.lower())
    assert {"sunitinib", "doxorubicin", "fulvestrant", "lapatinib", "alpelisib"}.issubset(ctrl_names)

    # (b) CM OOD premature-EOS collapse detection flags <50-token runs (doxorubicin, doravirine)
    by_name = all_df.set_index(all_df["drug_name"].astype(str).str.lower())
    for cname in ("doxorubicin", "doravirine"):
        assert by_name.loc[cname, "cm_median_tokens"] < 50
        assert bool(by_name.loc[cname, "cm_safety_evaluable"]) is False
        assert by_name.loc[cname, "cm_safety_status"] == "ood_collapsed_unassessed"
        assert pd.isna(by_name.loc[cname, "cm_cardiotox_score_noncollapsed"])
        assert pd.isna(by_name.loc[cname, "composite_score"])

    # Evaluable candidates MUST strictly precede ood_collapsed_unassessed in shortlist_final.csv
    eval_flags = list(short_df["cm_safety_evaluable"].astype(bool))
    assert eval_flags == sorted(eval_flags, reverse=True)

    # Post-hoc raw token markers extracted for Lung ILD and MCF-7 axis
    for col in ("lung_ild_score", "lung_ild_up_count", "mcf7_MKI67_srr", "mcf7_TOP2A_srr", "mcf7_CDKN1A_srr", "mcf7_ERBB3_srr"):
        assert col in all_df.columns and col in short_df.columns
        assert all_df[col].notna().sum() == len(all_df)


def test_cardiotox_panel_and_hdac6_liability_audit():
    dox_like = {
        "NPPA": {"dir": 1, "rank": 0, "srr": 0.10},
        "GDF15": {"dir": 1, "rank": 2, "srr": 0.0833},
        "BAX": {"dir": 1, "rank": 5, "srr": 0.0667},
        "PPARGC1A": {"dir": -1, "rank": 4, "srr": -0.0714},
    }
    sc_bad, hits_bad = safety_mod.compute_cardiotox_score(dox_like)
    assert sc_bad > 0.35 and len(hits_bad) == 4
    assert safety_mod.has_blocking_liability("hdac6_hsp90_trap")
    assert safety_mod.has_blocking_liability("hsp90_degrader")
    assert safety_mod.has_blocking_liability("", control_tag="cardiotox_ctrl_tki")
    assert not safety_mod.has_blocking_liability("")
    # RDKit organic medchem rejects arsenic in roxarsone
    rox_audit = safety_mod.audit_organic_medchem("O=[N+]([O-])c1cc([As](=O)(O)O)ccc1O")
    assert rox_audit["pass_organic_medchem"] is False
    assert "As" in rox_audit["non_organic_elements"]


# --------------------------------------------------------------------------- 6. Dry-run raw gzipped tokens, resume & per-stage provenance
def test_dry_run_batched_raw_tokens_resume_and_provenance(tmp_path):
    baselines = json.loads((DATA_DIR / "baselines_tissues.json").read_text(encoding="utf-8"))
    hub_df = pd.read_csv(DATA_DIR / "repurposing_hub_candidates.csv", dtype=str).fillna("")
    jobs = runner.build_smoke_jobs(hub_df)[:5]
    out_jsonl = tmp_path / "smoke.jsonl"
    raw_gz = tmp_path / "smoke_raw_tokens.jsonl.gz"

    n1 = runner.run_batch(None, jobs, baselines, out_jsonl, raw_gz, checkpoint_every=3, batch_size=2, dry_run=True)
    assert n1 == len(jobs)
    # Deterministic second run on fresh path must produce identical erbb2_srr (SHA-256 seed, not salted hash())
    out_jsonl_2 = tmp_path / "smoke2.jsonl"
    runner.run_batch(None, jobs, baselines, out_jsonl_2, tmp_path / "smoke2_raw.jsonl.gz", checkpoint_every=3, batch_size=2, dry_run=True)
    r1 = [json.loads(l) for l in out_jsonl.read_text().splitlines()]
    r2 = [json.loads(l) for l in out_jsonl_2.read_text().splitlines()]
    assert [x["erbb2_srr"] for x in r1] == [x["erbb2_srr"] for x in r2]
    assert all("n_generated_tokens" in x and "hit_max_new_tokens" in x for x in r1)

    # Companion gzipped raw token archive must contain every record
    with gzip.open(raw_gz, "rt", encoding="utf-8") as gfh:
        raw_recs = [json.loads(l) for l in gfh if l.strip()]
    assert len(raw_recs) == len(jobs)
    assert all(len(rr["raw_text"]) > 0 for rr in raw_recs)

    # Resume idempotency: second call writes 0 new items
    n2 = runner.run_batch(None, jobs, baselines, out_jsonl, raw_gz, checkpoint_every=3, batch_size=2, dry_run=True)
    assert n2 == 0

    # Per-stage provenance merge never overwrites earlier stages
    prov_p = tmp_path / "run_provenance.json"
    runner.merge_stage_provenance(prov_p, "smoke", {"decoders_used": ["l1000"]})
    runner.merge_stage_provenance(prov_p, "benchmark", {"decoders_used": ["l1000"]})
    doc = json.loads(prov_p.read_text(encoding="utf-8"))
    assert "smoke" in doc["stages"] and "benchmark" in doc["stages"]
    assert doc["stages"]["benchmark"]["decoders_used"] == ["l1000"]


# --------------------------------------------------------------------------- 7. repro.json & pinned requirements.txt
def test_repro_manifest_and_pinned_requirements():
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
    for entry in repro["files"]:
        fp = ROOT / entry["path"]
        assert fp.is_file()
        assert fp.stat().st_size <= 5 * 1024 * 1024
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == entry["sha256"]
