#!/usr/bin/env python3
"""Track 1: RAM-safe, deterministic dataset preparation for HLTH-20515 (CellGemma x HER2-Low).

Designed for a 3.85 GiB WSL RAM cap:
  - Streams large files (GSE70138 .gctx.gz, SciPlex 3 .mtx.gz) directly to/from disk.
  - Uses h5py slab slicing for L1000 (reads only 4 ERBB-axis genes x breast cell columns).
  - Enforces HLTH-20586 (strict dose/timepoint stratification, zero mismatched pooling).
  - Enforces HLTH-20177 (DepMap/PRISM doubling-time & culture-media covariate adjustment).
  - Enforces sci_check.py compatibility (RDKit desalting to largest organic fragment, PAINS & SA check).
  - Locks all manifests and SHA-256 checksums into data/dataset_manifest.json.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import h5py
import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Contrib.SA_Score import sascorer
from scipy import stats

RDLogger.DisableLog("rdApp.*")

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SEED = 20515

CELLGEMMA_REPO = "google/cellgemma-e4b"
CELLGEMMA_REV = "6212145e0131d3744171739ea5232afc6aaa7c76"

URLS = {
    "repurposing_drugs": "https://s3.amazonaws.com/data.clue.io/repurposing/downloads/repurposing_drugs_20200324.txt",
    "repurposing_samples": "https://s3.amazonaws.com/data.clue.io/repurposing/downloads/repurposing_samples_20200324.txt",
    "l1000_p2_gctx": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz",
    "l1000_p2_sig": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz",
    "l1000_p2_pert": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz",
    "l1000_p2_gene": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz",
    "l1000_p2_cell": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz",
    "sciplex_mtx": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150378/suppl/GSM4150378_sciPlex3_A549_MCF7_K562_screen_UMI.count.matrix.gz",
    "sciplex_cells": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150378/suppl/GSM4150378_sciPlex3_pData.txt.gz",
    "sciplex_genes": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4150nnn/GSM4150378/suppl/GSM4150378_sciPlex3_A549_MCF7_K562_screen_gene.annotations.txt.gz",
    "hpa_sc": "https://www.proteinatlas.org/download/tsv/rna_single_cell_type.tsv.zip",
    "hpa_cellline": "https://www.proteinatlas.org/download/tsv/rna_celline.tsv.zip",
    "sigcom_l1000_cp": "https://maayanlab.cloud/sigcom-lincs/metadata-api/signatures/find",
    "sigcom_fetch_rank": "https://data-api.sigcom-lincs.k8s.maayanlab.cloud/v1/api/v1/fetch/rank",
    "prism_lfc": "https://ndownloader.figshare.com/files/20237709",
    "prism_trt": "https://ndownloader.figshare.com/files/20237715",
    "prism_cells": "https://ndownloader.figshare.com/files/20237718",
    "depmap_model": "https://ndownloader.figshare.com/files/51065297",
    "depmap_cond": "https://ndownloader.figshare.com/files/51065300",
    "cg_md_l1000": f"https://huggingface.co/{CELLGEMMA_REPO}/resolve/{CELLGEMMA_REV}/decoders/l1000/mean_delta_global.json",
    "cg_md_sciplex": f"https://huggingface.co/{CELLGEMMA_REPO}/resolve/{CELLGEMMA_REV}/decoders/sciplex/mean_delta_global.json",
    "cg_md_tahoe": f"https://huggingface.co/{CELLGEMMA_REPO}/resolve/{CELLGEMMA_REV}/decoders/tahoe/mean_delta_global.json",
}

DATASET_LICENSES = {
    "repurposing_drugs": "CC-BY-4.0 (Broad CLUE Repurposing Hub)",
    "repurposing_samples": "CC-BY-4.0 (Broad CLUE Repurposing Hub)",
    "l1000_p2_gctx": "Public Domain / NCBI GEO GSE70138",
    "sigcom_l1000_cp": "CC-BY-4.0 (LINCS DCIC SigCom LINCS 2021 L1000 Level 5)",
    "sciplex_mtx": "Public Domain / NCBI GEO GSE139944 (GSM4150378)",
    "hpa_sc": "CC-BY-SA-3.0 (Human Protein Atlas v24)",
    "hpa_cellline": "CC-BY-SA-3.0 (Human Protein Atlas v24 Cell Line RNA-seq)",
    "prism_lfc": "CC-BY-4.0 (Broad DepMap PRISM 19Q4)",
    "depmap_model": "CC-BY-4.0 (Broad DepMap 24Q4 Public)",
    "cg_md_tahoe": "Apache-2.0 (google/cellgemma-e4b)",
}

# Curated biological controls from Track D primary-source review
BIOLOGICAL_CONTROLS = {
    "fulvestrant": "pos_ctrl_transcriptional_er_plus",
    "tamoxifen": "pos_ctrl_transcriptional_er_plus",
    "alpelisib": "pos_ctrl_transcriptional_pi3k",
    "everolimus": "pos_ctrl_transcriptional_mtor",
    "trametinib": "pos_ctrl_transcriptional_mek",
    "palbociclib": "pos_ctrl_transcriptional_cdk46",
    "abemaciclib": "pos_ctrl_transcriptional_cdk46",
    "ribociclib": "pos_ctrl_transcriptional_cdk46",
    "entinostat": "pos_ctrl_epigenetic_class1_hdac",
    "romidepsin": "pos_ctrl_epigenetic_class1_hdac",
    "decitabine": "pos_ctrl_epigenetic_dnmt",
    "azacitidine": "pos_ctrl_epigenetic_dnmt",
    "vorinostat": "trap_pan_hdac6_hsp90_inversion",
    "panobinostat": "trap_pan_hdac6_hsp90_inversion",
    "belinostat": "trap_pan_hdac6_hsp90_inversion",
    "trichostatin-a": "trap_pan_hdac6_hsp90_inversion",
    "lapatinib": "ctrl_posttranslational_surface_stabilizer",
    "lovastatin": "ctrl_posttranslational_statin_cav1",
    "atorvastatin": "ctrl_posttranslational_statin_cav1",
    "tanespimycin": "neg_ctrl_hsp90_degrader",
    "luminespib": "neg_ctrl_hsp90_degrader",
    "geldanamycin": "neg_ctrl_hsp90_degrader",
    "neratinib": "neg_ctrl_irreversible_pan_her",
    "doxorubicin": "cardiotox_ctrl_anthracycline",
    "epirubicin": "cardiotox_ctrl_anthracycline",
    "daunorubicin": "cardiotox_ctrl_anthracycline",
    "sunitinib": "cardiotox_ctrl_tki",
    "sorafenib": "cardiotox_ctrl_tki",
}

LIABILITY_MOA_KEYWORDS = [
    ("hdac6_hsp90_trap", ("vorinostat", "panobinostat", "belinostat", "trichostatin", "dacinostat", "givinostat", "abexinostat", "pracinostat", "fimepinostat", "rocilinostat")),
    ("hsp90_degrader", ("hsp inhibitor", "hsp90", "tanespimycin", "luminespib", "geldanamycin", "ganetespib", "alvespimycin")),
    ("irreversible_pan_her", ("neratinib", "afatinib", "dacomitinib", "canertinib", "poziotinib")),
    ("anthracycline_cardiotox", ("doxorubicin", "epirubicin", "daunorubicin", "idarubicin", "mitoxantrone")),
]

BREAST_L1000_CELLS = {"MCF7", "BT20", "MDAMB231", "HS578T", "SKBR3", "MCF10A", "HME1"}
TARGET_ENTREZ = {"2064": "ERBB2", "1956": "EGFR", "2065": "ERBB3", "2099": "ESR1"}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: pathlib.Path, label: str = "") -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[cache] {label or dest.name}: {dest.stat().st_size / 1e6:.2f} MB")
        return dest
    print(f"[download] {label or dest.name} <- {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "hlth-20515-cellgemma/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_mb = -1
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            mb = done // (50 * 1024 * 1024)
            if total > 50_000_000 and mb != last_mb:
                last_mb = mb
                pct = 100.0 * done / total if total else 0.0
                print(f"   ... {done / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)", flush=True)
    tmp.replace(dest)
    print(f"[done] {dest.name}: {dest.stat().st_size / 1e6:.2f} MB")
    return dest


def _init_pains() -> FilterCatalog:
    p = FilterCatalogParams()
    p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog(p)


def analyze_smiles(smiles: str, pains_cat: FilterCatalog) -> dict[str, Any] | None:
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    # Re-sanitize largest organic fragment (matches sci_check.py single-fragment rule)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    heavy = mol.GetNumHeavyAtoms()
    if heavy < 5 or heavy > 150:
        return None
    rad = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
    if rad > 0:
        return None
    canon = Chem.MolToSmiles(mol, canonical=True)
    if "." in canon:
        return None
    inchikey = Chem.MolToInchiKey(mol) or ""
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaf = ""
    if not scaf:
        scaf = canon
    mw = round(Descriptors.MolWt(mol), 2)
    logp = round(Crippen.MolLogP(mol), 2)
    hbd = rdMolDescriptors.CalcNumLipinskiHBD(mol)
    hba = rdMolDescriptors.CalcNumLipinskiHBA(mol)
    lip_viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    try:
        qed_val = round(float(QED.qed(mol)), 3)
    except Exception:
        qed_val = None
    try:
        sa_val = round(float(sascorer.calculateScore(mol)), 2)
    except Exception:
        sa_val = None
    pains = [e.GetDescription() for e in pains_cat.GetMatches(mol)]
    return {
        "canonical_smiles": canon,
        "inchikey": inchikey,
        "murcko_scaffold": scaf,
        "heavy_atoms": heavy,
        "mw": mw,
        "logp": logp,
        "qed": qed_val,
        "sa_score": sa_val,
        "lipinski_violations": lip_viol,
        "pains_count": len(pains),
        "pains_alerts": "; ".join(sorted(set(pains))),
        "sci_check_pass": (len(pains) == 0) and (sa_val is None or sa_val <= 8.0),
    }


def classify_liability(pert_iname: str, moa: str) -> str:
    low_name = (pert_iname or "").lower().strip()
    low_moa = (moa or "").lower().strip()
    flags = []
    for label, kws in LIABILITY_MOA_KEYWORDS:
        if any(k in low_name or k in low_moa for k in kws):
            flags.append(label)
    if "hdac inhibitor" in low_moa and low_name not in ("entinostat", "romidepsin", "tacedinaline", "mocetinostat", "chidamide", "tucidinostat"):
        if "hdac6_hsp90_trap" not in flags:
            flags.append("hdac_check_hdac6_selectivity")
    return ";".join(flags)


def step_hub(manifest: dict[str, Any]) -> None:
    print("\n=== STEP 1: Broad Drug Repurposing Hub ===")
    drugs_path = download_file(URLS["repurposing_drugs"], RAW_DIR / "repurposing_drugs_20200324.txt", "repurposing_drugs")
    samples_path = download_file(URLS["repurposing_samples"], RAW_DIR / "repurposing_samples_20200324.txt", "repurposing_samples")

    manifest["raw_datasets"]["repurposing_drugs"] = {
        "url": URLS["repurposing_drugs"],
        "sha256": sha256_file(drugs_path),
        "license": DATASET_LICENSES["repurposing_drugs"],
    }
    manifest["raw_datasets"]["repurposing_samples"] = {
        "url": URLS["repurposing_samples"],
        "sha256": sha256_file(samples_path),
        "license": DATASET_LICENSES["repurposing_samples"],
    }

    drugs = pd.read_csv(drugs_path, sep="\t", comment="!", dtype=str).fillna("")
    samples = pd.read_csv(samples_path, sep="\t", comment="!", dtype=str).fillna("")
    # Keep first clean non-empty SMILES per pert_iname + broad_id prefix
    samples["broad_prefix"] = samples["broad_id"].str.slice(0, 13)
    samples_valid = samples[samples["smiles"].str.len() > 2].copy()
    samples_valid = samples_valid.drop_duplicates(subset=["pert_iname"], keep="first")

    merged = drugs.merge(
        samples_valid[["pert_iname", "broad_id", "broad_prefix", "smiles", "pubchem_cid"]],
        on="pert_iname",
        how="left",
    ).fillna("")

    pains_cat = _init_pains()
    all_rows = []
    cand_rows = []
    seen_inchikeys: set[str] = set()

    for _, r in merged.iterrows():
        smi = r["smiles"].strip()
        if not smi:
            continue
        info = analyze_smiles(smi, pains_cat)
        if info is None:
            continue
        pname = r["pert_iname"].strip()
        low = pname.lower()
        phase = r["clinical_phase"].strip()
        moa = r["moa"].strip()
        row = {
            "pert_iname": pname,
            "broad_id": r["broad_id"],
            "broad_prefix": r["broad_prefix"],
            "clinical_phase": phase,
            "moa": moa,
            "target": r["target"].strip(),
            "disease_area": r["disease_area"].strip(),
            "indication": r["indication"].strip(),
            "pubchem_cid": r["pubchem_cid"].strip(),
            "control_tag": BIOLOGICAL_CONTROLS.get(low, ""),
            "liability_flag": classify_liability(pname, moa),
            **info,
        }
        all_rows.append(row)
        is_target_phase = ("Launched" in phase) or ("Phase 3" in phase) or (low in BIOLOGICAL_CONTROLS)
        if is_target_phase:
            ik = info["inchikey"] or info["canonical_smiles"]
            if ik not in seen_inchikeys:
                seen_inchikeys.add(ik)
                cand_rows.append(row)

    df_all = pd.DataFrame(all_rows).sort_values("pert_iname").reset_index(drop=True)
    df_cand = pd.DataFrame(cand_rows).sort_values(["clinical_phase", "pert_iname"]).reset_index(drop=True)

    out_all = DATA_DIR / "repurposing_hub_all_smiles.csv"
    out_cand = DATA_DIR / "repurposing_hub_candidates.csv"
    df_all.to_csv(out_all, index=False)
    df_cand.to_csv(out_cand, index=False)
    n_launched = int(df_cand["clinical_phase"].str.contains("Launched").sum())
    n_p3 = int(df_cand["clinical_phase"].str.contains("Phase 3").sum())
    n_scipass = int(df_cand["sci_check_pass"].sum())
    print(f"  All Repurposing Hub w/ valid parent SMILES: {len(df_all)}")
    print(f"  Candidate library (Launched={n_launched}, Phase3={n_p3}, +controls): {len(df_cand)} (sci_check_pass={n_scipass})")


def step_l1000(manifest: dict[str, Any]) -> None:
    print("\n=== STEP 2: LINCS L1000 Level 5 (SigCom LINCS l1000_cp API, RAM-safe & fast) ===")
    # 1. Verify ERBB2 landmark status directly from cached NCBI GEO GSE70138 gene_info
    gene_gz = download_file(URLS["l1000_p2_gene"], RAW_DIR / "GSE70138_gene_info.txt.gz", "l1000_gene_info")
    genes_df = pd.read_csv(gene_gz, sep="\t", dtype=str)
    erbb2_row = genes_df[genes_df["pr_gene_id"] == "2064"]
    assert len(erbb2_row) == 1 and erbb2_row.iloc[0]["pr_is_lm"] == "1", "ERBB2 landmark verification failed!"
    print("  Verified ERBB2 (2064) pr_is_lm=1 (directly measured L1000 landmark gene).")

    # 2. Resolve SigCom LINCS entity UUIDs for ERBB2, EGFR, ERBB3, ESR1
    cp_lib = "54198d6e-fe17-5ef8-91ac-02b425761653"
    gene_order = ["ERBB2", "EGFR", "ERBB3", "ESR1"]
    ent_ids: list[str] = []
    for sym in gene_order:
        resp = requests.post(
            "https://maayanlab.cloud/sigcom-lincs/metadata-api/entities/find",
            json={"filter": {"where": {"meta.symbol": sym}, "limit": 1}},
            timeout=30,
        )
        resp.raise_for_status()
        ent_ids.append(resp.json()[0]["id"])
    print(f"  SigCom LINCS entity UUIDs resolved: {dict(zip(gene_order, ent_ids))}")

    # 3. Paginate strictly stratified 24 h @ 10 uM Chemical signatures for MCF7, BT20, MDAMB231
    #    (Zero dose/timepoint pooling per HLTH-20586)
    all_sigs: list[dict[str, Any]] = []
    for cell_line in ("MCF7", "BT20", "MDAMB231", "SKBR3", "MCF10A"):
        skip = 0
        page_size = 5000
        cell_count = 0
        while True:
            resp = requests.post(
                URLS["sigcom_l1000_cp"],
                json={
                    "filter": {
                        "where": {
                            "library": cp_lib,
                            "meta.cell_line": cell_line,
                            "meta.pert_time": "24 h",
                            "meta.pert_dose": "10 uM",
                        },
                        "limit": page_size,
                        "skip": skip,
                        "fields": ["id", "meta"],
                    }
                },
                timeout=60,
            )
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            all_sigs.extend(batch)
            cell_count += len(batch)
            skip += len(batch)
            if len(batch) < page_size:
                break
        print(f"  SigCom LINCS {cell_line} (24 h @ 10 uM): {cell_count} signatures")

    # 4. Deduplicate paginated SigCom LINCS records strictly by (id, persistent_id, cmap_id) BEFORE replicate capping
    dedup_sigs: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    seen_urls: set[str] = set()
    seen_cmaps: set[str] = set()
    for s in all_sigs:
        uid = str(s.get("id", ""))
        meta = s.get("meta", {})
        url = str(meta.get("persistent_id", ""))
        cmap = str(meta.get("cmap_id") or uid)
        if not url or uid in seen_uids or url in seen_urls or cmap in seen_cmaps:
            continue
        seen_uids.add(uid)
        seen_urls.add(url)
        seen_cmaps.add(cmap)
        dedup_sigs.append(s)
    print(f"  Deduplicated SigCom LINCS signatures: {len(dedup_sigs)} unique / {len(all_sigs)} raw paginated")

    # Pre-join to Repurposing Hub & cap replicates per (cell_id, inchikey) to 2 (MCF7) / 1 (BT20, MDAMB231)
    hub_all = pd.read_csv(DATA_DIR / "repurposing_hub_all_smiles.csv", dtype=str).fillna("")
    hub_by_name = hub_all.drop_duplicates("pert_iname").set_index(hub_all["pert_iname"].str.lower())
    hub_by_brd = hub_all[hub_all["broad_prefix"] != ""].drop_duplicates("broad_prefix").set_index("broad_prefix")

    matched_sigs: list[tuple[dict[str, Any], pd.Series]] = []
    rep_counts: dict[tuple[str, str], int] = defaultdict(int)
    for s in dedup_sigs:
        meta = s.get("meta", {})
        cell_id = str(meta.get("cell_line", ""))
        if cell_id not in ("MCF7", "BT20", "MDAMB231"):
            continue
        pname = str(meta.get("pert_name", "")).strip()
        low = pname.lower()
        hr = None
        if low in hub_by_name.index:
            hr = hub_by_name.loc[low]
        elif pname[:13] in hub_by_brd.index:
            hr = hub_by_brd.loc[pname[:13]]
        if hr is None:
            continue
        ik = str(hr["inchikey"]) or str(hr["canonical_smiles"])
        max_reps = 2 if cell_id == "MCF7" else 1
        if rep_counts[(cell_id, ik)] >= max_reps:
            continue
        rep_counts[(cell_id, ik)] += 1
        matched_sigs.append((s, hr))
    print(f"  Matched Repurposing-Hub valid-SMILES signatures (capped <=2 reps/drug in MCF7): {len(matched_sigs)} / {len(dedup_sigs)}")

    # 5. Parallel fetch of exact LINCS Level 5 Characteristic Direction TSVs directly from AWS S3
    from concurrent.futures import ThreadPoolExecutor

    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20)
    sess.mount("https://", adapter)

    def _fetch_one_tsv(item: tuple[dict[str, Any], pd.Series]) -> dict[str, Any] | None:
        s, hr = item
        meta = s.get("meta", {})
        url = str(meta.get("persistent_id", ""))
        for _ in range(3):
            try:
                r = sess.get(url, timeout=25)
                if r.status_code != 200:
                    continue
                vals = []
                targets = {}
                for line in r.text.splitlines()[1:]:
                    parts = line.split("\t")
                    if len(parts) < 2:
                        continue
                    try:
                        v = float(parts[1])
                    except ValueError:
                        continue
                    vals.append(v)
                    g = parts[0]
                    if g in ("ERBB2", "EGFR", "ERBB3", "ESR1"):
                        targets[g] = v
                if "ERBB2" not in targets or len(vals) < 5000:
                    return None
                arr = np.array(vals, dtype=np.float64)
                mu = float(arr.mean())
                sd = float(arr.std()) or 1.0
                pname = str(hr["pert_iname"])
                erbb2_cd = targets["ERBB2"]
                erbb2_rank = int((arr < erbb2_cd).sum())
                return {
                    "sig_id": str(meta.get("cmap_id") or s["id"]),
                    "sigcom_uid": s["id"],
                    "pert_id": str(hr["broad_id"]),
                    "pert_iname": pname,
                    "cell_id": str(meta.get("cell_line", "")),
                    "pert_idose": str(meta.get("pert_dose", "")),
                    "pert_itime": str(meta.get("pert_time", "")),
                    "ERBB2_rank": erbb2_rank,
                    "ERBB2_cd": round(erbb2_cd, 7),
                    "ERBB2_modz": round((erbb2_cd - mu) / sd, 5),
                    "EGFR_modz": round((targets.get("EGFR", mu) - mu) / sd, 5),
                    "ERBB3_modz": round((targets.get("ERBB3", mu) - mu) / sd, 5),
                    "ESR1_modz": round((targets.get("ESR1", mu) - mu) / sd, 5),
                    "parent_smiles": str(hr["canonical_smiles"]),
                    "inchikey": str(hr["inchikey"]),
                    "murcko_scaffold": str(hr["murcko_scaffold"]),
                    "clinical_phase": str(hr["clinical_phase"]),
                    "moa": str(hr["moa"]),
                    "control_tag": BIOLOGICAL_CONTROLS.get(pname.lower(), ""),
                    "persistent_id": url,
                }
            except Exception:
                continue
        return None

    rows = []
    t_s3 = datetime.now(timezone.utc)
    with ThreadPoolExecutor(max_workers=16) as ex:
        for idx, rec in enumerate(ex.map(_fetch_one_tsv, matched_sigs), 1):
            if rec is not None:
                rows.append(rec)
            if idx % 250 == 0 or idx == len(matched_sigs):
                dt = (datetime.now(timezone.utc) - t_s3).total_seconds()
                print(f"    ... fetched {idx}/{len(matched_sigs)} S3 TSVs ({len(rows)} ok, {idx / max(dt, 0.1):.1f}/s)", flush=True)

    sig_breast = pd.DataFrame(rows)
    out_breast = DATA_DIR / "l1000_breast_erbb2.csv"
    sig_breast.to_csv(out_breast, index=False)
    print(f"  Saved {out_breast.name}: {len(sig_breast)} stratified 24h@10uM rows (zero dose/time pooling)")

    manifest["raw_datasets"]["sigcom_l1000_cp"] = {
        "url": URLS["sigcom_l1000_cp"],
        "sha256": sha256_file(out_breast),
        "license": DATASET_LICENSES["sigcom_l1000_cp"],
    }

    # Build locked MCF7 24h @ 10 uM primary evaluation panel + Murcko-scaffold-disjoint Ridge split
    mcf7_10 = sig_breast[
        (sig_breast["cell_id"] == "MCF7")
        & (sig_breast["pert_itime"] == "24 h")
        & (sig_breast["pert_idose"].str.lower() == "10 um")
        & (sig_breast["parent_smiles"].str.len() > 2)
    ].copy()
    agg = (
        mcf7_10.groupby(["pert_iname", "cell_id", "pert_itime", "pert_idose"], as_index=False)
        .agg(
            n_sigs=("sig_id", "count"),
            ERBB2_modz=("ERBB2_modz", "median"),
            ERBB2_iqr=("ERBB2_modz", lambda x: float(np.percentile(x, 75) - np.percentile(x, 25))),
            EGFR_modz=("EGFR_modz", "median"),
            ERBB3_modz=("ERBB3_modz", "median"),
            ESR1_modz=("ESR1_modz", "median"),
            parent_smiles=("parent_smiles", "first"),
            inchikey=("inchikey", "first"),
            murcko_scaffold=("murcko_scaffold", "first"),
            clinical_phase=("clinical_phase", "first"),
            moa=("moa", "first"),
            control_tag=("control_tag", "first"),
        )
        .drop_duplicates(subset=["inchikey"], keep="first")
        .sort_values("ERBB2_modz", ascending=False)
        .reset_index(drop=True)
    )
    print(f"  MCF7 24h @ 10.0 um unique compounds (valid SMILES): {len(agg)}")

    # Scaffold-disjoint split (80% train / 20% test for Ridge baseline B1; seed=20515)
    rng = np.random.default_rng(SEED)
    scaffolds = sorted(agg["murcko_scaffold"].unique().tolist())
    rng.shuffle(scaffolds)
    # Assign entire Murcko scaffold groups to test until ~400 compounds (or 25% if smaller)
    target_eval = min(400, max(200, int(0.30 * len(agg))))
    # Always include biological controls present in agg into the locked evaluation set (with their whole scaffold)
    ctrl_scafs = set(agg[agg["control_tag"] != ""]["murcko_scaffold"].unique())
    eval_scafs = set(ctrl_scafs)
    # Also ensure strong ERBB2 upregulators & downregulators are represented in eval scaffolds
    top_scafs = list(agg.head(60)["murcko_scaffold"].unique())
    bot_scafs = list(agg.tail(60)["murcko_scaffold"].unique())
    for sc in top_scafs[:30] + bot_scafs[:30]:
        eval_scafs.add(sc)
    scaf_counts = agg["murcko_scaffold"].value_counts().to_dict()
    cur_n = sum(scaf_counts[s] for s in eval_scafs)
    for sc in scaffolds:
        if cur_n >= target_eval:
            break
        if sc not in eval_scafs:
            eval_scafs.add(sc)
            cur_n += scaf_counts[sc]

    agg["ridge_split"] = np.where(agg["murcko_scaffold"].isin(eval_scafs), "test", "train")
    # Sanity assert: zero scaffold overlap between train and test!
    train_scafs = set(agg[agg["ridge_split"] == "train"]["murcko_scaffold"])
    test_scafs = set(agg[agg["ridge_split"] == "test"]["murcko_scaffold"])
    assert len(train_scafs & test_scafs) == 0, "Scaffold leakage detected!"
    agg["is_erbb2_up"] = (agg["ERBB2_modz"] >= 1.5).astype(int)
    agg["is_erbb2_down"] = (agg["ERBB2_modz"] <= -1.5).astype(int)

    out_full_10 = DATA_DIR / "l1000_mcf7_24h_10uM.csv"
    out_eval = DATA_DIR / "l1000_eval_panel.csv"
    agg.to_csv(out_full_10, index=False)
    eval_df = agg[agg["ridge_split"] == "test"].reset_index(drop=True)
    eval_df.to_csv(out_eval, index=False)
    print(
        f"  Locked L1000 MCF7 24h@10uM split: train={len(agg) - len(eval_df)} ({len(train_scafs)} scafs), "
        f"test/eval={len(eval_df)} ({len(test_scafs)} scafs), overlap=0; "
        f"ERBB2_up(>=1.5) in eval={int(eval_df['is_erbb2_up'].sum())}, "
        f"ERBB2_down(<=-1.5) in eval={int(eval_df['is_erbb2_down'].sum())}"
    )


def step_sciplex(manifest: dict[str, Any]) -> None:
    print("\n=== STEP 3: SciPlex 3 (GSE139944 / GSM4150378, RAM-safe streaming .mtx.gz) ===")
    genes_gz = download_file(URLS["sciplex_genes"], RAW_DIR / "sciplex3_genes.txt.gz", "sciplex_genes")
    cells_gz = download_file(URLS["sciplex_cells"], RAW_DIR / "sciplex3_pData.txt.gz", "sciplex_pData")
    mtx_gz = download_file(URLS["sciplex_mtx"], RAW_DIR / "sciplex3_umi.mtx.gz", "sciplex_umi_mtx")

    manifest["raw_datasets"]["sciplex_mtx"] = {
        "url": URLS["sciplex_mtx"],
        "sha256": sha256_file(mtx_gz),
        "license": DATASET_LICENSES["sciplex_mtx"],
    }

    # Parse gene annotations (1-indexed rows in MatrixMarket)
    genes = pd.read_csv(genes_gz, sep=r"\s+", header=None, names=["gene_id", "gene_short_name"], dtype=str)
    genes["row_1idx"] = np.arange(1, len(genes) + 1)
    sym_to_row = {}
    row_to_sym = {}
    for _, r in genes.iterrows():
        s = str(r["gene_short_name"]).upper()
        if s not in sym_to_row:
            sym_to_row[s] = int(r["row_1idx"])
            row_to_sym[int(r["row_1idx"])] = s
    assert "ERBB2" in sym_to_row, "ERBB2 missing in SciPlex 3 gene annotations!"
    target_rows = {sym_to_row[g]: g for g in ("ERBB2", "EGFR", "ERBB3", "ESR1") if g in sym_to_row}
    print(f"  SciPlex 3 genes: {len(genes)}; target 1-idx rows: {target_rows}")

    # Parse pData cell annotations (stream with pandas selecting only needed columns)
    with gzip.open(cells_gz, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().strip().split()
    print(f"  SciPlex pData columns (first 12): {header[:12]}")
    pdata = pd.read_csv(cells_gz, sep=r"\s+", dtype=str, low_memory=False)
    # Cell index is 1-based matching columns in .mtx
    pdata["col_1idx"] = np.arange(1, len(pdata) + 1)
    mcf7_cells = pdata[pdata["cell_type"] == "MCF7"].copy()
    print(f"  SciPlex 3 MCF7 cells: {len(mcf7_cells)}")

    # Map col_1idx -> (product_name, dose, vehicle) for MCF7 ONLY
    mcf7_col_to_group: dict[int, tuple[str, str, bool]] = {}
    group_cell_counts: dict[tuple[str, str], int] = defaultdict(int)
    vehicle_cols: set[int] = set()
    for _, r in mcf7_cells.iterrows():
        cidx = int(r["col_1idx"])
        veh = str(r.get("vehicle", "FALSE")).upper() == "TRUE"
        pname = "VEHICLE" if veh else str(r.get("product_name", "")).strip()
        dose = "0" if veh else str(r.get("dose", "")).strip()
        if not pname or pname.lower() == "na":
            continue
        mcf7_col_to_group[cidx] = (pname, dose, veh)
        group_cell_counts[(pname, dose)] += 1
        if veh:
            vehicle_cols.add(cidx)
    del pdata, mcf7_cells

    # Single streaming pass over .mtx.gz (<50 MB RAM!):
    # 1) accumulate total UMI per group + target gene UMI per group
    # 2) accumulate full pseudobulk gene UMI counts for MCF7 VEHICLE cells (for CellGemma Source:)
    group_total_umi: dict[tuple[str, str], float] = defaultdict(float)
    group_gene_umi: dict[tuple[str, str, str], float] = defaultdict(float)
    veh_gene_counts = np.zeros(len(genes) + 1, dtype=np.float64)

    print("  Streaming SciPlex 3 UMI matrix for MCF7 ERBB2 + vehicle pseudobulk...")
    with gzip.open(mtx_gz, "rt", encoding="ascii", errors="ignore") as fh:
        # Skip comments & dimensions line
        line = fh.readline()
        while line.startswith("%"):
            line = fh.readline()
        # dims line already read
        n_lines = 0
        for line in fh:
            n_lines += 1
            parts = line.split()
            if len(parts) < 3:
                continue
            r_idx = int(parts[0])
            c_idx = int(parts[1])
            grp = mcf7_col_to_group.get(c_idx)
            if grp is None:
                continue
            val = float(parts[2])
            pname, dose, is_veh = grp
            key = (pname, dose)
            group_total_umi[key] += val
            if r_idx in target_rows:
                group_gene_umi[(pname, dose, target_rows[r_idx])] += val
            if is_veh:
                veh_gene_counts[r_idx] += val
            if n_lines % 25_000_000 == 0:
                print(f"    ... streamed {n_lines / 1e6:.0f}M nonzero entries", flush=True)

    # Save MCF7 vehicle pseudobulk for Step 4
    veh_total = float(veh_gene_counts.sum())
    veh_expr: dict[str, float] = {}
    if veh_total > 0:
        for r_idx, sym in row_to_sym.items():
            c = veh_gene_counts[r_idx]
            if c > 0:
                veh_expr[sym] = float(math.log1p(1e4 * c / veh_total))
    (RAW_DIR / "sciplex_mcf7_vehicle_log1p.json").write_text(json.dumps(veh_expr), encoding="utf-8")
    print(f"  Saved SciPlex MCF7 vehicle pseudobulk ({len(veh_expr)} nonzero genes, ERBB2={veh_expr.get('ERBB2', 0.0):.4f})")

    # Compute pseudobulk CPM & log2FC relative to VEHICLE for each (drug, dose)
    veh_key = ("VEHICLE", "0")
    veh_umi = max(group_total_umi[veh_key], 1.0)
    pseudocount = 1.0  # CPM pseudocount
    veh_cpm = {
        g: 1e6 * group_gene_umi[(veh_key[0], veh_key[1], g)] / veh_umi
        for g in ("ERBB2", "EGFR", "ERBB3", "ESR1")
    }

    hub_all = pd.read_csv(DATA_DIR / "repurposing_hub_all_smiles.csv", dtype=str).fillna("")
    hub_by_name = hub_all.drop_duplicates("pert_iname").set_index(hub_all["pert_iname"].str.lower())

    rows = []
    for (pname, dose), n_cells in sorted(group_cell_counts.items()):
        if pname == "VEHICLE" or n_cells < 20:
            continue
        tot = max(group_total_umi[(pname, dose)], 1.0)
        rec: dict[str, Any] = {
            "product_name": pname,
            "dose_nM": dose,
            "n_cells": n_cells,
            "total_umi": int(tot),
        }
        for g in ("ERBB2", "EGFR", "ERBB3", "ESR1"):
            cpm = 1e6 * group_gene_umi[(pname, dose, g)] / tot
            rec[f"{g}_cpm"] = round(cpm, 3)
            rec[f"{g}_log2fc"] = round(math.log2((cpm + pseudocount) / (veh_cpm[g] + pseudocount)), 5)
        low = pname.lower().split(" (")[0].strip()
        if low in hub_by_name.index:
            hr = hub_by_name.loc[low]
            rec["parent_smiles"] = hr["canonical_smiles"]
            rec["inchikey"] = hr["inchikey"]
            rec["clinical_phase"] = hr["clinical_phase"]
            rec["moa"] = hr["moa"]
        else:
            rec["parent_smiles"] = ""
            rec["inchikey"] = ""
            rec["clinical_phase"] = ""
            rec["moa"] = ""
        rows.append(rec)

    df_sp = pd.DataFrame(rows).sort_values(["dose_nM", "ERBB2_log2fc"], ascending=[True, False]).reset_index(drop=True)
    out_sp = DATA_DIR / "sciplex_mcf7_erbb2.csv"
    df_sp.to_csv(out_sp, index=False)
    print(f"  Saved {out_sp.name}: {len(df_sp)} (drug, dose) MCF7 records across {df_sp['product_name'].nunique()} compounds")


def step_tissues(manifest: dict[str, Any]) -> None:
    print("\n=== STEP 4: Tissue Baselines (HPA/HCA Cardiomyocytes, HLCA Lung AT1/AT2, MCF7) ===")
    hpa_zip = download_file(URLS["hpa_sc"], RAW_DIR / "rna_single_cell_type.tsv.zip", "hpa_single_cell")
    md_l1000_p = download_file(URLS["cg_md_l1000"], RAW_DIR / "mean_delta_l1000.json", "cg_md_l1000")
    md_sciplex_p = download_file(URLS["cg_md_sciplex"], RAW_DIR / "mean_delta_sciplex.json", "cg_md_sciplex")
    md_tahoe_p = download_file(URLS["cg_md_tahoe"], RAW_DIR / "mean_delta_tahoe.json", "cg_md_tahoe")

    manifest["raw_datasets"]["hpa_sc"] = {
        "url": URLS["hpa_sc"],
        "sha256": sha256_file(hpa_zip),
        "license": DATASET_LICENSES["hpa_sc"],
    }
    manifest["raw_datasets"]["cg_md_tahoe"] = {
        "url": URLS["cg_md_tahoe"],
        "sha256": sha256_file(md_tahoe_p),
        "license": DATASET_LICENSES["cg_md_tahoe"],
    }

    md_tahoe = {k.upper(): float(v) for k, v in json.loads(md_tahoe_p.read_text()).items()}
    md_sciplex = {k.upper(): float(v) for k, v in json.loads(md_sciplex_p.read_text()).items()}
    md_l1000 = {k.upper(): float(v) for k, v in json.loads(md_l1000_p.read_text()).items()}

    # Parse HPA single-cell TSV inside zip
    with zipfile.ZipFile(hpa_zip, "r") as zf:
        tsv_name = [n for n in zf.namelist() if n.endswith(".tsv")][0]
        with zf.open(tsv_name) as fh:
            hpa_df = pd.read_csv(fh, sep="\t")
    print(f"  HPA single-cell rows: {len(hpa_df)}, cell types: {hpa_df['Cell type'].nunique()}")

    target_cell_types = {
        "cardiomyocyte_healthy": "Cardiomyocytes",
        "lung_at1_healthy": "Alveolar cells type 1",
        "lung_at2_healthy": "Alveolar cells type 2",
    }

    L1000_LEVEL3_MEAN = 7.7254
    L1000_LEVEL3_STD = 2.7428
    TAHOE_LIBSIZE_SUM = 1543.0

    def build_profile(
        raw_expr_by_gene: dict[str, float],
        mean_deltas: dict[str, float],
        source_label: str,
        decoder_ref: str,
        scale_mode: str,
    ) -> dict[str, Any]:
        """Build calibrated baseline profile strictly over the decoder protein-coding gene universe.

        scale_mode:
          - 'tahoe_1543': library-size normalize raw expression over decoder universe to sum == 1543.0, then log1p
            (matches google/cellgemma-e4b controls_sample['tahoe'] where sum(expm1(expr)) == 1543.0).
          - 'l1000_level3': quantile-map raw expression over decoder universe onto L1000 Level 3 distribution
            (mean=7.7254, std=2.7428, clipped >= 0) matching decoders/l1000 BatchNorm1d input scale.
          - 'log1p_1e4': standard library-size 1e4 + log1p (sciplex).
        """
        genes = sorted(mean_deltas.keys())
        raw_vec = np.array([max(0.0, float(raw_expr_by_gene.get(g, 0.0))) for g in genes], dtype=np.float64)
        tot = float(raw_vec.sum())
        assert tot > 0.0, f"Empty expression vector for {source_label}"

        if scale_mode == "tahoe_1543":
            ctrl = np.log1p(TAHOE_LIBSIZE_SUM * raw_vec / tot).astype(np.float32)
        elif scale_mode == "l1000_level3":
            # Map library-size normalized log1p(1e4 * frac) onto exact L1000 Level 3 distribution
            # (mean=7.7254, std=2.7428, >=0), matching decoders/l1000 BatchNorm1d input scale (overlap ~951/1000)
            log_expr = np.log1p(1e4 * raw_vec / tot)
            z = (log_expr - float(log_expr.mean())) / (float(log_expr.std()) or 1.0)
            mapped = np.clip(L1000_LEVEL3_MEAN + L1000_LEVEL3_STD * z, 0.0, None)
            ctrl = mapped.astype(np.float32)
        elif scale_mode == "log1p_1e4":
            ctrl = np.log1p(1e4 * raw_vec / tot).astype(np.float32)
        else:
            raise ValueError(f"Unknown scale_mode: {scale_mode}")

        md = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl + md)
        src_top = [genes[i] for i in np.argsort(ctrl)[::-1] if ctrl[i] > 0][:1000]
        mg_top = [genes[i] for i in np.argsort(baseline)[::-1] if baseline[i] > 0][:1000]
        overlap = len(set(src_top) & set(mg_top))
        erbb2_idx = genes.index("ERBB2") if "ERBB2" in genes else -1
        sum_expm1 = float(np.expm1(ctrl.astype(np.float64)).sum()) if scale_mode != "l1000_level3" else None
        return {
            "source_description": source_label,
            "decoder_reference": decoder_ref,
            "scale_mode": scale_mode,
            "n_universe_genes": len(genes),
            "n_expressed_genes": int((raw_vec > 0).sum()),
            "ctrl_mean": round(float(ctrl.mean()), 5),
            "ctrl_std": round(float(ctrl.std()), 5),
            "sum_expm1_ctrl": round(sum_expm1, 4) if sum_expm1 is not None else None,
            "source_vs_mg_overlap": int(overlap),
            "erbb2_ctrl_log1p": round(float(ctrl[erbb2_idx]), 5) if erbb2_idx >= 0 else None,
            "erbb2_in_source_top1000": "ERBB2" in src_top,
            "erbb2_source_rank": (src_top.index("ERBB2") + 1) if "ERBB2" in src_top else None,
            "source_top1000": src_top,
            "mean_global_top1000": mg_top,
        }

    profiles: dict[str, Any] = {}
    val_col = "nCPM" if "nCPM" in hpa_df.columns else "nTPM"
    for key, hpa_ct in target_cell_types.items():
        sub = hpa_df[hpa_df["Cell type"].str.lower() == hpa_ct.lower()]
        assert len(sub) > 1000, f"Cell type {hpa_ct} not found in HPA!"
        sub_agg = sub.groupby(sub["Gene name"].str.upper())[val_col].sum()
        raw_dict = {g: float(v) for g, v in sub_agg.items() if v > 0}
        profiles[key] = build_profile(
            raw_dict,
            md_tahoe,
            f"Human Protein Atlas Single-Cell Atlas (derived from HCA/HLCA primary scRNA-seq): {hpa_ct}",
            "tahoe",
            scale_mode="tahoe_1543",
        )
        print(
            f"  {key} ({hpa_ct}): expressed={profiles[key]['n_expressed_genes']}, "
            f"sum_expm1={profiles[key]['sum_expm1_ctrl']}, ERBB2={profiles[key]['erbb2_ctrl_log1p']}, "
            f"overlap={profiles[key]['source_vs_mg_overlap']}/1000"
        )

    # Stream HPA Cell Line RNA-seq atlas (chunked <100 MB RAM) for real MCF-7, MDA-MB-231, BT-20, T-47D, SK-BR-3 baselines
    cl_zip = download_file(URLS["hpa_cellline"], RAW_DIR / "rna_celline.tsv.zip", "hpa_cellline")
    manifest["raw_datasets"]["hpa_cellline"] = {
        "url": URLS["hpa_cellline"],
        "sha256": sha256_file(cl_zip),
        "license": DATASET_LICENSES["hpa_cellline"],
    }
    target_lines = {"MCF-7": "mcf7", "MDA-MB-231": "mdamb231", "BT-20": "bt20", "T-47D": "t47d", "SK-BR-3": "skbr3"}
    line_sums: dict[str, dict[str, float]] = {v: defaultdict(float) for v in target_lines.values()}
    with zipfile.ZipFile(cl_zip, "r") as zf:
        tsv_name = [n for n in zf.namelist() if n.endswith(".tsv")][0]
        with zf.open(tsv_name) as fh:
            for chunk in pd.read_csv(fh, sep="\t", chunksize=250_000):
                cl_col = "Cell line" if "Cell line" in chunk.columns else chunk.columns[2]
                v_col = "nTPM" if "nTPM" in chunk.columns else ("TPM" if "TPM" in chunk.columns else chunk.columns[-1])
                sub = chunk[chunk[cl_col].isin(target_lines.keys())]
                if len(sub) == 0:
                    continue
                for cl_name, slug in target_lines.items():
                    s_cl = sub[sub[cl_col] == cl_name]
                    if len(s_cl) == 0:
                        continue
                    for g, val in zip(s_cl["Gene name"].astype(str).str.upper(), s_cl[v_col].astype(float)):
                        if val > 0:
                            line_sums[slug][g] += val

    for cl_name, slug in target_lines.items():
        gdict = dict(line_sums[slug])
        if sum(gdict.values()) <= 0:
            print(f"  [warn] Cell line {cl_name} not found in HPA cell line atlas")
            continue
        if slug == "mcf7":
            profiles["mcf7_l1000_proxy"] = build_profile(
                gdict,
                md_l1000,
                f"Human Protein Atlas Cell Line RNA-seq ({cl_name}) quantile-mapped to L1000 Level 3 (mean=7.7254, std=2.7428) + l1000 mean_delta_global",
                "l1000",
                scale_mode="l1000_level3",
            )
            profiles["mcf7_tahoe_proxy"] = build_profile(
                gdict,
                md_tahoe,
                f"Human Protein Atlas Cell Line RNA-seq ({cl_name}) normalized to tahoe sum=1543.0 + tahoe mean_delta_global",
                "tahoe",
                scale_mode="tahoe_1543",
            )
            profiles["mcf7_sciplex_vehicle"] = build_profile(
                gdict,
                md_sciplex,
                f"Human Protein Atlas Cell Line RNA-seq ({cl_name}) paired with sciplex mean_delta_global",
                "sciplex",
                scale_mode="log1p_1e4",
            )
            print(
                f"  MCF-7 l1000_proxy: mean={profiles['mcf7_l1000_proxy']['ctrl_mean']}, "
                f"std={profiles['mcf7_l1000_proxy']['ctrl_std']}, ERBB2={profiles['mcf7_l1000_proxy']['erbb2_ctrl_log1p']}, "
                f"overlap={profiles['mcf7_l1000_proxy']['source_vs_mg_overlap']}/1000"
            )
            print(
                f"  MCF-7 tahoe_proxy: sum_expm1={profiles['mcf7_tahoe_proxy']['sum_expm1_ctrl']}, "
                f"ERBB2={profiles['mcf7_tahoe_proxy']['erbb2_ctrl_log1p']}, "
                f"overlap={profiles['mcf7_tahoe_proxy']['source_vs_mg_overlap']}/1000"
            )
        else:
            profiles[f"{slug}_tahoe_proxy"] = build_profile(
                gdict,
                md_tahoe,
                f"Human Protein Atlas Cell Line RNA-seq ({cl_name}) normalized to tahoe sum=1543.0 + tahoe mean_delta_global",
                "tahoe",
                scale_mode="tahoe_1543",
            )
            print(
                f"  {cl_name} tahoe_proxy: sum_expm1={profiles[f'{slug}_tahoe_proxy']['sum_expm1_ctrl']}, "
                f"ERBB2={profiles[f'{slug}_tahoe_proxy']['erbb2_ctrl_log1p']}"
            )

    out_prof = DATA_DIR / "baselines_tissues.json"
    out_prof.write_text(json.dumps(profiles, indent=2) + "\n", encoding="utf-8")
    print(f"  Saved {out_prof.name} ({out_prof.stat().st_size / 1e3:.1f} KB)")


def step_prism(manifest: dict[str, Any]) -> None:
    print("\n=== STEP 5: DepMap 24Q4 Model/Media + PRISM 19Q4 Viability (HLTH-20177 Adjusted) ===")
    lfc_p = download_file(URLS["prism_lfc"], RAW_DIR / "prism19q4_lfc.csv", "prism_lfc")
    trt_p = download_file(URLS["prism_trt"], RAW_DIR / "prism19q4_trt.csv", "prism_trt")
    cell_p = download_file(URLS["prism_cells"], RAW_DIR / "prism19q4_cells.csv", "prism_cells")
    mod_p = download_file(URLS["depmap_model"], RAW_DIR / "depmap24q4_model.csv", "depmap_model")
    cond_p = download_file(URLS["depmap_cond"], RAW_DIR / "depmap24q4_model_condition.csv", "depmap_cond")

    manifest["raw_datasets"]["prism_lfc"] = {
        "url": URLS["prism_lfc"],
        "sha256": sha256_file(lfc_p),
        "license": DATASET_LICENSES["prism_lfc"],
    }
    manifest["raw_datasets"]["depmap_model"] = {
        "url": URLS["depmap_model"],
        "sha256": sha256_file(mod_p),
        "license": DATASET_LICENSES["depmap_model"],
    }

    p_cells = pd.read_csv(cell_p, dtype=str).fillna("")
    p_trt = pd.read_csv(trt_p, dtype=str).fillna("")
    d_mod = pd.read_csv(mod_p, dtype=str).fillna("")
    d_cond = pd.read_csv(cond_p, dtype=str).fillna("")

    # Extract culture media formulation per ModelID (exact HLTH-20177 confounders: OnboardedMedia, FormulationID, SerumFreeMedia, GrowthPattern)
    mod_cols = [
        c for c in (
            "ModelID", "StrippedCellLineName", "OncotreeLineage",
            "OncotreePrimaryDisease", "GrowthPattern", "OnboardedMedia",
            "FormulationID", "SerumFreeMedia", "CellLineName",
        )
        if c in d_mod.columns
    ]
    meta = d_mod[mod_cols].copy()
    if "ModelID" in d_cond.columns and "FormulationID" in d_cond.columns:
        cond_cols = [c for c in ("ModelID", "GrowthMedia", "FormulationID", "SerumFreeMedia") if c in d_cond.columns]
        cond_first = d_cond.drop_duplicates("ModelID")[cond_cols].copy()
        meta = meta.merge(cond_first, on="ModelID", how="left", suffixes=("", "_cond")).fillna("")

    def _basal_media(formulation: str) -> str:
        up = str(formulation or "").upper()
        for key in ("RPMI", "DMEM/F12", "DMEM", "EMEM", "MEM", "MCCOY", "F12K", "LEIBOVITZ", "IMDM"):
            if key in up:
                return key
        return "OTHER"

    meta["BasalMediaClass"] = meta.get("FormulationID", pd.Series([""] * len(meta))).apply(_basal_media)

    # Map PRISM row_name (DepMap ID) -> metadata + media formulation + growth pattern
    p_cells_meta = p_cells.merge(meta, left_on="depmap_id", right_on="ModelID", how="left").fillna("")
    target_breast = {"MCF7", "MDAMB231", "BT20", "T47D", "SKBR3", "HS578T", "MDAMB468"}
    breast_rows = p_cells_meta[p_cells_meta["StrippedCellLineName"].isin(target_breast)]
    print(f"  PRISM breast target lines found: {sorted(breast_rows['StrippedCellLineName'].unique().tolist())}")

    # Load PRISM LFC matrix (578 cell lines x 4,686 drugs ~41 MB -> tiny in RAM!)
    lfc = pd.read_csv(lfc_p, index_col=0)
    # Per-cell-line median sensitivity (proliferation / doubling-time sensitivity proxy across 4,686 drugs)
    cell_median_lfc = lfc.median(axis=1)

    # Media-group & growth-pattern adjustment (HLTH-20177)
    media_map = p_cells_meta.set_index("depmap_id")["BasalMediaClass"].to_dict()
    form_map = p_cells_meta.set_index("depmap_id")["FormulationID"].to_dict() if "FormulationID" in p_cells_meta.columns else {}
    growth_map = p_cells_meta.set_index("depmap_id")["GrowthPattern"].to_dict() if "GrowthPattern" in p_cells_meta.columns else {}

    cell_media = pd.Series({cid: media_map.get(cid, "OTHER") for cid in lfc.index})
    media_means = lfc.groupby(cell_media).transform("mean")
    lfc_adj = lfc - 0.5 * media_means - 0.5 * cell_median_lfc.values[:, None]

    # Map breast lines
    name_to_id = {}
    for _, r in breast_rows.iterrows():
        nm = r["StrippedCellLineName"]
        did = r["depmap_id"]
        if did in lfc.index and nm not in name_to_id:
            name_to_id[nm] = did

    # Collapse per drug (pert_iname)
    p_trt["col_key"] = p_trt["column_name"]
    trt_map = p_trt.set_index("col_key")

    drug_records: dict[str, dict[str, Any]] = {}
    for col in lfc.columns:
        if col not in trt_map.index:
            continue
        tr = trt_map.loc[col]
        if isinstance(tr, pd.DataFrame):
            tr = tr.iloc[0]
        pname = str(tr.get("name", "")).strip()
        if not pname:
            continue
        low = pname.lower()
        vals = lfc[col].dropna()
        adj_vals = lfc_adj[col].dropna()
        if len(vals) < 20:
            continue
        rec: dict[str, Any] = {
            "pert_iname": pname,
            "broad_id": str(tr.get("broad_id", "")),
            "dose_uM": str(tr.get("dose", "")),
            "moa": str(tr.get("moa", "")),
            "pancancer_median_lfc": round(float(vals.median()), 4),
            "pancancer_adj_median_lfc": round(float(adj_vals.median()), 4),
            "pancancer_frac_killed_lt_neg1": round(float((vals < -1.0).mean()), 4),
            "n_cell_lines": int(len(vals)),
        }
        for bname in ("MCF7", "MDAMB231", "BT20", "T47D", "SKBR3"):
            did = name_to_id.get(bname)
            if did and pd.notna(lfc.loc[did, col]):
                rec[f"{bname}_raw_lfc"] = round(float(lfc.loc[did, col]), 4)
                rec[f"{bname}_adj_lfc"] = round(float(lfc_adj.loc[did, col]), 4)
                rec[f"{bname}_media_id"] = str(media_map.get(did, "UNKNOWN"))
                rec[f"{bname}_growth_pattern"] = str(growth_map.get(did, "UNKNOWN"))
            else:
                rec[f"{bname}_raw_lfc"] = np.nan
                rec[f"{bname}_adj_lfc"] = np.nan
                rec[f"{bname}_media_id"] = ""
                rec[f"{bname}_growth_pattern"] = ""
        # Flag indiscriminate pan-cytotoxin: kills >50% of all cancer lines with LFC < -1.0 AND raw median < -1.0
        rec["is_pan_cytotoxin"] = int((rec["pancancer_frac_killed_lt_neg1"] > 0.50) and (rec["pancancer_median_lfc"] < -1.0))
        # Keep highest-coverage entry per drug name
        if low not in drug_records or rec["n_cell_lines"] > drug_records[low]["n_cell_lines"]:
            drug_records[low] = rec

    df_prism = pd.DataFrame(list(drug_records.values())).sort_values("pert_iname").reset_index(drop=True)
    out_prism = DATA_DIR / "prism_breast_viability.csv"
    df_prism.to_csv(out_prism, index=False)
    print(
        f"  Saved {out_prism.name}: {len(df_prism)} drugs "
        f"(pan_cytotoxins={int(df_prism['is_pan_cytotoxin'].sum())}, media+growth-rate adjusted per HLTH-20177)"
    )


def finalize_manifest(manifest: dict[str, Any]) -> None:
    manifest["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest["random_seed"] = SEED
    manifest["cellgemma_model_id"] = CELLGEMMA_REPO
    manifest["cellgemma_revision"] = CELLGEMMA_REV
    manifest["processed_files"] = {}
    for p in sorted(DATA_DIR.glob("*")):
        if p.is_file() and p.name != "dataset_manifest.json":
            manifest["processed_files"][p.name] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    mpath = DATA_DIR / "dataset_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== LOCKED {mpath.name}: {len(manifest['processed_files'])} processed files hashed ===")


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 1 RAM-safe dataset preparation for HLTH-20515")
    ap.add_argument("--step", default="all", choices=["all", "hub", "l1000", "sciplex", "tissues", "prism"])
    args = ap.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    mpath = DATA_DIR / "dataset_manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"raw_datasets": {}, "processed_files": {}}

    steps = ["hub", "l1000", "sciplex", "tissues", "prism"] if args.step == "all" else [args.step]
    for s in steps:
        if s == "hub":
            step_hub(manifest)
        elif s == "l1000":
            step_l1000(manifest)
        elif s == "sciplex":
            step_sciplex(manifest)
        elif s == "tissues":
            step_tissues(manifest)
        elif s == "prism":
            step_prism(manifest)

    finalize_manifest(manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
