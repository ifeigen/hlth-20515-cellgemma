#!/usr/bin/env python3
"""Track 2/3: Quantitative benchmark evaluation with 3 baselines and 1,000x bootstrap 95% CIs.

Baselines (strictly trained on Murcko-scaffold-disjoint `ridge_split == 'train'`):
  - B0 (mean_shift): Dataset mean-shift constant baseline
  - B1 (morgan_ridge): 2048-bit ECFP4 Morgan fingerprint RidgeCV
  - B2 (moa_mean): MOA-class mean ERBB2_modz predictor

Evaluates CellGemma Stage 1 (erbb2_srr) and Stage 2 (erbb2_stage2_lfc) on:
  - Locked LINCS L1000 MCF7 24h @ 10 uM evaluation panel (data/l1000_eval_panel.csv)
  - SciPlex 3 MCF7 10 uM cross-assay panel (data/sciplex_mcf7_erbb2.csv)
Can run with --baselines-only on CPU prior to Qualia GPU execution.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score

RDLogger.DisableLog("rdApp.*")

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SEED = 20515


def smiles_to_ecfp4(smiles_list: list[str], n_bits: int = 2048) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    mat = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            fp = gen.GetFingerprint(mol)
            arr = np.zeros((n_bits,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            mat[i] = arr
    return mat


def top_k_precision(y_true_bin: np.ndarray, y_score: np.ndarray, k: int) -> float:
    if len(y_true_bin) == 0:
        return float("nan")
    # Constant predictor has no ranking signal: expected top-k precision equals random base rate
    if float(np.std(y_score)) < 1e-12:
        return float(np.mean(y_true_bin))
    kk = min(k, len(y_true_bin))
    idx = np.argsort(y_score)[::-1][:kk]
    return float(np.mean(y_true_bin[idx]))


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    up_threshold: float = 1.5,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask].astype(float)
    yp = y_pred[mask].astype(float)
    ybin = (yt >= up_threshold).astype(int)
    n = len(yt)
    if n < 5:
        return {"n": n, "error": "too_few_samples"}

    is_const = float(np.std(yp)) < 1e-12
    pearson_r = 0.0 if is_const else float(stats.pearsonr(yt, yp)[0])
    spearman_rho = 0.0 if is_const else float(stats.spearmanr(yt, yp)[0])
    has_both = len(np.unique(ybin)) == 2
    auroc = (0.5 if is_const else float(roc_auc_score(ybin, yp))) if has_both else float("nan")
    auprc = float(average_precision_score(ybin, yp)) if has_both else float("nan")
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))

    rng = np.random.default_rng(seed)
    boot_sp, boot_pr, boot_auc = [], [], []
    for _ in range(n_boot):
        bidx = rng.integers(0, n, size=n)
        bt, bp, bb = yt[bidx], yp[bidx], ybin[bidx]
        if np.std(bp) > 1e-12 and np.std(bt) > 1e-12:
            boot_sp.append(float(stats.spearmanr(bt, bp)[0]))
            boot_pr.append(float(stats.pearsonr(bt, bp)[0]))
        else:
            boot_sp.append(0.0)
            boot_pr.append(0.0)
        if len(np.unique(bb)) == 2:
            boot_auc.append(0.5 if np.std(bp) < 1e-12 else float(roc_auc_score(bb, bp)))

    def ci95(arr: list[float]) -> list[float]:
        if not arr:
            return [float("nan"), float("nan")]
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    return {
        "n": int(n),
        "n_pos_up": int(ybin.sum()),
        "pearson_r": round(pearson_r, 4),
        "pearson_ci95": ci95(boot_pr),
        "spearman_rho": round(spearman_rho, 4),
        "spearman_ci95": ci95(boot_sp),
        "auroc_up": round(auroc, 4) if np.isfinite(auroc) else None,
        "auroc_ci95": ci95(boot_auc),
        "auprc_up": round(auprc, 4) if np.isfinite(auprc) else None,
        "top10_precision": round(top_k_precision(ybin, yp, 10), 4),
        "top20_precision": round(top_k_precision(ybin, yp, 20), 4),
        "top50_precision": round(top_k_precision(ybin, yp, 50), 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
    }


def fit_and_eval_baselines(full_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    train_df = full_df[full_df["ridge_split"] == "train"].reset_index(drop=True)
    test_df = full_df[full_df["ridge_split"] == "test"].reset_index(drop=True)

    # Hard assertion: zero Murcko scaffold overlap
    train_scafs = set(train_df["murcko_scaffold"].dropna())
    test_scafs = set(test_df["murcko_scaffold"].dropna())
    assert len(train_scafs & test_scafs) == 0, "Murcko scaffold leakage between train and test!"

    y_train = train_df["ERBB2_modz"].astype(float).values
    y_test = test_df["ERBB2_modz"].astype(float).values
    train_mean = float(np.mean(y_train))

    # B0: mean-shift constant baseline
    pred_b0 = np.full_like(y_test, train_mean, dtype=float)

    # B1: ECFP4 Morgan fingerprint RidgeCV
    X_train = smiles_to_ecfp4(train_df["parent_smiles"].tolist())
    X_test = smiles_to_ecfp4(test_df["parent_smiles"].tolist())
    ridge = RidgeCV(alphas=np.logspace(-1, 4, 16))
    ridge.fit(X_train, y_train)
    pred_b1 = ridge.predict(X_test)

    # B2: MOA-class mean predictor (trained strictly on train_df)
    moa_means = train_df[train_df["moa"].fillna("") != ""].groupby("moa")["ERBB2_modz"].mean().to_dict()
    pred_b2 = np.array([float(moa_means.get(m, train_mean)) for m in test_df["moa"].fillna("")], dtype=float)

    test_out = test_df.copy()
    test_out["pred_b0_mean_shift"] = np.round(pred_b0, 5)
    test_out["pred_b1_morgan_ridge"] = np.round(pred_b1, 5)
    test_out["pred_b2_moa_mean"] = np.round(pred_b2, 5)

    metrics = {
        "split_audit": {
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "n_train_scaffolds": int(len(train_scafs)),
            "n_test_scaffolds": int(len(test_scafs)),
            "scaffold_overlap": 0,
            "ridge_alpha_selected": float(ridge.alpha_),
        },
        "B0_mean_shift": compute_metrics(y_test, pred_b0),
        "B1_morgan_ridge": compute_metrics(y_test, pred_b1),
        "B2_moa_mean": compute_metrics(y_test, pred_b2),
    }
    return test_out, metrics


def load_jsonl(path: pathlib.Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate CellGemma vs 3 baselines on locked L1000 & SciPlex splits")
    ap.add_argument("--baselines-only", action="store_true", help="Compute and lock B0/B1/B2 CPU baselines only")
    ap.add_argument("--l1000-preds", default=str(RESULTS_DIR / "benchmark_l1000_mcf7.jsonl"))
    ap.add_argument("--sciplex-preds", default=str(RESULTS_DIR / "benchmark_sciplex_mcf7.jsonl"))
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    full_l1000 = pd.read_csv(DATA_DIR / "l1000_mcf7_24h_10uM.csv")
    test_with_baselines, report = fit_and_eval_baselines(full_l1000)

    if not args.baselines_only:
        l1000_p = pathlib.Path(args.l1000_preds)
        if l1000_p.exists():
            cg_df = load_jsonl(l1000_p)
            cg_agg = (
                cg_df.groupby("inchikey", as_index=False)
                .agg(
                    cg_erbb2_srr=("erbb2_srr", "mean"),
                    cg_erbb2_lfc=("erbb2_stage2_lfc", "mean"),
                )
            )
            merged = test_with_baselines.merge(cg_agg, on="inchikey", how="inner")
            yt = merged["ERBB2_modz"].astype(float).values
            report["CellGemma_Stage1_SRR_L1000"] = compute_metrics(yt, merged["cg_erbb2_srr"].astype(float).values)
            if merged["cg_erbb2_lfc"].notna().sum() >= 5:
                report["CellGemma_Stage2_LFC_L1000"] = compute_metrics(yt, merged["cg_erbb2_lfc"].astype(float).values)
            merged.to_csv(RESULTS_DIR / "benchmark_l1000_joined.csv", index=False)

        sp_p = pathlib.Path(args.sciplex_preds)
        sp_gt_p = DATA_DIR / "sciplex_mcf7_erbb2.csv"
        if sp_p.exists() and sp_gt_p.exists():
            sp_gt = pd.read_csv(sp_gt_p)
            sp_10 = sp_gt[sp_gt["dose_nM"].astype(str) == "10000"].drop_duplicates("inchikey")
            cg_sp = load_jsonl(sp_p).groupby("inchikey", as_index=False).agg(
                cg_erbb2_srr=("erbb2_srr", "mean"),
                cg_erbb2_lfc=("erbb2_stage2_lfc", "mean"),
            )
            m_sp = sp_10.merge(cg_sp, on="inchikey", how="inner")
            if len(m_sp) >= 5:
                yt_sp = m_sp["ERBB2_log2fc"].astype(float).values
                report["CellGemma_Stage1_SRR_SciPlex3"] = compute_metrics(yt_sp, m_sp["cg_erbb2_srr"].values, up_threshold=0.5)
                if m_sp["cg_erbb2_lfc"].notna().sum() >= 5:
                    report["CellGemma_Stage2_LFC_SciPlex3"] = compute_metrics(yt_sp, m_sp["cg_erbb2_lfc"].values, up_threshold=0.5)
                m_sp.to_csv(RESULTS_DIR / "benchmark_sciplex_joined.csv", index=False)

    out_json = RESULTS_DIR / "benchmark_metrics.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    test_with_baselines.to_csv(RESULTS_DIR / "l1000_eval_with_baselines.csv", index=False)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
