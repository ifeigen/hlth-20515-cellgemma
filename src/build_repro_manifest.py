#!/usr/bin/env python3
"""Track 4/5: Generate repro.json strictly matching Okidoki9903/unsolved-science/schemas/repro-manifest.schema.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import platform
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SEED = 20515


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def build_repro_manifest(
    base_dir: pathlib.Path = ROOT,
    entrypoint_script: str = "src/evaluate_benchmark.py",
    entrypoint_cmd: str = "python src/evaluate_benchmark.py && python src/safety_and_rank.py",
    requirements_file: str = "requirements.txt",
    extra_files: list[str] | None = None,
) -> dict[str, Any]:
    manifest_path = base_dir / "data" / "dataset_manifest.json"
    dman = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"raw_datasets": {}}

    datasets = []
    for name, info in sorted(dman.get("raw_datasets", {}).items()):
        datasets.append({
            "name": name,
            "url": info["url"],
            "sha256": info["sha256"],
            "license": info.get("license", "Public / Open Research"),
        })
    if not datasets:
        raise RuntimeError("No datasets recorded in data/dataset_manifest.json; run Track 1 first.")

    candidate_files = [
        entrypoint_script,
        requirements_file,
        "src/cellgemma_runner.py",
        "src/safety_and_rank.py",
        "src/prep_datasets.py",
    ]
    if extra_files:
        candidate_files.extend(extra_files)
    # Include compact result files (<= 5 MB per sci_check.py rule)
    for rel_out in (
        "results/benchmark_metrics.json",
        "results/safety_summary.json",
        "results/shortlist_final.csv",
        "results/shortlist_candidates.smi",
        "results/safety_controls_audit.csv",
        "results/run_provenance.json",
    ):
        p = base_dir / rel_out
        if p.is_file() and p.stat().st_size <= 5 * 1024 * 1024:
            candidate_files.append(rel_out)

    files_entries = []
    seen = set()
    for rel in candidate_files:
        if rel in seen:
            continue
        p = base_dir / rel
        if p.is_file() and p.stat().st_size <= 5 * 1024 * 1024:
            seen.add(rel)
            files_entries.append({"path": rel, "sha256": sha256_file(p)})

    claimed_results: list[dict[str, Any]] = []
    bm_path = base_dir / "results" / "benchmark_metrics.json"
    if bm_path.is_file():
        bm = json.loads(bm_path.read_text(encoding="utf-8"))
        for model_key in ("CellGemma_Stage2_LFC_L1000", "CellGemma_Stage1_SRR_L1000", "B1_morgan_ridge", "B2_moa_mean"):
            if model_key in bm and isinstance(bm[model_key], dict):
                rho = bm[model_key].get("spearman_rho")
                if rho is not None and isinstance(rho, (int, float)):
                    claimed_results.append({
                        "metric": f"{model_key}_spearman_rho",
                        "value": float(rho),
                        "tolerance": 0.03,
                        "output_file": "results/benchmark_metrics.json",
                    })
    if not claimed_results:
        claimed_results.append({
            "metric": "l1000_scaffold_overlap",
            "value": 0.0,
            "tolerance": 0.0,
        })

    py_ver = ".".join(platform.python_version_tuple()[:3])
    return {
        "schema_version": "1.0",
        "problem_id": "HLTH-20515",
        "title": "CellGemma ERBB2 Upregulation Benchmark & Cardiomyocyte/Lung Safety Repurposing Screen (HER2-Low Breast Cancer)",
        "entrypoint": {
            "script": entrypoint_script,
            "command": entrypoint_cmd,
            "expected_runtime_minutes": 180,
        },
        "environment": {
            "python": py_ver,
            "requirements": requirements_file,
            "hardware": "Qualia Pro NVIDIA A100-SXM4-80GB (Python 3.12.15, BF16) for GPU inference; Local WSL CPU (Python 3.13.5, >=4 GB RAM) for data prep & verification",
        },
        "random_seed": SEED,
        "deterministic_notes": (
            "Fixed seed 20515 for Murcko-scaffold split, 1000x bootstrap CIs, and Stage 1 sampling "
            "(temperature=0.7, seeds 20515-20517 for multi-seed safety stability). Pinned google/cellgemma-e4b "
            "revision 6212145e0131d3744171739ea5232afc6aaa7c76. Split-session Qualia GPU env logged in "
            "results/run_provenance.json: Exp 1-3 used Python 3.12.15 + torch==2.15.0 + transformers==5.25.0; "
            "Exp 4 used Python 3.12.15 + torch==2.11.0+cu128 + transformers==5.25.1; local CPU post-processing "
            "and verification use Python 3.13.5 with pinned requirements.txt."
        ),
        "datasets": datasets,
        "files": files_entries,
        "claimed_results": claimed_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build sci_check-compliant repro.json")
    ap.add_argument("--out", default=str(ROOT / "repro.json"))
    args = ap.parse_args()
    repro = build_repro_manifest(ROOT)
    out_p = pathlib.Path(args.out)
    out_p.write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p} ({len(repro['files'])} files, {len(repro['datasets'])} datasets, {len(repro['claimed_results'])} claimed results)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
