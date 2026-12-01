# HLTH-20515: CellGemma × HER2-Low Breast Cancer (`ERBB2` Repurposing & Cardiomyocyte/Lung Safety Screen)

Computational benchmark and safety-filtered small-molecule repurposing pipeline for [`unsolvedscience.org` `HLTH-20515`](https://doi.org/10.1016/j.esmoop.2024.102989) (*Curigliano et al., ESMO Open 2024*), powered by Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (Apache 2.0, pinned commit `6212145e0131d3744171739ea5232afc6aaa7c76`).

> **Honesty Label:** Computational prediction, not a lab result, and not for clinical use.

## Scientific Scope
1. **Quantitative Retrospective Benchmark (`LINCS L1000` + `SciPlex 3`):** Evaluates `CellGemma` on directly measured L1000 landmark `ERBB2` (`pr_is_lm = 1`, Entrez `2064`) perturbations in `MCF7` (strictly stratified `24 h @ 10 uM`, zero timepoint/dose pooling per `HLTH-20586`) and cross-assay `SciPlex 3` scRNA-seq (`10 uM`), compared against three Murcko-scaffold-disjoint baselines (`B0` mean-shift, `B1` ECFP4 Morgan RidgeCV, `B2` MOA-mean) with 1,000× bootstrap 95% CIs.
2. **FDA-Approved / Phase 3 Repurposing Screen:** Screens `sci_check.py`-clean `Launched` and `Phase 3` small molecules from the Broad Drug Repurposing Hub for `ERBB2` upregulation in HER2-low breast cancer (`MCF7`).
3. **Dual Off-Tumor Safety Screen (Heart LVD + Lung ILD):** Evaluates top hits across 3 Monte Carlo seeds using assay-portable Stage 1 signed reciprocal ranks (`+GENE` / `-GENE`) on healthy human adult ventricular cardiomyocytes (penalizing both `ERBB2` spike and suppression plus 7 cardiotoxicity modules) and healthy human lung `AT1`/`AT2` epithelial cells (guarding against on-target ILD/pneumonitis).
4. **Pharmacology & Viability Audits:** Applies culture-media and proliferation-rate adjusted DepMap 24Q4 / PRISM 19Q4 viability filtering (`HLTH-20177`), flags HDAC6/HSP90 protein-degradation traps, and exports RDKit-verified `.smi` and `repro.json` artifacts.

## Repository Layout
- `deep-research-result.md` — Primary-source literature, model card, and dataset audit
- `plan.md` — Locked 5-track execution plan
- `updates.md` — Verified branch & milestone log
- `src/prep_datasets.py` — RAM-safe Track 1 data preparation & SHA-256 locking
- `src/cellgemma_runner.py` — Self-contained Qualia Pro GPU runner (`--stage smoke|benchmark|screen|safety`)
- `src/evaluate_benchmark.py` — Baseline & CellGemma evaluation with bootstrap 95% CIs
- `src/safety_and_rank.py` — Tumor-Selectivity Index, cardiotoxicity panel, PRISM/MOA filters, `.smi` export
- `src/build_repro_manifest.py` — Generates `repro.json` matching `unsolved-science` CI
- `notebooks/qualia_cellgemma_screen.ipynb` — Interactive Qualia Pro GPU notebook
- `tests/test_verifiers.py` — Independent verification suite (`make test`)

## Quick Start
```bash
# Local CPU setup & verification
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make test

# Qualia Pro GPU execution (checkpointed every 25 drugs)
pip install -r requirements-gpu.txt
python src/cellgemma_runner.py --stage smoke
python src/cellgemma_runner.py --stage benchmark
python src/cellgemma_runner.py --stage screen
python src/cellgemma_runner.py --stage safety
python src/evaluate_benchmark.py && python src/safety_and_rank.py && python src/build_repro_manifest.py
```
