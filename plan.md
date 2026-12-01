# Execution Plan: HLTH-20515 (CellGemma × HER2-Low Breast Cancer)

> **Status:** Phase 3 Complete — **PAUSED AT GATE 2** awaiting user approval before spinning up Qualia Pro GPU compute.
> **Baseline:** Grounded in [`deep-research-result.md`](./deep-research-result.md) (commit `5823082`).

---

## 1. Single Clear Research Vector & Scope Lock

- **Objective:** Quantitatively validate Google DeepMind's `google/cellgemma-e4b` on real experimental `ERBB2` transcriptional shifts in HER2-low breast cancer (`LINCS L1000` `MCF7` + `BT20`/`MDAMB231` and `SciPlex 3` `MCF7`, objectively beating public baselines), then run a safety-filtered in silico drug-repurposing screen of **FDA-approved (`Launched`) and Phase 3 small molecules** to identify **5–10 tumor-selective `ERBB2`-upregulating candidate "helper drugs"** for T-DXd sensitization that remain neutral on `ERBB2` and clean on cardiotoxicity and lung-ILD gene panels in healthy adult human ventricular cardiomyocytes and lung alveolar epithelial cells.
- **Target Deliverable on `Okidoki9903/unsolved-science`:** Submit a **`wet_lab_prediction`** (with `prediction_card`, `repro.json`, `paper`, `orcid: 0009-0007-9210-6599`, and Zenodo `doi`) explicitly acknowledging already-merged PR #818 (`jakeybakeypants-spec-audit-her2-low-breast-cancer-benchmark`). Do **not** file a duplicate `spec_audit`.
- **Hard Scientific Guardrails (Enforced Across All Tracks):**
  1. **Leakage Honesty:** Disclose transparently that `google/cellgemma-e4b` was fine-tuned on L1000/SciPlex/Tahoe without a published held-out manifest in the HF repo; frame L1000/SciPlex benchmarking as *retrospective concordance & calibration* while adding a strict scaffold-disjoint Ridge comparator and cross-assay (bulk L1000 vs. scRNA-seq SciPlex) consistency check.
  2. **Assay-Matched Decoding:** Use `decoders/l1000` for L1000 and `decoders/sciplex` for SciPlex. For healthy human cardiomyocytes (Heart Cell Atlas) and healthy lung AT1/AT2 cells (Human Lung Cell Atlas), use **Stage 1 assay-portable `+GENE`/`-GENE` residual ranks** paired with the single-cell `tahoe` `mean_delta_global.json` (never claim uncalibrated Stage 2 LFCs across mismatched assays).
  3. **Graveyard Compliance:** Stratify L1000 strictly by matched dose (`10 uM`) and exposure time (`24h` primary, `6h` secondary) before aggregation (`HLTH-20586`); adjust DepMap/PRISM viability cross-checks for cell-line doubling time and culture media (`HLTH-20177`).
  4. **Biological Traps:** Flag pan-HDAC inhibitors hitting **HDAC6** (vorinostat, panobinostat) due to HSP90-mediated HER2 protein degradation; separate transcriptional upregulators from post-translational surface stabilizers (lapatinib, statins); enforce **two-sided** cardiomyocyte `ERBB2` neutrality (neither spiked nor suppressed).
  5. **Attribution Guard:** Attribute T-DXd clinical framing and IHC >0 to <1+ definitions to Curigliano et al. (*ESMO Open* 2024); attribute molecular ADC resistance/HER2 downregulation to Mosele et al. (*Nature Medicine* 2023, DAISY), never Curigliano et al. 2024.

---

## 2. Repository Layout (Strict Isolation Inside `~/math-conjecture/hlth-20515-cellgemma/`)

```text
hlth-20515-cellgemma/
├── deep-research-result.md      # Phase 2 primary-source report (committed)
├── plan.md                      # Phase 3 execution plan (this file)
├── updates.md                   # Milestone & branch verification log
├── README.md                    # Project overview & reproducibility guide
├── Makefile                     # `make data`, `make test`, `make paper`
├── requirements.txt             # Pinned Python dependencies
├── data/                        # Locked manifests, SHA-256 checksums, small processed tables
├── src/
│   ├── prep_datasets.py         # Track 1: L1000, SciPlex, Repurposing Hub, HCA/HLCA, PRISM
│   ├── cellgemma_runner.py      # Track 2: Verbatim Stage 1 + Stage 2 Qualia GPU inference
│   ├── evaluate_benchmark.py    # Track 2/3: Metrics, baselines, bootstrap 95% CIs
│   ├── safety_and_rank.py       # Track 3: Cardiomyocyte + lung safety, PRISM/MOA filters, shortlist
│   └── build_repro_manifest.py  # Track 4/5: Generate `repro.json` with exact SHA-256 hashes
├── notebooks/
│   └── qualia_cellgemma_screen.ipynb  # Self-contained Qualia Pro GPU runner with JSONL checkpointing
├── results/                     # Fixed-seed benchmark metrics, safety scores, final shortlist CSV/JSON
├── tests/
│   └── test_verifiers.py        # Track 4: Independent automated verification suite
└── paper/
    └── hlth20515_cellgemma.tex  # Track 5: AMS LaTeX manuscript (latex_guideline.md compliant)
```

---

## 3. Parallel Work Tracks & Git Branch Plan

### Track 1 (`track1/data-prep` — Local WSL CPU, `0` cloud credits)
**Goal:** Build and SHA-256-lock all input tables and evaluation splits before touching Qualia GPU.
1. **Drug Library (`Broad Drug Repurposing Hub`):**
   - Download `repurposing_drugs_20200324.txt` and `repurposing_samples_20200324.txt`.
   - Filter to `clinical_phase` in `{"Launched", "Phase 3"}` with valid canonical SMILES and clean `pert_iname` mapping (`~2,000–2,500` unique small molecules).
2. **Primary Experimental Ground Truth (`LINCS L1000`):**
   - Download `GSE70138` (Phase II, 5.0 GB `.gctx.gz` + metadata) and `GSE92742` metadata (11 MB; optionally slice `GSE92742` `MCF7` `ERBB2` row via `h5py` if needed for broader coverage).
   - Extract directly measured `ERBB2` (Entrez `2064`, landmark `pr_is_lm=1`), `EGFR` (`1956`), `ERBB3` (`2065`), and `ESR1` (`2099`) Level 5 moderated z-scores for `MCF7` (primary), plus `BT20`, `MDAMB231`, `SKBR3`, and `MCF10A`.
   - **Strict stratification (`HLTH-20586`):** Keep `24h @ 10 uM` as the primary matched evaluation stratum (`6h @ 10 uM` as secondary sensitivity stratum); never pool mismatched timepoints or doses.
   - Lock fixed-seed (`seed = 20515`) evaluation panel (`n = 400` `MCF7` compounds: top `ERBB2` upregulators, downregulators, neutral controls, plus curated biological positive/negative controls from Track D) and a scaffold-disjoint train/test split for the Ridge baseline.
3. **Cross-Assay Ground Truth (`SciPlex 3`, `GSE139944`):**
   - Extract `MCF7` pseudobulk `ERBB2` log-fold changes across the 188 drugs (matched dose `10 uM` / `1 uM`) for bulk-vs-single-cell concordance.
4. **Healthy Tissue Baseline Profiles (`CellxGene` / `HCA`):**
   - Extract pseudobulked, protein-coding, library-size-normalized, `log1p`-transformed baseline expression vectors (`Source:` top-1,000 genes) for:
     - **Healthy adult human ventricular cardiomyocytes** (Heart Cell Atlas v1/v2 via `cellxgene-census` or `heartcellatlas.org`).
     - **Healthy adult human lung alveolar epithelial cells (`AT1`/`AT2`)** (Human Lung Cell Atlas via `cellxgene-census`) — auxiliary ILD safety control.
5. **Viability & Confounder Table (`DepMap / PRISM`):**
   - Download PRISM primary viability + `Model.csv` (culture media & doubling time) for breast cancer lines (`MCF7`, `MDAMB231`, `BT20`, `T47D`) to prepare doubling-time/media-adjusted cytotoxicity flags (`HLTH-20177`).

### Track 2 (`track2/qualia-gpu-inference` — Qualia Pro GPU, **50.00 Expiring Credits First!**)
**Goal:** Execute all `google/cellgemma-e4b` inference cleanly with resume-safe JSONL checkpointing before `2026-12-03`.
1. **Step 2A — Environment & 10-Drug Smoke Test (~5 min):**
   - Load `google/cellgemma-e4b` in `bfloat16` (`device_map="auto"`), inspect `controls_sample.json` and `decoders/{l1000,sciplex,tahoe}/mean_delta_global.json`.
   - Verify exact verbatim `PREAMBLE`, Gemma 4 turn wrapper (`add_special_tokens=False`), and sampling (`do_sample=True, temperature=0.7, max_new_tokens=8192`).
   - Run 10 biological control drugs (`fulvestrant`, `alpelisib`, `everolimus`, `entinostat`, `trametinib`, `vorinostat`, `lapatinib`, `tanespimycin`, `neratinib`, `doxorubicin`) to measure exact sec/drug throughput and verify `ERBB2` token parsing.
2. **Step 2B — Locked Quantitative Benchmark (`n = 400` L1000 `MCF7` + `n = 188` SciPlex `MCF7`):**
   - Run `CellGemma` (`l1000` decoder for L1000; `sciplex` decoder for SciPlex) with `seed = 20515` (and `n = 3` Monte Carlo repeats on a 50-drug subset to quantify sampling variance).
   - Compare against 3 baselines:
     - **B0:** Dataset mean-shift baseline (`mean_delta_global`).
     - **B1:** Morgan fingerprint (ECFP4, 2048-bit) Ridge regression trained on scaffold-disjoint L1000 `MCF7` compounds.
     - **B2:** MOA-class mean predictor.
   - Metrics (with 1,000× bootstrap 95% CIs): Pearson $r$, Spearman $\rho$, AUROC & AUPRC for `ERBB2` upregulation ($z > 1.5$), Top-$k$ precision ($k \in \{10, 20, 50\}$), and biological control directional accuracy.
3. **Step 2C — Full FDA-Approved / Phase 3 Repurposing Screen (`MCF7`):**
   - Screen all `Launched` (FDA-approved) small molecules with valid SMILES (`~1,800` drugs; plus `Phase 3` if budget permits) at `10 uM` (checkpointed every 25 drugs to `results/screen_mcf7_raw.jsonl`).
   - Take the **Top 60 `ERBB2`-upregulating hits** and run `n = 3` Monte Carlo seeds on `MCF7` + secondary confirmation on `BT20` / `MDAMB231` (TNBC HER2-low/zero context).
4. **Step 2D — Healthy Cardiomyocyte & Lung AT1/AT2 Safety Screen:**
   - Run the **Top 60 `ERBB2`-upregulating hits** + **10 cardiotoxicity/oncology reference controls** (e.g., `doxorubicin`, `sunitinib`, `sorafenib`, `fulvestrant`, `entinostat`, `alpelisib`) through `CellGemma` Stage 1 (`tahoe` single-cell `mean_delta_global.json`, `n = 3` seeds per drug) on:
     - Healthy human ventricular cardiomyocytes (Heart Cell Atlas)
     - Healthy human lung `AT1`/`AT2` cells (Human Lung Cell Atlas)

### Track 3 (`track3/safety-viability-ranking` — Local WSL CPU)
**Goal:** Compute selectivity & safety scores, apply pharmacological/viability filters, and produce the final 5–10 candidate shortlist.
1. **Assay-Portable Tumor-Selectivity Score (Stage 1 Signed Reciprocal Rank):**
   - For each gene $g$ in Stage 1 output, define signed reciprocal rank:
     $$S(g) = \begin{cases} +\frac{1}{\text{rank}_+(g) + 10} & \text{if } +g \text{ appears} \\ -\frac{1}{\text{rank}_-(g) + 10} & \text{if } -g \text{ appears} \\ 0 & \text{otherwise} \end{cases}$$
     averaged across `n = 3` Monte Carlo seeds.
   - **Tumor-Selectivity Index:** $\text{TSI}_{\text{CM}} = S_{\text{MCF7}}(\text{ERBB2}) - |S_{\text{CM}}(\text{ERBB2})|$ (penalizing **both** cardiomyocyte `ERBB2` upregulation *and* suppression!), plus $\text{TSI}_{\text{Lung}} = S_{\text{MCF7}}(\text{ERBB2}) - \max(0, S_{\text{Lung}}(\text{ERBB2}))$.
2. **Cardiotoxicity Panel Score:**
   - Aggregate signed reciprocal-rank violations across all 7 verified cardiomyocyte toxicity modules (`NPPA`, `NPPB`, `MYH7`, `TNNT2`, `TNNI3`, `TTN`, `PPARGC1A`, `CPT1B`, `GDF15`, `HSPA1A`, `CDKN1A`, `BAX`, `BBC3`, `CASP3`, `DDIT3`, `ATF3`, `HSPA5`, `ERBB4`, `NRG1`).
   - Hard-reject any hit that triggers `ERBB2` up/down in cardiomyocytes OR exceeds the cardiotoxicity stress threshold calibrated against `doxorubicin`/`sunitinib`.
3. **Confounder-Adjusted Viability & Pharmacology Filter:**
   - Cross-check PRISM breast cancer viability (adjusted for doubling time & culture media per `HLTH-20177`) to reject indiscriminate pan-cytotoxins.
   - Apply **MOA Liability Audit:** Flag/exclude HDAC6-targeting pan-HDACi (vorinostat, panobinostat), HSP90 inhibitors, irreversible pan-HER TKIs (neratinib), and anthracyclines.
   - Cross-check every finalist against experimental L1000/SciPlex ground truth and PubMed literature to clearly separate **known positive controls** from **novel repurposing hypotheses** → produce ranked **5–10 drug shortlist** (`results/shortlist_final.csv`).

### Track 4 (`track4/independent-verifier` — Independent Verifier Branch)
**Goal:** Mechanical verification of every script, split, metric, and checksum before merging any track to `main`.
- Implement `tests/test_verifiers.py` covering:
  1. Verbatim CellGemma prompt format (`<bos><|turn>user\n...`, `add_special_tokens=False`, exact `PREAMBLE`, top-1,000 gene ordering).
  2. Zero timepoint/dose pooling leakage in L1000 (`HLTH-20586`).
  3. Zero scaffold/compound overlap in Ridge baseline train/test split.
  4. Doubling-time & media covariate presence in PRISM adjustment (`HLTH-20177`).
  5. Exact numerical reproduction of benchmark metrics, bootstrap CIs, and safety scores from frozen `results/*.jsonl`.
  6. `repro.json` schema validation against `Okidoki9903/unsolved-science/schemas/repro-manifest.schema.json` and exact SHA-256 verification of all listed files.
- Merge rule: Every branch merges to `main` **only** after `make test` passes 100% (0 skips, 0 warnings).

### Track 5 (`track5/manuscript-and-submission` — Local WSL CPU, **Gate 3 Hard Stop**)
**Goal:** Publication-grade manuscript + submission pack, held locally until explicit user go-ahead.
1. Write `paper/hlth20515_cellgemma.tex` strictly following `\\wsl.localhost\Debian\home\ifeigen\math-conjecture\latex_guideline.md`:
   - Author: `Immanuel A. Garibaldi`, solo `"I"` voice, date below author, $\le 150$-word abstract, 3-pass `pdflatex` with 0 warnings / 0 overfull hboxes / 0 undefined references.
   - Include honest Leakage & Limitations section, PR #818 acknowledgment, and clear distinction between validated retrospective benchmark results and wet-lab-pending repurposing predictions.
2. Prepare `Okidoki9903/unsolved-science` `wet_lab_prediction` JSON (`prediction_card` + `repro.json` + artifact bundle) and Zenodo metadata (`ORCID 0009-0007-9210-6599`).
3. **HARD STOP (Gate 3):** Pause for user review before any `git push`, `gh repo create`, Zenodo upload, or PR creation.

---

## 4. Compute & Credit Budget (Urgent `2026-12-03` Window)

| Phase / Track | Hardware | Estimated Time / Credits | Notes |
|---|---|---|---|
| Track 1 (Data prep, L1000/SciPlex/HCA/PRISM) | Local WSL CPU | ~30 min (`0` credits) | Download & lock SHA-256 manifests locally first |
| Track 2A (Smoke test, 10 drugs) | **Qualia Pro GPU** | ~5 min (~1–2 credits) | Validate `CellGemma` BF16 + speed before scaling |
| Track 2B (Benchmark: 400 L1000 + 188 SciPlex) | **Qualia Pro GPU** | ~30–60 min (~10–15 credits) | Primary quantitative verification |
| Track 2C (FDA/Phase 3 `MCF7` screen, ~1,800 drugs) | **Qualia Pro GPU** | ~1.5–2.5 hrs (~20–30 credits) | Checkpointed every 25 drugs to JSONL; uses expiring 50 promo credits! |
| Track 2D (Top 60 hits × CM & Lung × 3 seeds = ~360 runs) | **Qualia Pro GPU** | ~20–40 min (~5–10 credits) | Overflow to Google Colab L4 (24 GB VRAM) only if needed |
| Tracks 3–5 (Analysis, verifier tests, AMS LaTeX paper) | Local WSL CPU | ~1–2 hrs (`0` credits) | Full mechanical verification + PDF build |

---

## 5. Verification Criteria ("Definition of Done")

1. **Benchmark Pass:** `CellGemma` achieves statistically significant positive correlation (Spearman $\rho$, 95% CI > 0) and beats the dataset mean-shift baseline (`B0`) and MOA-mean baseline (`B2`) on held-out/locked `LINCS L1000` `MCF7` `ERBB2` shifts (and achieves directional concordance on `SciPlex 3` `MCF7` and curated biological positive/negative controls).
2. **Safety Shortlist Pass:** Ranked shortlist of **5–10 FDA-approved / Phase 3 drugs** with (a) strong reproducible `ERBB2` upregulation in `MCF7` (`n = 3` seeds), (b) neutral cardiomyocyte `ERBB2` and clean cardiotoxicity panel score, (c) non-elevated lung `AT1`/`AT2` `ERBB2`, (d) non-cytotoxic doubling-time/media-adjusted PRISM profile, and (e) clean MOA audit (no HDAC6/HSP90 protein-degradation trap).
3. **Mechanical Reproducibility Pass:** `make test` passes 100% (0 skips), `repro.json` passes `repro-manifest.schema.json` + exact SHA-256 verification, and 3-pass `pdflatex` compiles `paper/hlth20515_cellgemma.pdf` with 0 warnings / 0 overfull hboxes / 0 undefined references.

---

## 6. Gate 2 Approval Checklist (For User Sign-Off)

Before spinning up Qualia Pro GPU (using the 50.00 credits expiring `2026-12-03`), please confirm:
1. **Scope:** Approve the single locked vector above (L1000 + SciPlex `ERBB2` benchmark → FDA-approved/Phase 3 `MCF7` screen → Stage 1 Cardiomyocyte + Lung AT1/AT2 safety filter → `wet_lab_prediction` submission acknowledging PR #818).
2. **Execution order:** Start **Track 1 (local WSL data prep, 0 credits)** immediately while preparing the self-contained **Qualia Pro GPU notebook (`notebooks/qualia_cellgemma_screen.ipynb`)** so we burn the expiring 50 promo credits cleanly with zero wasted GPU idle time.
