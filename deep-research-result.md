# Primary-Source Deep Research Report: HLTH-20515 (CellGemma × HER2-Low Breast Cancer)

**Top-Line Summary:** `ERBB2` (Entrez ID `2064`) is one of the 978 directly measured LINCS L1000 landmark genes (`pr_is_lm = 1`), making `MCF7` L1000 (`29,312` Phase I + `12,737` Phase II compound signatures) and `SciPlex 3` (`MCF7`, 188 drugs) strong real-world ground truth for benchmarking `google/cellgemma-e4b` (`Gemma 4 E4B`, 8B total / 4.5B effective parameters, Apache 2.0). However, four critical primary-source constraints govern our experimental design: (1) `google/cellgemma-e4b` was fine-tuned on L1000/SciPlex/Tahoe without a published held-out drug manifest in the HF repo, requiring explicit leakage-aware framing; (2) Stage 2 `ExpressionDecoder` MLPs do not transfer across assays, so healthy cardiomyocyte and lung safety screening must use Stage 1 assay-portable `+GENE`/`-GENE` residual ranks paired with the single-cell `tahoe` mean-shift baseline; (3) pan-HDAC inhibitors induce an `ERBB2` mRNA-vs-protein inversion via HDAC6/HSP90; and (4) PR #818 already merged a `spec_audit` on `HLTH-20515` at `Okidoki9903/unsolved-science`, making `wet_lab_prediction` (with `repro.json`, `prediction_card`, and Zenodo DOI) our highest-leverage submission type.

---

## 1. Source Paper & Clinical Context: Curigliano et al., *ESMO Open* (April 2024)

- **Primary Source:** G. Curigliano, R. Dent, H. Earle, S. Modi, P. Tarantino, G. Viale, S.M. Tolaney, *"Open questions, current challenges, and future perspectives in targeting human epidermal growth factor receptor 2-low breast cancer"*, *ESMO Open*, Vol. 9, Issue 4, 102989 (April 2024).
  - DOI: [https://doi.org/10.1016/j.esmoop.2024.102989](https://doi.org/10.1016/j.esmoop.2024.102989)
  - Open-Access Full Text (PMC): [https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11024577/](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11024577/)

### Key Verified Clinical Facts & Open Questions
1. **HER2-Low & Lower-Bound Definitions:**
   - **HER2-low** is defined as **IHC 1+ or IHC 2+/ISH-negative**, representing ~60% of traditionally HER2-negative breast cancers (up to 85% of HR+ and up to 63% of TNBC).
   - **Attribution Guard (Terminology):** The term *"ultralow"* appears **0 times** in Curigliano et al. (2024). The paper subdivides ASCO/CAP 2018 IHC 0 into **"HER2 IHC >0 to <1+"** (*faint or barely perceptible HER2 staining in ≤10% of cells*) and **"HER2-null"** (*no membrane staining*).
   - **Lower-bound activity:** Phase II **DAISY** (`n = 36` IHC 0) showed **30.6%** (11/36) confirmed ORR with T-DXd; Phase III **DESTINY-Breast06** (`NCT04494425`) evaluates T-DXd in HR+/HER2-low and HER2 IHC >0 to <1+.
2. **Spatial & Temporal Heterogeneity and IHC Discordance:**
   - Worst interobserver concordance is between IHC 0 and 1+ (as low as **26%** overall; **15%** for IHC 0 vs. **71–73%** for IHC 1+). After low-end scoring training, ~30% of historical IHC 0 cases are rescored as HER2-low.
   - Paper recommends reporting both intratumoral heterogeneity (% cells per IHC score) and spatial pattern (**clonal** vs. **mosaic**) because T-DXd's bystander effect depends on spatial architecture.
3. **T-DXd Mechanism & Attribution Guard on Resistance:**
   - T-DXd uses a plasma-stable tetrapeptide cleavable linker, topoisomerase I inhibitor payload (DXd), high drug-to-antibody ratio (**DAR ≈ 8** vs. ≈3.5 for T-DM1), and a membrane-permeable payload enabling a **bystander effect**.
   - **Attribution Guard (Resistance):** The words `"resistance"` and `"downregulation"` appear **0 times** in Curigliano et al. (2024). Any discussion of acquired T-DXd resistance via HER2 downregulation or `SLX4`/TOP1 mutations must cite external primary literature (e.g., Mosele et al., *Nature Medicine* 2023, DAISY translational study), **not** Curigliano et al. (2024).
4. **Key On-Target / Off-Tumor ADC Toxicities (DESTINY-Breast04):**
   - **Left Ventricular Dysfunction (LVD) / Cardiotoxicity:** LVD = **4.6%**, Grade 2–3 decreased LVEF = **13.2%** (vs. 5.8% chemotherapy; vs. 0.4% LVD / 2.3% decreased LVEF in DESTINY-Breast03 HER2+ where prior anti-HER2 screening had already filtered cardiac-vulnerable patients). Requires baseline LVEF and monitoring every 3–4 months.
   - **ILD / Pneumonitis:** Adjudicated drug-related ILD = **12.1%** (Grade 3: **1.3%**, Grade 5/fatal: **0.8%**). Requires permanent discontinuation at Grade ≥2. (Cross-ref: GTEx v8 shows normal **Lung `ERBB2` = 47.78 TPM**, higher than Breast Mammary Tissue 36.91 TPM and Heart Left Ventricle 21.17 TPM—strongly motivating an auxiliary **healthy lung epithelial** safety check alongside cardiomyocytes!)
   - **Nausea / Vomiting:** Any-grade / Grade ≥3 nausea **73% / 4.6%**, vomiting **34% / 1.3%**.

---

## 2. Platform Spec: `unsolvedscience.org` (`Okidoki9903/unsolved-science`)

- **Problem Entry:** [`web/data/shards/health-sciences.json`](https://raw.githubusercontent.com/Okidoki9903/unsolved-science/main/web/data/shards/health-sciences.json) — `HLTH-20515`, `status: "open"`, `statement_status: "missing"`, `spec_audit: "community_audit_needed"`, `tier2_simulation` / `docker_benchmark`, `verifier_repo: "verifiers/pending/hlth-20515"`.
- **CRITICAL DISCOVERY — Already-Merged PR #818 (`2026-11-30`):**
  - URL: [https://github.com/Okidoki9903/unsolved-science/pull/818](https://github.com/Okidoki9903/unsolved-science/pull/818)
  - File on `main`: `submissions/solutions/HLTH-20515/jakeybakeypants-spec-audit-her2-low-breast-cancer-benchmark.json`
  - Already audited the `docker_benchmark` mismatch, ClinicalTrials.gov v2 (184 HER2-low trials), GTEx v8 `ERBB2` expression (`Lung` 47.78 TPM, `Breast` 36.91 TPM, `Heart_Left_Ventricle` 21.17 TPM), and a synthetic IHC 0/1+ discordance simulation (`HLTH-20515-B1`).
  - **Consequence:** Do **not** file a duplicate `spec_audit`. Our cleanest, highest-value contribution is a **`wet_lab_prediction`** (`+80 pts`, with `prediction_card`, `repro.json`, `paper`, `orcid`, and `doi`) — explicitly acknowledging PR #818 in our discussion — and/or a separate `milestone` / verifier PR if needed later.
- **Strict Submission & CI Rules (`schemas/submission.schema.json`, `schemas/repro-manifest.schema.json`, `scripts/verify_submissions.py`):**
  - Submissions live strictly in `submissions/solutions/HLTH-20515/<lowercase-github-handle>-<slug>.json` and artifacts in `submissions/solutions/HLTH-20515/artifacts/...` (never a root `artifacts/` folder).
  - `wet_lab_prediction` requires `prediction_card` (`prediction`, `falsification_criterion`, `minimal_protocol`, each ≥30 chars).
  - `repro.json` (checked by `tools/sci_check.py` in `chem-bio-verify.yml`) requires pinned Python version, pinned requirements, `random_seed`, `datasets` (HTTPS URLs + SHA-256 + license), `files` (exact SHA-256), and `claimed_results` (`metric`, `value`, `tolerance`, `output_file`). CI verifies schema and SHA-256 hashes without executing GPU code.
  - Verifier tamper protection: PRs touching `verifiers/`, `tools/`, `scripts/`, `schemas/`, `.github/` require manual maintainer review and cannot self-verify a `solution` in the same PR.
- **Graveyard Pitfalls to Avoid (`submissions/graveyard/HLTH-*`):**
  1. **`HLTH-20177` (DepMap confounding):** 99.46% of DepMap 24Q4 lines use undialyzed FBS; basal media (RPMI vs. DMEM) shifts CRISPR dependencies ($p = 0.0024$); 2D drug correlations attenuate under **cell-line doubling-time** and **media** adjustment. **Rule:** Always adjust PRISM/DepMap viability cross-checks for doubling time and culture media!
  2. **`HLTH-20586` (Staggered timepoint pooling):** GEO `GSE275727` pooled 5h/6h/7h treatment replicates against 5h-only controls. **Rule:** Audit per-signature exposure time (`pert_itime`, e.g., 6h vs. 24h) and dose (`pert_idose`, e.g., 10 µM) in L1000 before pooling; stratify strictly by matched timepoint and dose!
  3. **`HLTH-20039` (Temporal/leakage discipline):** Always enforce strict leakage-free holdouts and report null/negative results honestly with confidence intervals.

---

## 3. Core Model: Google DeepMind `google/cellgemma-e4b`

- **Primary Sources:**
  - Hugging Face Repo & Model Card: [https://huggingface.co/google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b) (License: **Apache 2.0**, released Dec 1, 2026)
  - Official Launch Blog: [https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/)
  - Base Model: `google/gemma-4-E4B-it` (`Gemma4ForCausalLM`, `bfloat16`)

### Exact Architecture & Runtime Specs (Verified from `config.json` & `README.md`)
| Property | Verified Value |
|---|---|
| Architecture | `Gemma4ForCausalLM` (`gemma4_text`, dense with Per-Layer Embeddings) |
| Total / Effective Parameters | **8B total** (with PLE embeddings) / **4.5B effective** |
| Layers / Hidden Size | 42 layers (`hidden_size=2560`, `intermediate_size=10240`, `sliding_window=512`, 7 global attention layers) |
| Vocabulary Size | **282K** (extended with ~20K / 19,881 single-token human protein-coding gene symbols) |
| Context Length | 16K training context (`max_position_embeddings=131072`) |
| Dtype / VRAM Footprint | `bfloat16` (~16 GB weights + KV cache → fits comfortably on **24 GB NVIDIA L4** or Qualia A10G/L4/A100 GPU) |
| Required Packages | `transformers` (Gemma 4 support), `torch`, `accelerate`, `safetensors`, `huggingface_hub` |
| Sampling Config (Official Eval) | `do_sample=True`, `temperature=0.7`, `max_new_tokens=8192` |

### Exact Two-Stage Inference Pipeline (Verified Verbatim from `README.md`)
1. **Stage 1 (`CellGemma`):**
   - Strictly non-conversational. **No system prompt, no `<|think|>` token.**
   - Turn wrapper (tokenize with **`add_special_tokens=False`** to avoid duplicate `<bos>`):
     ```text
     <bos><|turn>user
     {prompt}<turn|>
     <|turn>model
     ```
   - Exact verbatim preamble:
     > `Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.`
   - Exact small-molecule perturbation block:
     ```text
     Drug name: <name>
     Drug SMILES: <canonical_smiles>
     Concentration: <dose> uM
     ```
   - Baseline expression preprocessing: pseudobulk raw counts → subset to protein-coding genes → library-size normalize → `log1p`. Format `Source:` as top-1,000 expressed genes (`>0`, highest first, space-separated uppercase HGNC symbols) and `Mean Global prediction:` as top-1,000 genes of `max(0, control + mean_delta_global)` using `decoders/<dataset>/mean_delta_global.json`.
   - Output: ranked `+GENE` (upregulated residual) and `-GENE` (downregulated residual) tokens; **rank order encodes magnitude**.
2. **Stage 2 (`ExpressionDecoder`):**
   - Lightweight MLP (`BatchNorm1d(input_dim+1)` → `Linear/ReLU` hidden layers → `Linear(d, 1)` with ELU-like non-negativity scaling) loaded from `decoders/<dataset>/config.json`, `model.safetensors`, and `mean_delta_global.json`.
   - Features per predicted gene: `[is_up, float(rank), float(len(up)), float(len(down))] + [0.0]*7 + [1.0]` plus `baseline[idx]`.
   - Available pretrained decoders (10):
     - Small molecules: `tahoe`, `l1000`, `emeraldbay`, `sciplex`
     - CRISPR: `nadig/replogle` (`hepg2`, `jurkat`, `k562`, `rpe1`), `vcc`, `norman`
     - Cytokines & clinical: `parse`, `dong`, `tisch`

### CRITICAL AUDIT: Data Leakage & Cross-Assay Transfer Limitations
1. **Data Leakage Risk on L1000 / SciPlex / Tahoe:**
   - The HF model card reports official CellGemma benchmark performance on L1000 (`Unseen Pert./Cell: 0.38 ± 0.01`, `Unseen Perturbation: 0.34 ± 0.01`, `Unseen Cell Line: 0.15 ± 0.01`) and SciPlex (`Unseen Perturbation: 0.28 ± 0.02`, `Unseen Mechanism: 0.24 ± 0.04`), all beating the mean-shift baseline.
   - **HOWEVER**, the HF model card does **not** confirm whether the *publicly released* `google/cellgemma-e4b` checkpoint excludes those test splits or was trained on 100% of the 10 datasets, nor does it publish the split manifest in the HF repo.
   - **Mitigation in Our Protocol:**
     1. Inspect `controls_sample.json` and `decoders/l1000/` on Qualia to verify exact L1000 gene universe and scale.
     2. Disclose L1000/SciPlex overlap transparently as **retrospective concordance & calibration benchmarking** (not falsely claimed as guaranteed zero-shot if training overlap cannot be ruled out).
     3. Include an **external/independent validation check** (e.g., drugs/MOAs evaluated across independent assay modalities: L1000 bulk vs. SciPlex 3 scRNA-seq cross-assay concordance + curated literature positive/negative biological controls + any independent GEO bulk RNA-seq MCF7 drug dataset not in CellGemma's 10 fine-tuning sets).
2. **Stage 2 Decoder Assay-Transfer Limitation (Critical for Cardiomyocyte & Lung Safety!):**
   - Official documentation explicitly states: *"Decoders don't transfer across assays with different normalization or sequencing technology (for example, bulk L1000 vs. single-cell). For new assays, retrain a decoder on a small set of matched data."*
   - Furthermore, fine-tuning perturbation data is skewed toward cancer cell lines and immune cells; healthy primary adult cardiomyocytes and lung epithelial cells are out-of-distribution (OOD).
   - **Mitigation in Our Protocol:** For healthy human cardiomyocytes (Heart Cell Atlas) and healthy lung alveolar epithelial cells (Human Lung Cell Atlas), use **Stage 1 assay-portable ranked residual tokens (`+GENE` / `-GENE` rank, reciprocal rank score, and presence across `n` Monte Carlo samples at `temperature=0.7`)** with the single-cell `tahoe` `mean_delta_global.json` (which matches `log1p`-normalized pseudobulked scRNA-seq), and treat any Stage 2 LFCs on primary healthy tissues strictly as secondary exploratory readouts.

---

## 4. Public Experimental Datasets & Verified Direct URLs

### A. Primary Ground Truth — LINCS L1000 (`GSE92742` Phase I & `GSE70138` Phase II)
- **DEFINITIVE VERIFICATION (`GSE92742_Broad_LINCS_gene_info.txt.gz`):**
  - **`ERBB2` (Entrez ID `2064`) IS A DIRECTLY MEASURED L1000 LANDMARK GENE** (`pr_is_lm = 1`, `pr_is_bing = 1`).
  - `EGFR` (`1956`) and `ERBB3` (`2065`) are also directly measured landmark genes (`pr_is_lm = 1`). `ESR1` (`2099`) is BING (`pr_is_lm = 0, pr_is_bing = 1`).
- **Breast Cancer Cell Lines Verified in L1000 (`cell_info` & `sig_info`):**
  - **`MCF7`** (Luminal A, ER+/PR+, non-amplified HER2-low/ultralow): **29,312** `trt_cp` signatures (**11,265** unique compounds) in `GSE92742`; **12,737** (`1,785` compounds) in `GSE70138`. *Only deep-coverage breast line.*
  - **`BT20`** (TNBC/Basal, HER2-zero to HER2-low): 1,406 (`176` compounds) Phase I; 1,416 (`110`) Phase II.
  - **`MDAMB231`** (TNBC, HER2-zero IHC 0 FDA negative control): 1,405 (`176`) Phase I; 1,411 (`110`) Phase II.
  - **`HS578T`** (TNBC, HER2-zero): 1,400 (`176`) Phase I; 1,412 (`110`) Phase II.
  - **`SKBR3`** (HER2 3+ amplified positive control): 1,393 (`176`) Phase I; 1,410 (`110`) Phase II.
  - **`MCF10A`** (immortalized normal breast epithelial control): 1,406 (`176`) Phase I; 1,410 (`110`) Phase II.
  - **Gap noted:** `T47D` and `MDAMB468` are **NOT** present in `GSE92742` or `GSE70138`.
- **Direct NCBI GEO URLs (Verified Live):**
  - Phase I (`GSE92742`): `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE92nnn/GSE92742/suppl/`
    - `GSE92742_Broad_LINCS_Level5_COMPZ.MODZ_n473647x12328.gctx.gz` (20 GB gz; slice `MCF7` + `ERBB2` via `h5py` without full RAM load)
    - `GSE92742_Broad_LINCS_sig_info.txt.gz` (11 MB), `pert_info.txt.gz` (1.1 MB), `gene_info.txt.gz` (212 KB), `cell_info.txt.gz` (2.5 KB)
  - Phase II (`GSE70138`): `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70138/suppl/` (`https://ftp.ncbi.nlm.nih.gov/geo/series/GSE70nnn/GSE70138/suppl/`)
    - `GSE70138_Broad_LINCS_Level5_COMPZ_n118050x12328_2017-03-06.gctx.gz` (5.0 GB gz — fast, compact, ideal primary validation slice alongside Phase I!)
    - `GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz` (1.9 MB), `pert_info_2017-03-06.txt.gz` (80 KB), `gene_info_2017-03-06.txt.gz` (212 KB), `cell_info_2017-04-28.txt.gz` (2.5 KB)

### B. Complementary scRNA-seq Ground Truth — Sci-Plex 3 (`GSE139944`) & Tahoe-100M
- **Sci-Plex 3 (Srivatsan et al., *Science* 2020):** `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944` — 188 small molecules × 4 doses in **`MCF7`** (+ A549, K562) via full-transcriptome `sci-RNA-seq3`. Ideal cross-assay ground truth comparing bulk L1000 vs. scRNA-seq `ERBB2` mRNA shifts!
- **Tahoe-100M:** `https://huggingface.co/datasets/tahoebio/Tahoe-100M` and precomputed DE tables `https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m`.

### C. Clinical Annotation & Viability — Broad Drug Repurposing Hub & DepMap / PRISM
- **Broad Drug Repurposing Hub (Verified Live Direct S3 URLs, `sep="\t", skiprows=9`):**
  - Drugs (`6,798` drugs; `pert_iname`, `clinical_phase`, `moa`, `target`, `disease_area`, `indication`): `https://s3.amazonaws.com/data.clue.io/repurposing/downloads/repurposing_drugs_20200324.txt`
  - Samples (`13,555` samples; `broad_id`, `pert_iname`, `smiles`, `InChIKey`, `pubchem_cid`): `https://s3.amazonaws.com/data.clue.io/repurposing/downloads/repurposing_samples_20200324.txt`
- **DepMap / PRISM Repurposing:** `https://depmap.org/portal/api/download/files` (PRISM viability + `Model.csv` culture media + doubling-time covariates to satisfy the `HLTH-20177` confounder adjustment rule).

### D. Healthy Human Tissue Safety Atlases (CellxGene / HCA)
- **Heart Cell Atlas (Healthy Adult Human Ventricular Cardiomyocytes):**
  - Portal: [https://www.heartcellatlas.org/](https://www.heartcellatlas.org/) (v1 Litviňuková et al. *Nature* 2020; v2 Kanemaru et al. *Nature* 2023) and CZ CELLxGENE Census (`cellxgene-census` Python API, `tissue_general == "heart"`, ventricular cardiomyocytes).
  - Baseline `ERBB2` is **detectably expressed** in healthy adult ventricular cardiomyocytes alongside `ERBB4` and `NRG1`.
- **Auxiliary Lung Safety Atlas (Human Lung Cell Atlas via CELLxGENE Census):**
  - `tissue_general == "lung"`, alveolar type 1/2 epithelial cells (`AT1`/`AT2`) — included as a secondary safety screen because GTEx normal lung `ERBB2` (47.78 TPM) exceeds breast tissue and T-DXd has a 12.1% ILD/pneumonitis rate.

---

## 5. HER2-Low Pharmacology & Cardiotoxicity Gene Panels

### A. Biological Positive & Negative Controls for `ERBB2` Modulation
| Category | Representative Agents | Mechanism & Critical Caveat | Primary Verification |
|---|---|---|---|
| **Transcriptional Positive Controls (ER+ HER2-low: MCF7)** | **Fulvestrant**, **Tamoxifen** (SERD/SERM); **Alpelisib**, **Everolimus** (PI3K/mTORi); **Palbociclib**, **Abemaciclib** (CDK4/6i, chronic); **Trametinib** (MEKi) | Relief of ERα / AKT–FOXO3a / MAPK negative feedback loops drives adaptive *ERBB2* (+ *ERBB3*) transcriptional upregulation. Endocrine/CDK4/6i are ER+-restricted; CDK4/6i strongest at chronic exposure. | Preclinical luminal adaptive RTK rewiring literature |
| **Epigenetic Positive Controls (with HDAC6 Trap!)** | **Entinostat**, **Romidepsin** (Class I-selective HDACi); **Decitabine** (DNMTi, requires S-phase) | Chromatin relaxation increases *ERBB2* mRNA in MCF7 & MDA-MB-231. **TRAP:** Pan-HDACi hitting **HDAC6** (**vorinostat**, **panobinostat**) hyperacetylate **HSP90** and cause **proteasomal degradation of HER2 protein**, inverting mRNA vs. surface protein! | Epigenetic & HDAC6–HSP90–HER2 chaperone literature |
| **Post-Translational Surface Controls (Not Primarily mRNA)** | **Lapatinib** (reversible HER2/EGFR TKI); **Lovastatin / Atorvastatin** (statins) | Lapatinib stabilizes inactive surface HER2 dimers (PMID: `19060928`); statins deplete CAV-1 to increase surface HER2 density for T-DXd (`NCT07619365`, Sahin et al. *Clin Cancer Res* 2026). Useful to distinguish mRNA vs. surface-protein mechanisms. | Scaltriti et al. 2009 (*Oncogene*, PMID `19060928`); NCT07619365 |
| **Biological Negative Controls** | **Tanespimycin (17-AAG)**, **Luminespib (AUY922)** (HSP90i); **Neratinib** (irreversible pan-HER TKI) | HSP90i triggers proteasomal degradation of HER2 + massive `HSPA1A` heat-shock response; neratinib promotes HER2 internalization/lysosomal degradation. | Chaperone & pan-HER TKI literature |

### B. Dual Cardiomyocyte Safety Mechanism & Standard Transcriptomic Toxicity Panel
1. **Why Cardiomyocyte `ERBB2` Must Be Strictly Neutral (Neither Spiked Nor Suppressed):**
   - **Loss / Blockade (`ERBB2` down):** Disrupts endothelial `NRG1`→`ERBB4`/`ERBB2` survival signaling, causing dilated cardiomyopathy and mitochondrial metabolic dysregulation (Crone et al. *Nature Medicine* 2002, PMID `11984589`; Ozcelik et al. *PNAS* 2002, PMID `12072561`; Kitani et al. *Circulation* 2019, PMID `30866650`).
   - **Activation / Upregulation (`ERBB2` up):** Drives adult cardiomyocyte dedifferentiation, sarcomere disassembly, and hypertrophy (D'Uva et al. *Nature Cell Biology* 2015, PMID `25848746`) **AND** increases on-target T-DXd binding and DXd topoisomerase-I payload delivery into heart muscle!
2. **Literature-Grounded Cardiomyocyte Toxicity Gene Panel** (Burridge et al. *Nat Med* 2016, PMID `27122751`; Sharma et al. *Sci Transl Med* 2017, PMID `28179477`; Kitani et al. *Circulation* 2019, PMID `30866650`):
   - **Wall Stress / Hypertrophy (Fetal Program, bad if UP):** `NPPA`, `NPPB`, `MYH7` (and `MYH6` DOWN)
   - **Sarcomeric / Contractile Integrity (bad if DOWN):** `TNNT2`, `TNNI3`, `TTN`, `ACTN2`, `MYBPC3`
   - **Mitochondrial / Energy Metabolism (bad if DOWN — primary trastuzumab axis):** `PPARGC1A`, `CPT1B`, `SLC2A4`
   - **Oxidative / Proteotoxic Injury (bad if UP):** `GDF15`, `HSPA1A`
   - **DNA Damage / p53 / Apoptosis (bad if UP):** `CDKN1A`, `BAX`, `BBC3`, `CASP3`, `FAS`, `MDM2`
   - **ER Stress / UPR (bad if UP):** `DDIT3`, `ATF3`, `ATF4`, `HSPA5`
   - **On-Target HER/NRG Axis (must remain neutral):** `ERBB2`, `ERBB4`, `NRG1`

---

## 6. Unresolved Items & Direct Pre-GPU Verification Checks

1. **CellGemma Released-Checkpoint Split Disclosure:** The HF model card does not publish the exact L1000/SciPlex train/test drug list. Before running full screening on Qualia, we will inspect `controls_sample.json` and `decoders/l1000/mean_delta_global.json` in `google/cellgemma-e4b`, and check whether any independent GEO MCF7 drug-perturbation RNA-seq dataset (outside CellGemma's 10 fine-tuning sets) can be added as an airtight external zero-leakage test.
2. **Tahoe-100M Breast Line Coverage:** Confirm which breast cancer cell lines appear in `PIE_tahoe100m` metadata before downloading Tahoe shards (if MCF7/T47D are present, Tahoe provides an additional scRNA-seq check; otherwise `LINCS L1000` + `SciPlex 3` already provide full dual-modality coverage).
3. **Exact Qualia GPU Hardware & Runtime Budget:** Confirm GPU model (e.g., L4 / A10G / A100) and BF16 tokens/sec on Qualia Pro (`50.00` credits expiring `2026-12-03`) with a 10-drug smoke test before launching the full FDA-approved library screen.
