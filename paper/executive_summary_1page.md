# Executive Summary — HLTH-20515: CellGemma Calibration, Failure Modes, and Dual-Organ Safety Screen for HER2-Low Breast Cancer

**Author:** Immanuel A. Garibaldi (ORCID `0009-0007-9210-6599`) · **Date:** December 3, 2026  
**Target:** Unsolved Science `HLTH-20515` (`wet_lab_prediction`, acknowledging PR #818) · **Model:** `google/cellgemma-e4b` (Apache 2.0, commit `6212145e`) · **Status:** Computational predictions requiring wet-lab validation

---

## 1. Clinical Question & Scope

Trastuzumab deruxtecan (T-DXd) extends survival in HER2-low breast cancer (IHC 1+ or 2+/ISH−, ~60% of HER2-negative tumors), yet efficacy is limited by low baseline HER2 density and acquired HER2 downregulation (DAISY; Mosele et al., *Nat. Med.* 2023), while DESTINY-Breast04 recorded 12.1% adjudicated interstitial lung disease (ILD; 0.8% fatal) and 4.6% left ventricular dysfunction (Modi et al., *N Engl J Med* 2022; Curigliano et al., *ESMO Open* 2024). Because GTEx v8 median *ERBB2* expression is higher in lung (47.78 TPM) than breast (36.91 TPM) and adult ventricular cardiomyocytes require tightly bounded ERBB2/ERBB4 signaling (left ventricle 21.17 TPM), any *ERBB2*-upregulating small molecule must clear both cardiac and pulmonary safety screens. I executed 3,369 NVIDIA A100-80GB inference runs (`bfloat16`) to benchmark `google/cellgemma-e4b`, audit its failure modes, and screen 2,251 launched drugs across breast tumor, primary cardiomyocyte, and alveolar AT1/AT2 baselines.

## 2. Locked Calibration Benchmark (`n = 400`, Unseen Scaffolds)

On a deduplicated SigCom LINCS L1000 MCF-7 benchmark strictly stratified at 24 h / 10 µM (400 compounds across 143 unseen Bemis–Murcko scaffolds; 0 scaffold overlap with the 1,938-drug training split; 50 upregulators $z \ge 1.5$), `google/cellgemma-e4b` exhibits **78.5% zero-emission sparsity** on *ERBB2* (`86/400` non-zero):

| Model / Subset | $n$ | Pearson $r$ | Spearman $\rho$ | AUROC | Top-10 |
|---|---:|---:|---:|---:|---:|
| B0: Constant Mean-Shift | 400 | 0.0000 | 0.0000 | 0.5000 | 0.125 |
| B1: ECFP4 Morgan RidgeCV | 400 | 0.1618 | 0.1459 | **0.6611** | **0.300** |
| B2: Mechanism-of-Action (MOA) Mean | 400 | 0.1732 | 0.1961 | 0.6443 | 0.000 |
| CellGemma Stage 1 SRR (all) | 400 | 0.1041 | 0.1213 | 0.5490 | 0.200 |
| CellGemma Stage 2 LFC (all) | 400 | 0.1136 | 0.1084 | 0.5569 | 0.200 |
| **CellGemma S1 / S2 (non-zero)** | **86** | **0.2149 / 0.2340** | **0.2198 / 0.2018** | — | — |

Unconditionally, CellGemma beats `B0` (95% CIs strictly $> 0$) but trails `B1` and `B2` due to omission sparsity. **Conditional on non-zero emissions (`n = 86`, `df = 83`), concordance persists after partialling out total emitted DEG count** (Stage 1 partial $r = 0.2244$, $p = 0.0390$; partial $\rho = 0.2798$, $p = 0.0095$; Stage 2 partial $r = 0.2563$, $p = 0.0179$; partial $\rho = 0.2612$, $p = 0.0157$), ruling out generic perturbation-magnitude confounding.

## 3. Three Mechanistic Failure Modes of `google/cellgemma-e4b`

1. **Autoregressive Token Repetition (36.7% pooled corpus; 47.2% Exp 2 mean):** Despite verbatim Gemma 4 stop tokens (`eos_token_id=[1, 106]`), 36.7% of raw Stage 1 tokens across all 3,369 runs (34.0% per-run mean) and 47.2% mean (47.4% median) in Experiment 2 at the 8,192-token cap are repeated `±GENE` emissions, saturating the generation cap in 100% (400/400) of benchmark runs and truncating lower-rank targets.
2. **Cross-Seed Sampling Instability & False Attractors:** Across 3 seeds (`20515–20517`, `temperature=0.7`), MCF-7 full-DEG pairwise Jaccard has mean `0.313` (median `0.318`, pairwise IQR `0.18–0.42`; lung AT1 mean `0.463`, lung AT2 mean `0.431`, CM mean `0.092`), while cross-seed *ERBB2*-positive drug-set Jaccard in MCF-7 spans `0.27–0.36`. Only 17/48 top hits reproduced $\ge 2/3$ positive MCF-7 seeds; `resveratrol` ranked #1 unfiltered (`3/3` positive, $\text{TSI} = +0.0293$) despite weak experimental L1000 induction ($z = +0.370 < 0.5$).
3. **Out-of-Distribution (OOD) Primary Cardiomyocyte Premature-EOS Collapse (52.0%):** In primary cardiomyocytes, `92/177` runs terminated in $<50$ tokens (median `22` tokens), producing a strong length-confounded false-safety artifact (tokens vs. tracked panel genes $\rho = 0.8399$, $p = 2.62 \times 10^{-48}$; tokens vs. raw cardiotoxicity $\rho = 0.8124$, $p = 7.54 \times 10^{-43}$). Ungated scoring misclassified `doxorubicin` (median `22` tokens) and `doravirine` (median `4` tokens) as cardiac-safe (`0.0`). Enforcing $\ge 2/3$ non-collapsed seeds ($\ge 500$ tokens) flags `34/59` drugs as `ood_collapsed_unassessed`.

## 4. Hardened Exploratory Shortlist & Critical Caveats

Filtering 2,251 launched drugs through multi-seed MCF-7 replication ($\ge 2/3$), control separation (`11` controls exported to `results/safety_controls_audit.csv`), L1000 concordance ($z \ge 0.5$ when measured), deterministic organic medicinal chemistry (`0` PAINS/Brenk alerts), HLTH-20177-adjusted PRISM viability, and CM evaluability gating yields **four caveated exploratory candidates**:

| Candidate | MCF-7 (+/-) | CM Status (nc; med tok) | $\bar{C}_{\text{nc}}$ | $\text{TSI}_{\text{comb}}$ | $Q$ | L1000 $z$ | Lung ILD | Total $C_{\max}$ / Unbound $C_{\max,u}$ (PPB) | Key Caveat |
|---|---|---|---|---:|---:|---:|---:|---|---|
| **dyphylline** | 3/0 | `evaluable` (2/3; 8192) | 0.0111 | +0.0029 | **−0.0026** | unmeas. | **0.0420** | 39–71 µM / **35–65 µM** (<10%) | Only CM-evaluable hit; negative $Q$; pooled AT1/AT2 ILD (`+COL1A1/+TGFB1/+CTSB`) & `+CDKN1A` |
| **doravirine** | 3/0 | `ood_collapsed` (0/3; 4) | NaN | +0.0039 | NaN | unmeas. | 0.0036 | ~2.26 µM / **~0.54 µM** (76%) | CM unassessed (4 tok); unbound $C_{\max,u}$ ~18.5× below 10 µM |
| **cenobamate** | 2/0 | `ood_collapsed` (0/3; 274) | NaN | +0.0019 | NaN | unmeas. | 0.0037 | 100–222 µM / **40–89 µM** (60%) | CM unassessed; L1000/PRISM unmeasured |
| **conivaptan** | 2/1 (mixed) | `ood_collapsed` (1/3; 256) | 0.0353 | +0.0052 | NaN | **+1.169** | 0.0030 | ~1.24 µM IV peak (0.38 maint.) / **~0.012 µM** (99%) | Mixed-sign MCF-7; CM unassessed; unbound peak ~800× below 10 µM; sole L1000-confirmed hit (`+ERBB3`) |

**Additional biological limits:** Epithelial AT1/AT2 modeling (pooled $n = 6$ runs/drug) cannot capture FcγR-mediated alveolar macrophage uptake and lysosomal cathepsin B (*CTSB*) linker cleavage driving clinical T-DXd pneumonitis, and drug-induced G1 arrest (`+CDKN1A`) can antagonize S-phase DXd DNA damage.

## 5. Minimal Wet-Lab Falsification Assay & Reproducibility

Test candidates across `0.3–10 µM` (adding `0.003–0.1 µM` sub-micromolar arms for conivaptan, whose unbound clinical peak `~0.012 µM` lies well below the `0.3–10 µM` grid; 24 h / 72 h) in MCF-7, T-47D, and MDA-MB-231 alongside DMSO, fulvestrant (`1 µM`), and lapatinib (`1 µM`) for: (1) *ERBB2*/*ERBB3* RT-qPCR, non-permeabilized flow cytometry surface HER2 MFI, and EdU S-phase fraction; (2) 24–48 h pre-treatment followed by 72 h T-DXd $\text{IC}_{50}$ shift; and (3) 48 h human iPSC-CM impedance/viability plus alveolar epithelial–macrophage co-culture *ERBB2*/*NPPA*/*GDF15*/*CTSB* RT-qPCR. **Falsified if** surface HER2 rises $<1.5\times$ (or T-DXd $\text{IC}_{50}$ improves $<2\times$) at concentrations $\le 3\times$ human clinical **unbound $C_{\max,u}$**, S-phase drops $>50\%$, or hiPSC-CM contractility/viability falls $>20\%$ or cardiac *ERBB2* shifts outside $0.7\times\text{--}1.3\times$.

All scripts, manifests, raw gzipped tokens, and figures are archived in `hlth-20515-cellgemma` (verified `14/14` pytest PASS, `3/3` `sci_check.py` PASS, `0` Brenk/PAINS alerts, `0` LaTeX warnings; full manuscript: `paper/hlth20515_cellgemma.pdf`).
