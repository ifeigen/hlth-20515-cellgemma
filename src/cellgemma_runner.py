#!/usr/bin/env python3
"""Track 2: Self-contained Qualia Pro GPU inference runner for google/cellgemma-e4b.

Implements the verbatim Stage 1 prompt template, Gemma 4 EOS/EOT stopping (<turn|>),
left-padded batched generation, and Stage 2 ExpressionDecoder from google/cellgemma-e4b
(pinned commit 6212145e0131d3744171739ea5232afc6aaa7c76).

Features:
  - CLI stages: smoke | benchmark | screen | safety
  - Default --max-new-tokens 8192 (official eval budget) with EOS=[eos, <turn|>] stopping
  - Left-padded batched generation (--batch-size 4 default) for 3-5x GPU throughput
  - Checkpointed JSONL output flushed every --checkpoint-every (default 25) items, plus
    companion gzipped full raw Stage 1 text (results/<stage>_raw_tokens.jsonl.gz)
  - Per-stage provenance merged into results/run_provenance.json (never overwrites prior stages)
  - Pure-Python prompt/parsing/decoder-filtering helpers importable without torch/GPU
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import sys
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

MODEL_ID = "google/cellgemma-e4b"
PINNED_REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"
DEFAULT_SEED = 20515
DEFAULT_MAX_NEW_TOKENS = 8192
DEFAULT_BATCH_SIZE = 4
SAFETY_SEEDS = (20515, 20516, 20517)
GEMMA4_EOT_TOKEN = "<turn|>"
GEMMA4_EOT_FALLBACK_ID = 106
GEMMA4_PAD_FALLBACK_ID = 0

# Official verbatim preamble from google/cellgemma-e4b README.md
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Verified LFS SHA-256s for pinned revision 6212145e0131d3744171739ea5232afc6aaa7c76
PINNED_WEIGHT_SHA256 = {
    "model-00001-of-00003.safetensors": "d32c67754e1bf17fe98d5905fe069f31e4d713dd22851bb8e45ee54ff8bbe5b9",
    "model-00002-of-00003.safetensors": "1169c1e380b2058920ef491f7d2ce07349d29ff0d7e8b7d628b65a287eeed088",
    "model-00003-of-00003.safetensors": "8ca25d2f8050af10a6837ff7b281f2e7a890b800f39284ec2c50687eeb5bae37",
    "decoders/l1000/model.safetensors": "994b4c6140f1e324636dfee0023c3025ae4508652c7a858e4791df81cf0e8043",
    "decoders/sciplex/model.safetensors": "ee744bc76720881152a96589cf89534bb09563c1ce48a9dc6b66e046dbf50397",
    "decoders/tahoe/model.safetensors": "69715e94f9bb6b8f730ead78c64cd1236086784f7f8572ce6aa0fa6e0f6754a0",
}

SMOKE_DRUGS = [
    "fulvestrant",
    "alpelisib",
    "everolimus",
    "entinostat",
    "trametinib",
    "vorinostat",
    "lapatinib",
    "tanespimycin",
    "neratinib",
    "doxorubicin",
]

SAFETY_CONTROLS = [
    "doxorubicin",
    "epirubicin",
    "sunitinib",
    "sorafenib",
    "fulvestrant",
    "alpelisib",
    "entinostat",
    "trametinib",
    "lapatinib",
    "tanespimycin",
]

# Tracked genes for compact JSONL summary (ERBB axis + 7 cardiomyocyte toxicity modules)
TRACKED_GENES = [
    "ERBB2", "EGFR", "ERBB3", "ERBB4", "NRG1", "ESR1", "PGR",
    "NPPA", "NPPB", "MYH7", "MYH6",
    "TNNT2", "TNNI3", "TTN", "ACTN2", "MYBPC3",
    "PPARGC1A", "CPT1B", "SLC2A4",
    "GDF15", "HSPA1A", "HSP90AA1",
    "CDKN1A", "BAX", "BBC3", "CASP3", "FAS", "MDM2",
    "DDIT3", "ATF3", "ATF4", "HSPA5",
]


# --------------------------------------------------------------------------- pure CPU helpers (unit-tested)
def deterministic_seed_u32(*parts: Any) -> int:
    """Deterministic cross-process 32-bit seed via SHA-256 (never uses salted Python hash())."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def format_small_molecule_perturbation(drug_name: str, smiles: str, concentration_um: float = 10.0) -> str:
    """Format drug perturbation strictly per google/cellgemma-e4b Best Practices."""
    conc_str = f"{concentration_um:g} uM"
    return f"Drug name: {drug_name.strip()}\nDrug SMILES: {smiles.strip()}\nConcentration: {conc_str}"


def build_prompt(
    perturbation_text: str,
    source_top1000: list[str],
    mean_global_top1000: list[str],
) -> str:
    """Build exact CellGemma Stage 1 prompt body in required section order."""
    src_str = " ".join(g.upper() for g in source_top1000[:1000])
    mg_str = " ".join(g.upper() for g in mean_global_top1000[:1000])
    return (
        f"{PREAMBLE}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {src_str}\n\n"
        f"Mean Global prediction: {mg_str}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    """Wrap prompt in exact Gemma 4 non-conversational turn format (tokenize with add_special_tokens=False)."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def build_generate_kwargs(
    eos_token_id: int,
    eot_token_id: int | None,
    pad_token_id: int | None,
    temperature: float = 0.7,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Build exact Hugging Face model.generate() kwargs matching google/cellgemma-e4b README.md.

    - eos_token_id is [eos_id, eot_id] where eot_id is tokenizer.convert_tokens_to_ids('<turn|>') (106).
    - pad_token_id is 0 (never eos_token_id).
    """
    eot = int(eot_token_id) if (eot_token_id is not None and int(eot_token_id) >= 0) else GEMMA4_EOT_FALLBACK_ID
    eos_list = [int(eos_token_id)]
    if eot not in eos_list:
        eos_list.append(eot)
    pad_id = int(pad_token_id) if (pad_token_id is not None and int(pad_token_id) >= 0) else GEMMA4_PAD_FALLBACK_ID
    return {
        "do_sample": True,
        "temperature": float(temperature),
        "max_new_tokens": int(max_new_tokens),
        "eos_token_id": eos_list,
        "pad_token_id": pad_id,
    }


def parse_stage1_residual(text: str, valid_genes: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Parse ranked +GENE (up) and -GENE (down) tokens preserving first-seen rank order."""
    up: list[str] = []
    down: list[str] = []
    seen_up: set[str] = set()
    seen_down: set[str] = set()
    for raw_tok in text.replace("\n", " ").split():
        tok = raw_tok.strip().strip(",.;:")
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            continue
        sign, gene = tok[0], tok[1:].upper()
        if valid_genes is not None and gene not in valid_genes:
            continue
        if sign == "+" and gene not in seen_up:
            seen_up.add(gene)
            up.append(gene)
        elif sign == "-" and gene not in seen_down:
            seen_down.add(gene)
            down.append(gene)
    return up, down


def filter_stage1_for_decoder(
    up_genes: list[str],
    down_genes: list[str],
    decoder_genes: set[str],
) -> tuple[list[str], list[str]]:
    """Filter Stage 1 ranked genes strictly to a decoder's gene universe BEFORE computing rank/len."""
    up_f = [g for g in up_genes if g in decoder_genes]
    down_f = [g for g in down_genes if g in decoder_genes]
    return up_f, down_f


def build_decoder_gene_features(
    up_genes: list[str],
    down_genes: list[str],
    decoder_genes: set[str],
    gene: str,
) -> list[float] | None:
    """Build exact 12-dim Stage 2 ExpressionDecoder feature vector for one gene after universe filtering."""
    up_f, down_f = filter_stage1_for_decoder(up_genes, down_genes, decoder_genes)
    g = gene.upper()
    is_up: float | None = None
    rank = 0
    if g in up_f:
        is_up = 1.0
        rank = up_f.index(g)
    elif g in down_f:
        is_up = 0.0
        rank = down_f.index(g)
    if is_up is None:
        return None
    task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
    return [is_up, float(rank), float(len(up_f)), float(len(down_f))] + task_oh


def signed_reciprocal_rank(up_genes: list[str], down_genes: list[str], gene: str, k0: float = 10.0) -> float:
    """Assay-portable Stage 1 score: +1/(rank+k0) if upregulated, -1/(rank+k0) if downregulated, 0 if absent."""
    g = gene.upper()
    if g in up_genes:
        return round(1.0 / (up_genes.index(g) + k0), 6)
    if g in down_genes:
        return round(-1.0 / (down_genes.index(g) + k0), 6)
    return 0.0


def extract_tracked_ranks(up_genes: list[str], down_genes: list[str]) -> dict[str, dict[str, Any]]:
    """Compact summary of tracked ERBB + cardiotoxicity panel genes from Stage 1 output."""
    up_pos = {g: i for i, g in enumerate(up_genes)}
    dn_pos = {g: i for i, g in enumerate(down_genes)}
    out: dict[str, dict[str, Any]] = {}
    for g in TRACKED_GENES:
        if g in up_pos:
            out[g] = {"dir": 1, "rank": up_pos[g], "srr": round(1.0 / (up_pos[g] + 10.0), 6)}
        elif g in dn_pos:
            out[g] = {"dir": -1, "rank": dn_pos[g], "srr": round(-1.0 / (dn_pos[g] + 10.0), 6)}
    return out


def collect_pinned_requirements() -> list[str]:
    """Collect exact installed name==version pins for provenance logging."""
    pkgs = ("torch", "transformers", "accelerate", "safetensors", "huggingface_hub", "numpy", "pandas", "rdkit")
    pins = []
    for pkg in pkgs:
        try:
            ver = importlib.metadata.version(pkg)
            pins.append(f"{pkg}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            continue
    return pins


def merge_stage_provenance(
    out_path: pathlib.Path,
    stage: str,
    stage_payload: dict[str, Any],
) -> dict[str, Any]:
    """Merge per-stage provenance into results/run_provenance.json without overwriting prior stages."""
    if out_path.exists():
        try:
            doc = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
    else:
        doc = {}
    if "stages" not in doc or not isinstance(doc["stages"], dict):
        doc = {
            "model_id": MODEL_ID,
            "revision": PINNED_REVISION,
            "license": "Apache-2.0",
            "honesty_label": "Computational prediction, not a lab result, and not for clinical use.",
            "stages": {},
        }
    doc["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc["stages"][stage] = stage_payload
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


# --------------------------------------------------------------------------- GPU engine (lazy torch import)
class CellGemmaEngine:
    """Loads google/cellgemma-e4b (BF16) and dataset-specific ExpressionDecoders."""

    def __init__(
        self,
        revision: str = PINNED_REVISION,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = 0.7,
    ):
        import safetensors.torch
        import torch
        from huggingface_hub import hf_hub_download
        from torch import nn
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.safetensors_torch = safetensors.torch
        self.hf_hub_download = hf_hub_download
        self.revision = revision
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)

        print(f"[CellGemma] Loading {MODEL_ID}@{revision[:12]} in bfloat16...")
        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
        # Left padding required for batched causal LM generation; pad_token_id must be 0 (never eos_token_id)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = GEMMA4_PAD_FALLBACK_ID
        self.eot_token_id = self.tokenizer.convert_tokens_to_ids(GEMMA4_EOT_TOKEN)
        self.gen_kwargs = build_generate_kwargs(
            eos_token_id=self.tokenizer.eos_token_id,
            eot_token_id=self.eot_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            temperature=self.temperature,
            max_new_tokens=self.max_new_tokens,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=revision,
            device_map="auto",
            dtype=torch.bfloat16,
        ).eval()
        print(
            f"[CellGemma] Loaded in {time.time() - t0:.1f}s on {self.device_summary()} "
            f"| eos_token_id={self.gen_kwargs['eos_token_id']} pad_token_id={self.gen_kwargs['pad_token_id']} "
            f"max_new_tokens={self.max_new_tokens}"
        )

        class ExpressionDecoder(nn.Module):
            """Verbatim Stage 2 MLP decoder from google/cellgemma-e4b README.md."""

            def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
                super().__init__()
                self.input_dim = input_dim
                self.max_exp_arg = max_exp_arg
                self.bn0 = nn.BatchNorm1d(input_dim + 1)
                layers: list[nn.Module] = [self.bn0]
                d = input_dim + 1
                for h in hidden_dims:
                    layers += [nn.Linear(d, h), nn.ReLU()]
                    d = h
                self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

            def forward(self, features, control_expression):
                eps = 1e-6
                ctrl = control_expression.view(-1, 1)
                x = self.mlp(torch.cat([features, ctrl], dim=1))
                ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
                exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
                neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
                return torch.where(x > 0, x, neg_delta) + eps

        self._ExpressionDecoder = ExpressionDecoder
        self._decoders: dict[str, tuple[Any, dict[str, float], set[str]]] = {}

    def device_summary(self) -> str:
        if self.torch.cuda.is_available():
            name = self.torch.cuda.get_device_name(0)
            mem_gb = self.torch.cuda.get_device_properties(0).total_memory / 1e9
            return f"{name} ({mem_gb:.1f} GB VRAM)"
        return "CPU"

    def load_decoder(self, name: str) -> tuple[Any, dict[str, float], set[str]]:
        if name not in self._decoders:
            cfg_p = self.hf_hub_download(MODEL_ID, f"decoders/{name}/config.json", revision=self.revision)
            wt_p = self.hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors", revision=self.revision)
            md_p = self.hf_hub_download(MODEL_ID, f"decoders/{name}/mean_delta_global.json", revision=self.revision)
            cfg = json.loads(pathlib.Path(cfg_p).read_text(encoding="utf-8"))
            dec = self._ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
            dec.load_state_dict(self.safetensors_torch.load_file(wt_p))
            dec.eval()
            md = {k.upper(): float(v) for k, v in json.loads(pathlib.Path(md_p).read_text(encoding="utf-8")).items()}
            self._decoders[name] = (dec, md, set(md.keys()))
        return self._decoders[name]

    def generate_stage1_batch(self, prompts: list[str], seed: int) -> list[tuple[str, int, bool]]:
        """Left-padded batched generation returning [(stripped_text, n_gen_tokens, hit_max_new_tokens), ...]."""
        torch = self.torch
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        wrapped = [wrap_gemma4_turn(p) for p in prompts]
        inputs = self.tokenizer(
            wrapped,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(self.model.device)
        prompt_len = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, **self.gen_kwargs)

        eos_set = set(self.gen_kwargs["eos_token_id"])
        pad_id = int(self.gen_kwargs["pad_token_id"])
        results: list[tuple[str, int, bool]] = []
        for b in range(len(prompts)):
            gen_seq = out_ids[b, prompt_len:].tolist()
            # Count tokens up to (and excluding) first EOS/EOT or trailing pad
            ended_with_eos = False
            trimmed: list[int] = []
            for tid in gen_seq:
                if tid in eos_set:
                    ended_with_eos = True
                    break
                if tid == pad_id:
                    break
                trimmed.append(tid)
            n_gen = len(trimmed)
            hit_max = (not ended_with_eos) and (len(gen_seq) >= self.max_new_tokens)
            text = self.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
            results.append((text, n_gen, hit_max))
        return results

    def decode_stage2_gene(
        self,
        decoder_name: str,
        up_genes: list[str],
        down_genes: list[str],
        gene: str,
        ctrl_val: float,
    ) -> float:
        """Compute Stage 2 continuous LFC for one gene after filtering tokens strictly to decoder universe."""
        dec, md, valid_genes = self.load_decoder(decoder_name)
        g = gene.upper()
        mean_d = float(md.get(g, 0.0))
        baseline_val = max(0.0, float(ctrl_val) + mean_d)
        feat = build_decoder_gene_features(up_genes, down_genes, valid_genes, g)
        if feat is None:
            return round(baseline_val - float(ctrl_val), 6)
        with self.torch.no_grad():
            delta = dec(
                self.torch.tensor([feat], dtype=self.torch.float32),
                self.torch.tensor([baseline_val], dtype=self.torch.float32),
            )
        pred_expr = baseline_val + float(delta.cpu().numpy().flatten()[0])
        return round(pred_expr - float(ctrl_val), 6)

    def record_stage_provenance(
        self,
        out_path: pathlib.Path,
        stage: str,
        decoders_used: list[str],
        seeds_used: list[int],
        batch_size: int,
        output_files: list[str],
    ) -> dict[str, Any]:
        weights_list = [
            {"path": p, "sha256": PINNED_WEIGHT_SHA256[p]}
            for p in (
                "model-00001-of-00003.safetensors",
                "model-00002-of-00003.safetensors",
                "model-00003-of-00003.safetensors",
            )
        ]
        for d in sorted(set(decoders_used)):
            dp = f"decoders/{d}/model.safetensors"
            if dp in PINNED_WEIGHT_SHA256:
                weights_list.append({"path": dp, "sha256": PINNED_WEIGHT_SHA256[dp]})

        stage_payload = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "command": " ".join(sys.argv),
            "decoders_used": sorted(set(decoders_used)),
            "weights": weights_list,
            "sampling": {
                "do_sample": True,
                "temperature": self.temperature,
                "max_new_tokens": self.max_new_tokens,
                "eos_token_id": self.gen_kwargs["eos_token_id"],
                "pad_token_id": self.gen_kwargs["pad_token_id"],
                "batch_size": int(batch_size),
                "seed": int(seeds_used[0]) if seeds_used else DEFAULT_SEED,
                "seeds": sorted(set(int(s) for s in seeds_used)),
            },
            "environment": {
                "python_version": platform.python_version(),
                "requirements": ", ".join(collect_pinned_requirements()),
                "hardware": self.device_summary(),
                "dtype": "bfloat16",
            },
            "output_files": output_files,
        }
        return merge_stage_provenance(out_path, stage, stage_payload)


# --------------------------------------------------------------------------- Checkpoint helpers
def load_completed_keys(jsonl_path: pathlib.Path) -> set[tuple[str, str, int]]:
    done: set[tuple[str, str, int]] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add((str(rec["drug_key"]), str(rec["tissue_key"]), int(rec["seed"])))
            except Exception:
                continue
    return done


def run_batch(
    engine: CellGemmaEngine | None,
    jobs: list[dict[str, Any]],
    baselines: dict[str, Any],
    out_path: pathlib.Path,
    raw_tokens_path: pathlib.Path | None = None,
    checkpoint_every: int = 25,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dry_run: bool = False,
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_tokens_path is None:
        raw_tokens_path = out_path.with_name(out_path.stem + "_raw_tokens.jsonl.gz")
    raw_tokens_path.parent.mkdir(parents=True, exist_ok=True)

    completed = load_completed_keys(out_path)
    pending = [j for j in jobs if (j["drug_key"], j["tissue_key"], int(j["seed"])) not in completed]
    print(
        f"[run] {out_path.name}: total={len(jobs)}, already_done={len(completed)}, "
        f"pending={len(pending)}, batch_size={batch_size}"
    )
    if not pending:
        return 0

    buf: list[dict[str, Any]] = []
    raw_buf: list[dict[str, Any]] = []
    t_start = time.time()
    n_written = 0

    def flush_buf() -> None:
        nonlocal n_written
        if not buf:
            return
        with out_path.open("a", encoding="utf-8") as fh:
            for item in buf:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        with gzip.open(raw_tokens_path, "at", encoding="utf-8") as gfh:
            for ritem in raw_buf:
                gfh.write(json.dumps(ritem, ensure_ascii=False) + "\n")
        n_written += len(buf)
        buf.clear()
        raw_buf.clear()

    # Group contiguous micro-batches sharing the same seed so torch.manual_seed(seed) is exact
    bs = max(1, int(batch_size))
    idx = 0
    processed = 0
    while idx < len(pending):
        cur_seed = int(pending[idx]["seed"])
        micro: list[dict[str, Any]] = []
        while idx < len(pending) and len(micro) < bs and int(pending[idx]["seed"]) == cur_seed:
            micro.append(pending[idx])
            idx += 1

        prompts = []
        profs = []
        for job in micro:
            prof = baselines[job["tissue_key"]]
            profs.append(prof)
            pert_txt = format_small_molecule_perturbation(
                job["drug_name"], job["smiles"], float(job.get("concentration_um", 10.0))
            )
            prompts.append(build_prompt(pert_txt, prof["source_top1000"], prof["mean_global_top1000"]))

        t0 = time.time()
        if dry_run or engine is None:
            gen_outputs: list[tuple[str, int, bool]] = []
            for job in micro:
                rng = np.random.default_rng(deterministic_seed_u32(job["drug_key"], job["tissue_key"], job["seed"]))
                if rng.random() > 0.5:
                    gen_text = "+ERBB2 +ERBB3 -MYC +EGFR"
                else:
                    gen_text = "-ERBB2 +HSPA1A -ESR1"
                gen_outputs.append((gen_text, len(gen_text.split()) * 2, False))
        else:
            gen_outputs = engine.generate_stage1_batch(prompts, seed=cur_seed)
        dt_per_item = round((time.time() - t0) / max(len(micro), 1), 3)

        for job, prof, (gen_text, n_gen_tok, hit_max) in zip(micro, profs, gen_outputs):
            up, down = parse_stage1_residual(gen_text)
            stage2_lfc = None
            if job.get("use_stage2", False):
                if dry_run or engine is None:
                    rng = np.random.default_rng(deterministic_seed_u32("lfc", job["drug_key"], job["seed"]))
                    stage2_lfc = round(float(rng.normal(0.0, 0.25)), 5)
                else:
                    dec_name = str(job.get("decoder_name") or prof["decoder_reference"])
                    ctrl_erbb2 = float(prof.get("erbb2_ctrl_log1p") or 0.0)
                    stage2_lfc = engine.decode_stage2_gene(dec_name, up, down, "ERBB2", ctrl_erbb2)

            rec = {
                "drug_key": job["drug_key"],
                "drug_name": job["drug_name"],
                "inchikey": job.get("inchikey", ""),
                "smiles": job["smiles"],
                "concentration_um": float(job.get("concentration_um", 10.0)),
                "tissue_key": job["tissue_key"],
                "decoder_name": job.get("decoder_name") or prof["decoder_reference"],
                "seed": int(job["seed"]),
                "n_up_genes": len(up),
                "n_down_genes": len(down),
                "n_generated_tokens": int(n_gen_tok),
                "hit_max_new_tokens": bool(hit_max),
                "erbb2_srr": signed_reciprocal_rank(up, down, "ERBB2"),
                "erbb2_stage2_lfc": stage2_lfc,
                "tracked_genes": extract_tracked_ranks(up, down),
                "top25_up": up[:25],
                "top25_down": down[:25],
                "elapsed_sec": dt_per_item,
                "dry_run": bool(dry_run),
            }
            buf.append(rec)
            raw_buf.append({
                "drug_key": job["drug_key"],
                "drug_name": job["drug_name"],
                "tissue_key": job["tissue_key"],
                "seed": int(job["seed"]),
                "n_generated_tokens": int(n_gen_tok),
                "hit_max_new_tokens": bool(hit_max),
                "raw_text": gen_text,
            })
            processed += 1

        if len(buf) >= checkpoint_every or processed == len(pending):
            last_rec = buf[-1]
            flush_buf()
            rate = processed / max(time.time() - t_start, 1e-6)
            eta_min = (len(pending) - processed) / max(rate, 1e-6) / 60.0
            print(
                f"  [checkpoint {processed}/{len(pending)}] {last_rec['drug_name']} ({last_rec['tissue_key']}) "
                f"erbb2_srr={last_rec['erbb2_srr']:+.4f} lfc={last_rec['erbb2_stage2_lfc']} "
                f"toks={last_rec['n_generated_tokens']} hit_max={last_rec['hit_max_new_tokens']} "
                f"({dt_per_item:.2f}s/item, ETA {eta_min:.1f}m)",
                flush=True,
            )
    return n_written


# --------------------------------------------------------------------------- Stage builders
def build_smoke_jobs(hub_df: pd.DataFrame) -> list[dict[str, Any]]:
    by_low = hub_df.set_index(hub_df["pert_iname"].str.lower())
    jobs = []
    for name in SMOKE_DRUGS:
        if name not in by_low.index:
            continue
        r = by_low.loc[name]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        jobs.append({
            "drug_key": r["inchikey"] or r["pert_iname"],
            "drug_name": r["pert_iname"],
            "inchikey": r["inchikey"],
            "smiles": r["canonical_smiles"],
            "concentration_um": 10.0,
            "tissue_key": "mcf7_l1000_proxy",
            "decoder_name": "l1000",
            "use_stage2": True,
            "seed": DEFAULT_SEED,
        })
    return jobs


def build_benchmark_jobs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    l1000_eval = pd.read_csv(DATA_DIR / "l1000_eval_panel.csv", dtype=str).fillna("")
    l1000_jobs = []
    for _, r in l1000_eval.iterrows():
        if not r["parent_smiles"]:
            continue
        l1000_jobs.append({
            "drug_key": r["inchikey"] or r["pert_iname"],
            "drug_name": r["pert_iname"],
            "inchikey": r["inchikey"],
            "smiles": r["parent_smiles"],
            "concentration_um": 10.0,
            "tissue_key": "mcf7_l1000_proxy",
            "decoder_name": "l1000",
            "use_stage2": True,
            "seed": DEFAULT_SEED,
        })

    sciplex_jobs: list[dict[str, Any]] = []
    sp_path = DATA_DIR / "sciplex_mcf7_erbb2.csv"
    if sp_path.exists():
        sp_df = pd.read_csv(sp_path, dtype=str).fillna("")
        sp_10 = sp_df[(sp_df["dose_nM"] == "10000") & (sp_df["parent_smiles"].str.len() > 2)].drop_duplicates("inchikey")
        for _, r in sp_10.iterrows():
            sciplex_jobs.append({
                "drug_key": r["inchikey"] or r["product_name"],
                "drug_name": r["product_name"],
                "inchikey": r["inchikey"],
                "smiles": r["parent_smiles"],
                "concentration_um": 10.0,
                "tissue_key": "mcf7_sciplex_vehicle",
                "decoder_name": "sciplex",
                "use_stage2": True,
                "seed": DEFAULT_SEED,
            })
    return l1000_jobs, sciplex_jobs


def build_screen_jobs(hub_df: pd.DataFrame, max_drugs: int | None = None) -> list[dict[str, Any]]:
    df = hub_df.copy()
    df["is_launched"] = df["clinical_phase"].str.contains("Launched", na=False).astype(int)
    df["sci_ok"] = df["sci_check_pass"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    df = df[df["sci_ok"] == 1].sort_values(["is_launched", "pert_iname"], ascending=[False, True]).reset_index(drop=True)
    if max_drugs is not None and max_drugs > 0:
        df = df.head(max_drugs)
    jobs = []
    for _, r in df.iterrows():
        jobs.append({
            "drug_key": r["inchikey"] or r["pert_iname"],
            "drug_name": r["pert_iname"],
            "inchikey": r["inchikey"],
            "smiles": r["canonical_smiles"],
            "concentration_um": 10.0,
            "tissue_key": "mcf7_tahoe_proxy",
            "decoder_name": "tahoe",
            "use_stage2": False,
            "seed": DEFAULT_SEED,
        })
    return jobs


def build_safety_jobs(hub_df: pd.DataFrame, top_k: int = 60) -> list[dict[str, Any]]:
    screen_path = RESULTS_DIR / "screen_mcf7_raw.jsonl"
    assert screen_path.exists(), f"Run --stage screen first ({screen_path} not found)!"
    recs = [json.loads(l) for l in screen_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    df_s = pd.DataFrame(recs)
    top_hits = df_s.sort_values("erbb2_srr", ascending=False).drop_duplicates("drug_key").head(top_k)

    selected: dict[str, dict[str, str]] = {}
    for _, r in top_hits.iterrows():
        selected[r["drug_key"]] = {
            "drug_key": r["drug_key"],
            "drug_name": r["drug_name"],
            "inchikey": r.get("inchikey", ""),
            "smiles": r["smiles"],
        }

    by_low = hub_df.set_index(hub_df["pert_iname"].str.lower())
    for cname in SAFETY_CONTROLS:
        if cname in by_low.index:
            r = by_low.loc[cname]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            dk = r["inchikey"] or r["pert_iname"]
            selected.setdefault(dk, {
                "drug_key": dk,
                "drug_name": r["pert_iname"],
                "inchikey": r["inchikey"],
                "smiles": r["canonical_smiles"],
            })

    tissues = ["mcf7_tahoe_proxy", "cardiomyocyte_healthy", "lung_at1_healthy", "lung_at2_healthy"]
    # Order by seed outer loop so micro-batches share the same seed cleanly
    jobs = []
    for sd in SAFETY_SEEDS:
        for tk in tissues:
            for item in selected.values():
                jobs.append({
                    **item,
                    "concentration_um": 10.0,
                    "tissue_key": tk,
                    "decoder_name": "tahoe",
                    "use_stage2": False,
                    "seed": sd,
                })
    return jobs


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Qualia Pro GPU runner for HLTH-20515 CellGemma screening")
    ap.add_argument("--stage", required=True, choices=["smoke", "benchmark", "screen", "safety"])
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-drugs", type=int, default=None, help="Optional cap for screen/benchmark stage")
    ap.add_argument("--top-k-safety", type=int, default=60, help="Top ERBB2-boosting hits forwarded to CM+Lung safety screen")
    ap.add_argument("--dry-run", action="store_true", help="CPU mock mode for verifier testing (no GPU/weights loaded)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    baselines = json.loads((DATA_DIR / "baselines_tissues.json").read_text(encoding="utf-8"))
    hub_df = pd.read_csv(DATA_DIR / "repurposing_hub_candidates.csv", dtype=str).fillna("")

    engine = None if args.dry_run else CellGemmaEngine(
        revision=PINNED_REVISION,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    prov_path = RESULTS_DIR / "run_provenance.json"
    if args.stage == "smoke":
        jobs = build_smoke_jobs(hub_df)
        out_p = RESULTS_DIR / "smoke_mcf7.jsonl"
        raw_p = RESULTS_DIR / "smoke_raw_tokens.jsonl.gz"
        run_batch(engine, jobs, baselines, out_p, raw_p, checkpoint_every=5, batch_size=args.batch_size, dry_run=args.dry_run)
        if engine:
            engine.record_stage_provenance(prov_path, "smoke", ["l1000"], [DEFAULT_SEED], args.batch_size, [out_p.name, raw_p.name])
    elif args.stage == "benchmark":
        l1000_jobs, sciplex_jobs = build_benchmark_jobs()
        if args.max_drugs:
            l1000_jobs = l1000_jobs[: args.max_drugs]
            sciplex_jobs = sciplex_jobs[: args.max_drugs]
        actual_decoders: list[str] = []
        outputs: list[str] = []
        if l1000_jobs:
            out_l = RESULTS_DIR / "benchmark_l1000_mcf7.jsonl"
            raw_l = RESULTS_DIR / "benchmark_raw_tokens.jsonl.gz"
            run_batch(engine, l1000_jobs, baselines, out_l, raw_l, args.checkpoint_every, args.batch_size, args.dry_run)
            actual_decoders.append("l1000")
            outputs.extend([out_l.name, raw_l.name])
        if sciplex_jobs:
            out_s = RESULTS_DIR / "benchmark_sciplex_mcf7.jsonl"
            raw_s = RESULTS_DIR / "benchmark_sciplex_raw_tokens.jsonl.gz"
            run_batch(engine, sciplex_jobs, baselines, out_s, raw_s, args.checkpoint_every, args.batch_size, args.dry_run)
            actual_decoders.append("sciplex")
            outputs.extend([out_s.name, raw_s.name])
        if engine:
            engine.record_stage_provenance(prov_path, "benchmark", actual_decoders, [DEFAULT_SEED], args.batch_size, outputs)
    elif args.stage == "screen":
        jobs = build_screen_jobs(hub_df, max_drugs=args.max_drugs)
        out_p = RESULTS_DIR / "screen_mcf7_raw.jsonl"
        raw_p = RESULTS_DIR / "screen_raw_tokens.jsonl.gz"
        run_batch(engine, jobs, baselines, out_p, raw_p, args.checkpoint_every, args.batch_size, args.dry_run)
        if engine:
            engine.record_stage_provenance(prov_path, "screen", ["tahoe"], [DEFAULT_SEED], args.batch_size, [out_p.name, raw_p.name])
    elif args.stage == "safety":
        jobs = build_safety_jobs(hub_df, top_k=args.top_k_safety)
        out_p = RESULTS_DIR / "safety_screen_raw.jsonl"
        raw_p = RESULTS_DIR / "safety_raw_tokens.jsonl.gz"
        run_batch(engine, jobs, baselines, out_p, raw_p, args.checkpoint_every, args.batch_size, args.dry_run)
        if engine:
            engine.record_stage_provenance(prov_path, "safety", ["tahoe"], list(SAFETY_SEEDS), args.batch_size, [out_p.name, raw_p.name])

    print(f"[DONE] Stage '{args.stage}' completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
