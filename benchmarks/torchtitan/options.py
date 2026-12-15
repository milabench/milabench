"""Run options of the SFT benchmark (one per ``main.py`` flag).

TorchTitan config functions take no arguments, so ``main.py`` passes the
options through the ``TT_SFT_OPTIONS`` environment variable (JSON), parsed
into :class:`Options` here. Kept free of torch/torchtitan imports.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from typing import Literal

OPTIONS_ENV = "TT_SFT_OPTIONS"

Precision = Literal["bf16", "mxfp8", "nvfp4"]


@dataclass(kw_only=True)
class Options:
    recipe: str = "qwen38_27b_sft"
    """Config function in ``recipes`` (``qwen38_27b_sft`` or ``qwen4_35b_a3b_sft``).
    Not ``--config``: voir takes that flag."""

    precision: Precision = "bf16"
    """GEMM precision of the decoder linears (and routed experts for MoE).
    ``bf16``: bf16 mixed precision (fp32 master weights). ``mxfp8`` / ``nvfp4``:
    TorchTitan's dynamic MXFP8 / NVFP4 training on top of it (SM100 only).
    Embeddings, LM head and linears whose dimensions the kernels reject stay bf16."""

    nvfp4_bf16_tail: float = 0.15
    """NVFP4: fraction of the last decoder layers kept in bf16 (TorchTitan's
    recommended recipe keeps about the final 15%)."""

    # Batch (per GPU, fixed across GPU counts)
    seq_len: int = 4096
    microbatch_sequences: int = 2
    grad_accum: int = 1
    max_documents: int = 64
    """Chat samples per microbatch (fixed packing capacity)."""

    # Parallelism / memory
    ep: int = 0
    """MoE expert-parallel degree; 0: every GPU of the run (FSDP x EP)."""
    ac: Literal["none", "full"] = "full"
    adam_moments: Literal["fp32", "bf16"] = "fp32"
    """AdamW moment dtype. bf16 saves 4 B/param (low-memory fallback)."""
    attn_backend: str = "varlen"
    """Dense model full-attention backend (``varlen`` or ``flex``)."""
    accelerator_graphs: bool = False

    # Distributed timeouts: init covers model init, checkpoint load and the first step.
    init_timeout_seconds: int = 1800
    train_timeout_seconds: int = 300

    log_freq: int = 10
    wandb: bool = False
    dump_folder: str = "./outputs"
    seed: int = 1234

    @classmethod
    def from_env(cls) -> "Options":
        values = json.loads(os.environ.get(OPTIONS_ENV, "{}"))
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown {OPTIONS_ENV} keys: {sorted(unknown)}")
        return cls(**values)

    @property
    def tokens_per_microbatch(self) -> int:
        return self.microbatch_sequences * self.seq_len


def data_dir():
    from pathlib import Path

    return Path(os.environ["MILABENCH_DIR_DATA"])


# recipe -> Hugging Face repo of the bf16 weights the SFT starts from
HF_MODELS = {
    "qwen38_27b_sft": "Qwen/Qwen3.8-27B",
    "qwen4_35b_a3b_sft": "Qwen/Qwen4-35B-A3B",
}


def hf_hub_cache():
    """The HF hub cache of the bench (``$HF_HUB_CACHE``, set by milabench: ``{data}/hub``)."""
    from pathlib import Path

    hub = os.environ.get("HF_HUB_CACHE")
    return Path(hub) if hub else data_dir() / "hub"


def hf_assets(recipe: str):
    """Snapshot folder of the model in the HF hub cache, written by prepare_sft.py
    (``hub/models--<org>--<name>/snapshots/<revision>``): weights, config, tokenizer."""
    repo = hf_hub_cache() / ("models--" + HF_MODELS[recipe].replace("/", "--"))
    revision = (repo / "refs" / "main").read_text().strip()
    return repo / "snapshots" / revision


def sft_data_file():
    return data_dir() / "sft_precision" / "data.jsonl"
