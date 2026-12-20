"""TorchTitan SFT configs: native Qwen3.8-27B (dense) and Qwen4-35B-A3B (MoE).

One config function per model (``--recipe``); run options, including the
GEMM precision, come from :mod:`options` (``TT_SFT_OPTIONS``, set by main.py).

Both start from the released bf16 Hugging Face weights (staged by prepare.py)
and fine-tune on packed synthetic chats, with document masking. Training is
bf16 mixed precision (fp32 master weights and reductions). ``mxfp8`` and
``nvfp4`` swap the decoder linears (and the routed experts of the MoE) for
TorchTitan's dynamically quantized MXFP8 / NVFP4 modules; persistent weights,
optimizer state and collectives stay in high precision, as in TorchTitan.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    FirstFitPackingConfig,
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.text_datasets import ChatProcessor
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config import TrainingConfig
from torchtitan.config.configs import CommConfig, DebugConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    MXFP8GroupedLinearTransform,
    MXFP8LinearTransform,
    NVFP4GroupedLinearTransform,
    NVFP4LinearTransform,
    apply_transforms,
)
from torchtitan.config.transform.quantization import _QUANTIZABLE_LINEAR_CLASSES
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common.attention import QKVLinear
from torchtitan.models.common.linear import Linear
from torchtitan.observability.metrics import MetricsProcessor, WandBLogger
from torchtitan.trainer import Trainer

import instrument
from options import Options, hf_assets, sft_data_file

# Local GEMM dimensions the quantized kernels accept (TorchTitan READMEs):
# MXFP8 scales blocks of 32, NVFP4 needs multiples of 128.
_BLOCK = {"mxfp8": 32, "nvfp4": 128}

_LAYER = re.compile(r"^layers\.(\d+)\.")


def _sft_messages(sample):
    return [
        {"role": "user", "content": sample["question"]},
        {"role": "assistant", "content": sample["answer"]},
    ]


def _not_none(sample) -> bool:
    return sample is not None


# Chat renderer per recipe (None: the tokenizer's chat template). Qwen3.8's template
# closes the generation prompt's "<think>\n" into "<think>\n\n</think>\n\n" in the
# full chat, and "\n\n" is one token: the prompt is not a token prefix of the
# chat, which ChatProcessor's template path requires. The renderer gives the
# assistant-turn mask directly. Qwen4's tokenizer-compat template passes the check.
def _renderer(recipe: str):
    if recipe.startswith("qwen38"):
        from renderers import Qwen38RendererConfig
        from torchtitan.components.renderer import from_renderers

        return from_renderers(Qwen38RendererConfig(enable_thinking=False))
    return None


def _sft_dataloader(opts: Options) -> GrainDataLoader.Config:
    return GrainDataLoader.Config(
        dataset=FirstFitPackingConfig(
            dataset=SingleDatasetConfig(
                source=HuggingFaceRandomAccessSource.Config(
                    path="json",
                    split="train",
                    load_dataset_kwargs={"data_files": str(sft_data_file())},
                ),
                processor=ChatProcessor.Config(
                    messages_fn=_sft_messages, renderer=_renderer(opts.recipe)
                ),
                post_filters=(_not_none,),
            ),
        ),
        seed=opts.seed,
        max_num_documents=opts.max_documents,
    )


def _quantized_linear_fqns(model, opts: Options) -> list[str]:
    """Decoder linears the selected precision converts.

    Embeddings and the LM head stay bf16; linears owned by a class the
    converters do not support, or with a dimension the kernels reject, stay
    bf16 too. NVFP4 also keeps the last ``nvfp4_bf16_tail`` of the layers in
    bf16 (TorchTitan's recommended NVFP4 recipe).
    """
    block = _BLOCK[opts.precision]
    n_layers = len(model.layers)
    last_quantized = n_layers
    if opts.precision == "nvfp4":
        last_quantized = n_layers - math.ceil(n_layers * opts.nvfp4_bf16_tail)
    fqns = []
    for fqn, config, parent, _attr in model.traverse(Linear.Config):
        match = _LAYER.match(fqn)
        if match is None or int(match.group(1)) >= last_quantized:
            continue
        if config._owner not in _QUANTIZABLE_LINEAR_CLASSES:
            continue
        if config.in_features % block or config.out_features % block:
            continue
        if isinstance(parent, QKVLinear.Config) and parent.head_dim % block:
            continue
        fqns.append(fqn)
    # The converters select by substring: no selected FQN may also name another linear.
    every = [fqn for fqn, *_ in model.traverse(Linear.Config)]
    for fqn in fqns:
        others = [o for o in every if fqn in o and o != fqn]
        if others:
            raise ValueError(f"{opts.precision}: selector {fqn!r} also matches {others}")
    return fqns


def _precision_transforms(model, opts: Options, *, moe: bool):
    if opts.precision == "bf16":
        return [], []
    fqns = _quantized_linear_fqns(model, opts)
    if not fqns:
        raise ValueError(f"{opts.precision}: no linear to convert")
    if opts.precision == "mxfp8":
        transforms = [MXFP8LinearTransform(fqns=fqns)]
        if moe:
            # sm_100's CuTeDSL quantize kernel needs token groups in multiples of
            # 128 (the default 32 asserts "M must be divisible by 128").
            transforms.append(MXFP8GroupedLinearTransform(pad_multiple=128))
    else:
        transforms = [NVFP4LinearTransform(fqns=fqns)]
        if moe:
            n_layers = len(model.layers)
            last = n_layers - math.ceil(n_layers * opts.nvfp4_bf16_tail)
            transforms.append(
                NVFP4GroupedLinearTransform(fqns=[f"layers.{i}." for i in range(last)])
            )
    return transforms, fqns


def _trainer_config(
    opts: Options,
    model,
    parallelism: ParallelismConfig,
    *,
    lr: float,
) -> Trainer.Config:
    assets = str(hf_assets(opts.recipe))
    loggers = [WandBLogger.Config()] if (
        opts.wandb or os.environ.get("BENCHMATE_WANDB") == "1"
    ) else []
    return Trainer.Config(
        model=model,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=model.vocab_size),
        ),
        hf_assets_path=assets,
        tokenizer=HuggingFaceTokenizer.Config(),
        dataloader=_sft_dataloader(opts),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*",
                        lr=lr,
                        moment_dtype=(
                            "bfloat16" if opts.adam_moments == "bf16" else "parameter"
                        ),
                    )
                ]
            ),
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=10),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=opts.tokens_per_microbatch,
            num_tokens_per_train_step=(
                -1
                if opts.grad_accum <= 1
                else opts.tokens_per_microbatch
                * opts.grad_accum
                * int(os.environ.get("WORLD_SIZE", "1"))
            ),
            # The voirfile stops the run (voir skip/stop); keep the schedule long.
            steps=1_000_000,
            disable_accelerator_graphs=not opts.accelerator_graphs,
        ),
        parallelism=parallelism,
        checkpointer=CheckpointManager.Config(
            initial_load_in_hf=True,
            initial_load_model_only=True,
            initial_load_path=assets,
            # Never saves: the run stops long before.
            interval=10**9,
        ),
        activation_remat=FullActivationRematConfig() if opts.ac == "full" else None,
        comm=CommConfig(
            init_timeout_seconds=opts.init_timeout_seconds,
            train_timeout_seconds=opts.train_timeout_seconds,
        ),
        debug=DebugConfig(seed=opts.seed),
        metrics=MetricsProcessor.Config(log_freq=opts.log_freq, loggers=loggers),
        dump_folder=opts.dump_folder,
    )


def _describe(opts: Options, model, *, name: str, hf_model: str, moe: bool, fqns, parallelism):
    instrument.RUN_DESCRIPTION = {
        **instrument.RUN_DESCRIPTION,
        "model": name,
        "flavor": "sft",
        "hf_model": hf_model,
        "moe": moe,
        "n_layers": len(model.layers),
        "n_layers_full": len(model.layers),
        "precision": opts.precision,
        "precision_detail": (
            "bf16 mixed precision (fp32 master weights and reductions)"
            if opts.precision == "bf16"
            else f"{opts.precision} decoder GEMMs ({len(fqns)} linears"
            + (", routed experts" if moe else "")
            + "), bf16 elsewhere; fp32 master weights"
        ),
        "quantized_linears": fqns,
        "activation_checkpointing": opts.ac,
        "adam_moments": opts.adam_moments,
        "seq_len": opts.seq_len,
        "microbatch_sequences_per_gpu": opts.microbatch_sequences,
        "grad_accum": opts.grad_accum,
        "expert_parallel": parallelism.expert_parallel_degree,
        "data": "synthetic chats (prepare.py), packed with document masking",
        "options": asdict(opts),
    }


def _finish(config: Trainer.Config, opts: Options, transforms, fqns):
    if not transforms:
        return config
    config = apply_transforms(config, transforms)
    converted = {
        fqn for fqn, cfg, *_ in config.model.traverse(Linear.Config)
        if type(cfg).__module__.startswith("torchtitan.quantization")
    }
    if converted != set(fqns):
        diff = sorted(set(fqns).symmetric_difference(converted))
        raise RuntimeError(f"{opts.precision}: converted linears differ from the selection: {diff[:5]}")
    return config


def qwen38_27b_sft() -> Trainer.Config:
    """Qwen3.8-27B (dense, text decoder only), FSDP over every GPU."""
    # Qwen3.8-27B is the Qwen3.5-27B architecture; the Qwen3.5 "27B" flavor is
    # its text-only decoder, and its adapter reads the multimodal checkpoint.
    from torchtitan.models.qwen3_5 import build_model_config

    opts = Options.from_env()
    parallelism = ParallelismConfig(data_parallel_shard_degree=-1)
    model = build_model_config(
        "27B", seq_len=opts.seq_len, attn_backend=opts.attn_backend, parallelism=parallelism
    )
    transforms, fqns = _precision_transforms(model, opts, moe=False)
    _describe(
        opts, model, name="Qwen3.8-27B", hf_model="Qwen/Qwen3.8-27B",
        moe=False, fqns=fqns, parallelism=parallelism,
    )
    config = _trainer_config(opts, model, parallelism, lr=1e-5)
    return _finish(config, opts, transforms, fqns)


def qwen4_35b_a3b_sft() -> Trainer.Config:
    """Qwen4-35B-A3B (MoE, 256 experts, top-8, text decoder only), FSDP x EP.

    Same model setup as TorchTitan's ``qwen4_35b_a3b`` recipe (QSA indexer
    loss), without its Dist-MoE runtime and DistMuon optimizer: the standard
    all-to-all dispatcher and AdamW, like the dense model.
    """
    from torchtitan.models.qwen3_8_flash_next.attention import QSAIndexerLoss
    from torchtitan.models.qwen4 import build_model_config

    opts = Options.from_env()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    ep = opts.ep or world
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=-1, expert_parallel_degree=ep
    )
    model = build_model_config(
        "35B-A3B",
        seq_len=opts.seq_len,
        parallelism=parallelism,
        indexer_loss=QSAIndexerLoss.Config(coeff=1.0, reduce_mesh="loss"),
    )
    transforms, fqns = _precision_transforms(model, opts, moe=True)
    _describe(
        opts, model, name="Qwen4-35B-A3B", hf_model="Qwen/Qwen4-35B-A3B",
        moe=True, fqns=fqns, parallelism=parallelism,
    )
    config = _trainer_config(opts, model, parallelism, lr=1e-5)
    return _finish(config, opts, transforms, fqns)
