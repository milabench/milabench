#!/usr/bin/env python
"""Offline LLM generation throughput: vLLM's engine in-process, no server.

The offline counterpart of the ``serving-*`` benchmarks (config/inference.yaml),
run by the vLLM pack for entries with ``offline: true`` (benchfile.py):
the same model checkpoints and the same request shape as their client (random
token prompts of ``--input-len`` tokens, ``--output-len`` generated tokens,
EOS ignored), but every request is handed to ``LLM.generate`` at once, so the
engine batches as much as its KV cache allows. No HTTP, no tokenization, no
streaming: the full throughput of the engine.

One pass generates ``--num-prompts`` requests. Rate (one per pass): total
tokens (prompt + generated) per second, the same definition as the serving
benchmarks' rate. The first ``--warmup`` passes are not measured (voir skip).

Checkpoints: ``--model`` (CUDA), ``--model-rocm`` (ROCm, defaults to
``--model``): the FP4 entries use NVFP4 on CUDA and MXFP4 on ROCm.
"""

from __future__ import annotations

import argparse
import os


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-rocm", default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--num-prompts", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prepare", action="store_true")
    args, _ = parser.parse_known_args(argv)
    return args


def select_model(args) -> str:
    import torch

    if torch.version.hip and args.model_rocm:
        return args.model_rocm
    return args.model


def random_prompts(tokenizer, n: int, length: int, seed: int):
    """Random token ids (as vLLM's random dataset), fixed by ``seed``."""
    import random

    rng = random.Random(seed)
    special = set(tokenizer.all_special_ids or [])
    vocab = [i for i in range(tokenizer.vocab_size) if i not in special]
    return [{"prompt_token_ids": rng.choices(vocab, k=length)} for _ in range(n)]


def main(argv=None):
    args = arguments(argv)
    model = select_model(args)

    if args.prepare:
        from benchmate.hugginface import download_hf_model

        download_hf_model(model)
        return 0

    import torchcompat.core as accelerator
    from benchmate.monitor import bench_monitor
    from benchmate.observer import BenchObserver
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_expert_parallel=args.enable_expert_parallel,
        kv_cache_dtype=args.kv_cache_dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        seed=args.seed,
    )
    prompts = random_prompts(
        llm.get_tokenizer(), args.num_prompts, args.input_len, args.seed
    )
    sampling = SamplingParams(
        max_tokens=args.output_len, min_tokens=args.output_len, ignore_eos=True, temperature=0.0
    )

    observer = BenchObserver(
        accelerator.Event,
        earlystop=args.warmup + args.passes,
        raise_stop_program=False,
        # items are pass indices; the token count is given to step()
        batch_size_fn=lambda _: 0,
        stdout=True,
    )
    passes = observer.loader(range(args.warmup + args.passes), custom_step=True)

    with bench_monitor():
        for _ in passes:
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            tokens = sum(
                len(o.prompt_token_ids) + sum(len(c.token_ids) for c in o.outputs)
                for o in outputs
            )
            passes.step(tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
