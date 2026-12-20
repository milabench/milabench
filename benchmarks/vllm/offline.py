#!/usr/bin/env python
"""Offline LLM generation throughput: vLLM's engine in-process, no server.

The offline counterpart of the ``serving-*`` benchmarks (config/inference.yaml),
run by the vLLM pack for entries with ``offline: true`` (benchfile.py), fed the
way benchmarks/inference (llm-chat-completion) is: batches of prompts from a
Hugging Face dataset (``--dataset`` / ``--subset`` / ``--split``, text in
``--field``), one ``LLM.generate`` call per batch of ``--batch-size`` prompts.

Observations: one rate per batch, total tokens (prompt + generated) per second,
the same definition as the serving benchmarks' rate and the chat benchmark's.
``--warmup`` batches (compilation, CUDA graphs, autotuning) are not reported,
then ``--observations`` are. The batch's time includes its tail, when fewer
than ``--batch-size`` requests are left in the engine.

Generation: greedy, ``--output-len`` tokens per prompt with EOS ignored, so
every precision generates the same number of tokens. The dataset is shorter
than the run and repeats: prefix caching is off, else a repeated prompt would
skip its prefill.

Checkpoints: ``--model`` (CUDA), ``--model-rocm`` (ROCm, defaults to
``--model``): the FP4 entries use NVFP4 on CUDA and MXFP4 on ROCm.
"""

from __future__ import annotations

import argparse


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-rocm", default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument("--kv-cache-dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--dataset", default="hendrydong/gpqa_diamond")
    parser.add_argument("--subset", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--field", default="problem", help="dataset column holding the prompt")
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="prompts per generate call (and vLLM max_num_seqs)",
    )
    parser.add_argument(
        "--max-num-batched-tokens", type=int, default=16384,
        help="tokens per engine step (vLLM's default depends on the GPU: pinned)",
    )
    parser.add_argument("--warmup", type=int, default=5, help="batches not measured")
    parser.add_argument("--observations", type=int, default=40, help="measured batches")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prepare", action="store_true")
    args, _ = parser.parse_known_args(argv)
    return args


def select_model(args) -> str:
    import torch

    if torch.version.hip and args.model_rocm:
        return args.model_rocm
    return args.model


def load_prompts(args) -> list[str]:
    from datasets import load_dataset

    dataset = load_dataset(args.dataset, name=args.subset, split=args.split)
    prompts = [str(p) for p in dataset[args.field] if p]
    if not prompts:
        raise ValueError(f"{args.dataset}: no text in column {args.field!r}")
    return prompts


def batches(prompts: list[str], batch_size: int, count: int):
    """``count`` batches of ``batch_size`` prompts, cycling through the dataset."""
    n = len(prompts)
    for b in range(count):
        start = b * batch_size
        yield [prompts[(start + i) % n] for i in range(batch_size)]


def generated_tokens(outputs) -> int:
    """Prompt + generated tokens of one generate call."""
    return sum(
        len(out.prompt_token_ids or ()) + sum(len(c.token_ids) for c in out.outputs)
        for out in outputs
    )


def main(argv=None):
    args = arguments(argv)
    model = select_model(args)

    if args.prepare:
        from benchmate.hugginface import download_hf_dataset, download_hf_model

        download_hf_dataset(args.dataset, args.split, name=args.subset)
        download_hf_model(model)
        return 0

    import os
    import tempfile

    # CUDA is initialized in this process before the engine starts (torchcompat, the
    # monitor): its engine core must be spawned, not forked. vLLM 0.32 switches by
    # itself, the 0.36 nightly (install_group vllm-dev) forks and the child fails with
    # "Cannot re-initialize CUDA in forked subprocess".
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # trust_remote_code: transformers copies the checkpoint's code (Qwen4's tokenizer)
    # into HF_MODULES_CACHE. The per_gpu plan runs 8 of these at once on one node,
    # rewriting the same files: a process then imports a half-written module
    # (no attribute 'Qwen4Tokenizer'). One folder per process.
    os.environ.setdefault(
        "HF_MODULES_CACHE", os.path.join(tempfile.gettempdir(), f"hf_modules.{os.getpid()}")
    )

    import torchcompat.core as accelerator
    from benchmate.monitor import bench_monitor
    from benchmate.observer import BenchObserver
    from vllm import LLM, SamplingParams

    prompts = load_prompts(args)
    total = args.warmup + args.observations

    llm = LLM(
        model=model,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_expert_parallel=args.enable_expert_parallel,
        kv_cache_dtype=args.kv_cache_dtype,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        # the dataset repeats: a cached prefix would skip the prefill of a repeated prompt
        enable_prefix_caching=False,
        trust_remote_code=True,
        seed=args.seed,
    )
    params = SamplingParams(
        max_tokens=args.output_len, min_tokens=args.output_len, ignore_eos=True,
        temperature=0.0,
    )

    observer = BenchObserver(
        accelerator.Event,
        earlystop=total,
        # warm-up batches are not reported (this pack has no voirfile: voir's skip does not apply)
        warmup=args.warmup,
        raise_stop_program=False,
        # items are prompt batches; the token count is given to step()
        batch_size_fn=lambda _: 0,
        stdout=True,
    )
    # a list (has a len), as the range the timed iterator usually wraps
    work = list(batches(prompts, args.batch_size, total))
    loader = observer.loader(work, custom_step=True)

    with bench_monitor():
        for batch in loader:
            outputs = llm.generate(batch, params, use_tqdm=False)
            loader.step(generated_tokens(outputs))

    # Stop the engine processes now, while stdout is open: left to vLLM's exit-time
    # finalizer, its shutdown logs to a closed stream, and the tracebacks that prints
    # mark the bench as failed although every observation is in.
    shutdown(llm)
    return 0


def shutdown(llm):
    import gc

    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception as exc:  # the finalizer still runs at exit
        print(f"engine shutdown: {exc!r}", flush=True)
    del llm
    gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
