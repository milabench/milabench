#!/usr/bin/env python
"""Offline LLM generation throughput: vLLM's engine in-process, no server.

The offline counterpart of the ``serving-*`` benchmarks (config/inference.yaml),
run by the vLLM pack for entries with ``offline: true`` (benchfile.py): the
same model checkpoints and the same request shape as their client (random token
prompts of ``--input-len`` tokens, ``--output-len`` generated tokens, EOS
ignored), with no HTTP, no tokenization and no streaming.

Steady-state continuous batching at a fixed batch size: ``--batch-size``
requests are kept in flight (vLLM ``max_num_seqs``), a finished request is
replaced at once by a new one (fresh random prompt), and the engine is stepped
directly. The first batch is staggered (output lengths spread over
1..``--output-len``) so requests finish and start a few per step instead of in
synchronized waves: every engine step does about the same work (decode of the
whole batch plus the prefill of the replacements).

Observations: one rate per ``--steps-per-observation`` engine steps (default
``--output-len``), total
tokens (prompt + generated) per second, the same definition as the serving
benchmarks' rate. ``--warmup`` observations (ramp-up, compilation, the
staggered start) are not reported, then ``--observations`` are.
Prompt tokens count when their request emits its first token.

Window length: once the replacements' prefill fits in a step, a request slot
repeats every ``--output-len`` steps, and the slots' phases stay as the initial
prefill burst left them. A window that is a multiple of ``--output-len`` holds
every phase equally; any other length aliases that pattern (simulated: 9.7%
coefficient of variation with 64-step windows, 0 with 128, at 128 output
tokens).

Preemptions (KV cache too small for the batch, which silently lowers the
throughput) are counted over the measured window and reported; any is a warning.

Checkpoints: ``--model`` (CUDA), ``--model-rocm`` (ROCm, defaults to
``--model``): the FP4 entries use NVFP4 on CUDA and MXFP4 on ROCm.
"""

from __future__ import annotations

import argparse
import random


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
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="requests in flight (vLLM max_num_seqs)",
    )
    parser.add_argument(
        "--max-num-batched-tokens", type=int, default=16384,
        help="tokens per engine step (vLLM's default depends on the GPU: pinned)",
    )
    parser.add_argument(
        "--steps-per-observation", type=int, default=None,
        help="engine steps per rate (default --output-len; keep it a multiple of it)",
    )
    parser.add_argument("--warmup", type=int, default=5, help="observations not measured")
    parser.add_argument("--observations", type=int, default=40, help="measured observations")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prepare", action="store_true")
    args, _ = parser.parse_known_args(argv)
    if args.steps_per_observation is None:
        args.steps_per_observation = args.output_len
    return args


def select_model(args) -> str:
    import torch

    if torch.version.hip and args.model_rocm:
        return args.model_rocm
    return args.model


class Requests:
    """Keeps ``batch_size`` requests in the engine, fresh random token prompts."""

    def __init__(self, engine, tokenizer, args):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        self.engine = engine
        self.args = args
        self.rng = random.Random(args.seed)
        special = set(tokenizer.all_special_ids or [])
        # random token ids, as vLLM's random dataset (no shared prefix: no prefix-cache hits)
        self.vocab = [i for i in range(tokenizer.vocab_size) if i not in special]
        self.count = 0
        self.started = set()

        def params(n):
            return SamplingParams(
                max_tokens=n, min_tokens=n, ignore_eos=True, temperature=0.0,
                output_kind=RequestOutputKind.DELTA,
            )

        self.params = params
        self.full = params(args.output_len)

    def add(self, output_len=None):
        prompt = {"prompt_token_ids": self.rng.choices(self.vocab, k=self.args.input_len)}
        params = self.full if output_len is None else self.params(output_len)
        self.engine.add_request(f"r{self.count}", prompt, params)
        self.count += 1

    def fill(self):
        # staggered start: uniform remaining lengths, so finishes spread over the steps
        b, n = self.args.batch_size, self.args.output_len
        for i in range(b):
            self.add(1 + (i * n) // b)

    def step(self) -> int:
        """One engine step; returns the tokens it produced (prompt tokens at the first output)."""
        tokens = 0
        for out in self.engine.step():
            if out.request_id not in self.started:
                self.started.add(out.request_id)
                tokens += len(out.prompt_token_ids or ())
            tokens += sum(len(c.token_ids) for c in out.outputs)
            if out.finished:
                self.started.discard(out.request_id)
                self.add()
        return tokens


def preemptions(llm) -> int:
    try:
        return int(sum(
            getattr(m, "value", 0) or 0
            for m in llm.get_metrics()
            if m.name == "vllm:num_preemptions"
        ))
    except Exception as exc:  # metrics are a diagnostic: never fail the run on them
        print(f"preemption count unavailable: {exc!r}", flush=True)
        return -1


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
    from vllm import LLM

    llm = LLM(
        model=model,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_expert_parallel=args.enable_expert_parallel,
        kv_cache_dtype=args.kv_cache_dtype,
        max_model_len=args.max_model_len,
        max_num_seqs=args.batch_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        seed=args.seed,
        # metrics snapshot (preemption counter)
        disable_log_stats=False,
    )
    requests = Requests(llm.llm_engine, llm.get_tokenizer(), args)
    if args.steps_per_observation % args.output_len:
        print(
            f"WARNING: --steps-per-observation {args.steps_per_observation} is not a multiple of "
            f"--output-len {args.output_len}: the rates will oscillate",
            flush=True,
        )

    observer = BenchObserver(
        accelerator.Event,
        earlystop=args.warmup + args.observations,
        # warm-up observations are not reported (this pack has no voirfile: voir's skip does not apply)
        warmup=args.warmup,
        raise_stop_program=False,
        # items are observation indices; the token count is given to step()
        batch_size_fn=lambda _: 0,
        stdout=True,
    )
    windows = observer.loader(range(args.warmup + args.observations), custom_step=True)

    requests.fill()
    measured_from = None
    with bench_monitor():
        for index in windows:
            if index == args.warmup:
                measured_from = preemptions(llm)
            tokens = 0
            for _ in range(args.steps_per_observation):
                tokens += requests.step()
            windows.step(tokens)

    if measured_from is not None and measured_from >= 0:
        count = preemptions(llm) - measured_from
        print(f"preemptions during the measured observations: {count}", flush=True)
        if count > 0:
            print(
                f"WARNING: the KV cache does not hold --batch-size {args.batch_size} requests "
                f"of {args.input_len}+{args.output_len} tokens: the rate is below the batch's",
                flush=True,
            )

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
