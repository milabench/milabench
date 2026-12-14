# vLLM

Client-server LLM inference benchmark using the vLLM serving engine. Launches a
`vllm serve` process, then hammers it with concurrent requests using vLLM's
built-in benchmarking client (`vllm bench serve`).

## Variants (`config/inference.yaml`)

| Name | Model | Dataset | Architecture |
|------|-------|---------|-------------|
| `vllm-dense-physics-gpus` | Mistral-Small-3.1-24B-Instruct | GPQA Diamond (physics/reasoning) | Dense transformer |
| `vllm-moe-code-gpus` | Llama-4-Scout-17B-16E | edit_10k_char (code editing) | Mixture-of-Experts |

Both use all available GPUs via `--tensor-parallel-size "{gpu_count}"`.

## Offline mode (`offline: true`, `offline.py`)

Entries with `offline: true` (`offline-qwen38-27b-{bf16,fp8,fp4}-gpus`,
`offline-qwen4-35b-a3b-*`) run vLLM's engine in-process instead of a server:
`offline.py` gets the entry's plain `argv` (the `server` / `client` sections are
not used). Same checkpoints and request shape as the matching `serving-*`
entries (random token prompts, 1024 tokens in, 128 out, EOS ignored), but all
`--num-prompts` requests go to `LLM.generate` at once: no HTTP, no streaming,
no concurrency cap. One rate per pass: total tokens (prompt + generated) per
second, as the serving benchmarks. `--model-rocm` overrides `--model` on ROCm
(fp4: NVFP4 on CUDA, MXFP4 on ROCm). Meant to be compared with the serving
entries to pick the default.

## What it measures

Multi-GPU inference serving throughput: request throughput, time-to-first-token
(TTFT), inter-token latency (ITL), end-to-end latency, and tokens/sec per
request. Reports both aggregate and per-request metrics.

## Key dependencies

vllm (0.18.1), flashinfer-python, flashinfer-cubin, flashinfer-jit-cache, torch,
transformers, datasets

## Notes

- Server and client args are split by `--` delimiter in argv.
- Metric collection monkey-patches `vllm.benchmarks.serve.calculate_metrics`.
- Server is monitored in a background thread; benchmark aborts if server crashes.
- `--request-rate inf` means max-throughput mode (no pacing between requests).
- Dense variant uses Mistral tokenizer mode (`--tokenizer-mode mistral`).
- `config/vllm.yaml` adds concurrency sweep variants for both dense and MoE.
