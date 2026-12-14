# Inference (HF)

Multi-mode inference benchmark covering three HuggingFace modalities and an
offline vLLM throughput mode:

- **whisper** -- Speech-to-text using `openai/whisper-large-v3` on LibriSpeech
- **flux** -- Text-to-image generation using `black-forest-labs/FLUX.1-dev` (diffusers)
- **chat** -- LLM text generation using `meta-llama/Llama-3.1-8B-Instruct` on GPQA Diamond
- **throughput** -- offline LLM generation throughput with vLLM's engine, no server
  (`throughput.py`): the offline counterpart of the `serving-*` benchmarks

## What it measures

Single-GPU inference throughput under realistic workloads. Each mode exercises a
different HuggingFace pipeline and reports samples/sec (whisper), denoising
steps/sec (flux), or tokens/sec (chat).

## Config entries (`config/inference.yaml`)

| Name | Mode | Scheduling |
|------|------|-----------|
| `whisper-transcribe-single` | whisper | per_gpu |
| `txt-to-image-single` | flux | per_gpu |
| `llm-chat-completion` | chat | per_gpu (n=1) |
| `offline-qwen38-27b-{bf16,fp8,fp4}-gpus` | throughput | njobs (TP over all GPUs) |
| `offline-qwen4-35b-a3b-{bf16,fp8,fp4}-gpus` | throughput | per_gpu (off: no vLLM release has Qwen4-MoE) |

### throughput mode

Same checkpoints and request shape as the matching `serving-*` entries (random
token prompts, 1024 tokens in, 128 out, EOS ignored), but all `--num-prompts`
requests go to `LLM.generate` at once: no HTTP, no streaming, no concurrency
cap. One rate per pass: total tokens (prompt + generated) per second, as the
serving benchmarks. `--model-rocm` overrides `--model` on ROCm (fp4: NVFP4 on
CUDA, MXFP4 on ROCm). Meant to be compared with the serving entries to pick
the default.

## Key dependencies

torch, transformers, diffusers, datasets, accelerate, torchcodec, argklass, cantilever

## Notes

- No voirfile -- instrumentation is done inline via `benchmate.observer.BenchObserver`.
- Precision is bfloat16 in the HuggingFace modes; throughput mode runs the checkpoint as quantized (bf16, FP8, NVFP4 / MXFP4).
- Whisper uses a custom pipeline (not HF `pipeline()`) for tighter control.
- Flux measures per-denoising-step time via `callback_on_step_end`, not per-image time.
- Chat mode counts total tokens (input + output) per second using a `TokenizerWrapper`.
