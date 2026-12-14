# TorchTitan

Two kinds of runs share this pack (`main.py` dispatches on `--recipe`):

- **Native SFT across GEMM precisions** (`--recipe`, `recipes.py`): the
  `sft-*` entries of `config/training.yaml`, described below.
- **tt_configs recipes** (`--module tt_configs --config <name>`, `dev.yaml`,
  `config/experimental.yaml`): pretrain / SFT of Qwen3, Mistral, OLMo, Mixtral,
  OLMoE, Gemma4, DeepSeek-V2-Lite through TorchTitan's transformers backend.
  They were written for TorchTitan ecae62f and are not yet ported to main.

## SFT across precisions

Full fine-tuning throughput of two native TorchTitan models from their released
bf16 weights, with the GEMMs in bf16, MXFP8 or NVFP4:

| Entry (config/training.yaml) | Model | Precision |
|---|---|---|
| `sft-qwen38-27b-{bf16,mxfp8,nvfp4}-gpus` | Qwen3.8-27B (dense) | bf16 / MXFP8 / NVFP4 |
| `sft-qwen4-35b-a3b-{bf16,mxfp8,nvfp4}-gpus` | Qwen4-35B-A3B (MoE, 256 experts, top-8) | bf16 / MXFP8 / NVFP4 |

### What it measures

Global tokens/s (median of the per-step rates after `skip` warm-up steps), on
one node: FSDP over its GPUs (x EP for the MoE), full activation remat, AdamW,
2 x 4096 tokens per GPU per step of packed synthetic chats (document masking).

- **bf16**: bf16 mixed precision (fp32 master weights and reductions).
- **mxfp8**: TorchTitan's `MXFP8LinearTransform` on the decoder linears (and
  `MXFP8GroupedLinearTransform` on the routed experts); embeddings, LM head and
  linears whose dimensions are not multiples of 32 stay bf16.
- **nvfp4**: same with NVFP4 (multiples of 128), the last 15% of the layers kept
  in bf16 (TorchTitan's NVFP4 recipe). `recipes.py` selects the linears and
  checks the transform converted exactly those.

MXFP8 and NVFP4 training need SM100 (B200 class); on ROCm only the bf16 entries run.

### Files

- `recipes.py`: TorchTitan config functions (`--recipe`), precision transforms.
- `options.py`: run options (`main.py` flags, `TT_SFT_OPTIONS`).
- `main.py`, `voirfile.py`, `instrument.py`, `benchfile.py`: launcher and
  instrumentation, from the TorchTitan pre-training pack of the `amd_mi355`
  branch, ported to TorchTitan main (asynchronous metrics logging).
- `prepare_sft.py` (called by `prepare.py` for `--recipe`): downloads the bf16
  weights, writes the synthetic chats.
- `tt_configs/`, and the non-`--recipe` paths of `main.py`, `prepare.py`,
  `voirfile.py` and `torch_compat.py`: the dev.yaml recipes.
- `torch_compat.py`: shims, including `torch.distributed.functional_collectives`
  for torch < 2.17.

### Dependencies

TorchTitan main (9bf6c2f, 2026-12-14) on the suite's torch 2.15, in its own
install group (`torchtitan`, shared with dev.yaml). TorchTitan main tracks the torch nightly; on
2.15 the only import failure was Qwen4's use of the public
`functional_collectives` module, aliased by `torch_compat.py`. MXFP8 needs a
torchao nightly (pinned by date: `0.19.0.dev20261201`, the one TorchTitan's CI uses).

Checked on CPU: the six configs build through TorchTitan's config loader and the
trainer hooks install. Not yet run on a GPU.
