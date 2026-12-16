# Synthetic FLOPS

Synthetic matrix-multiplication benchmark measuring raw compute throughput
in TFLOPS for various floating-point precisions.

## What it measures

Runs repeated `torch.mm` (`torch._scaled_mm` for fp8 and fp4, `torch._int_mm` for int8) on square matrices
and reports sustained TFLOPS. No model weights, no data loading - pure ALU
stress test.

## Variants

| Name | dtype | MM kernel | Notes |
|------|-------|-----------|-------|
| fp4  | float4_e2m1fn_x2 | `_scaled_mm` (block-wise) | NVFP4 on Blackwell, MXFP4 on MI350 series; bf16 output |
| int8 | int8 | `_int_mm` | int32 output, rate in Tops |
| fp8  | float8_e4m3fn | `_scaled_mm` (tensor-wise) | Requires SM90+ (Hopper) |
| fp16 | float16 | `torch.mm` | |
| bf16 | bfloat16 | `torch.mm` | |
| tf32 | float32 + TF32 | `torch.mm` | TF32 tensor cores enabled |
| fp32 | float32 | `torch.mm` | Full IEEE754 single precision |

## Key parameters

- `--m` / `--n`: matrix dimensions (default 8192x8192 for all variants)
- `--number`: inner-loop iterations per timing sample
- `--repeat`: number of timing samples

## Metric

`rate` in TFLOPS, computed as `N * (2*m*n*n + 2*m*n*n) / elapsed / 1e12`.
Each inner iteration performs two matmuls (dual-out ping-pong to avoid allocation;
fp4 and int8 cannot be an output type, so their two matmuls reuse the same inputs).
