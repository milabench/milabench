## Overview

**Benchmark:** fp4
**dtype:** `torch.float4_e2m1fn_x2` (two values packed per byte)
**Matrix size:** 8192 x 8192
**Kernel:** `torch._scaled_mm` with block-wise scaling (scale=1.0)

### Config (config/synthetic.yaml)

```yaml
fp4:
  inherits: _flops
  argv:
    --number: 60
    --repeat: 90
    --m: 8192
    --n: 8192
    --dtype: fp4
```

### Notes

- NVIDIA runs NVFP4 (one fp8 e4m3 scale per 16 values) and requires Blackwell.
- AMD runs MXFP4 (one e8m0 scale per 32 values) and requires the MI350 series with ROCm 7.0+.
- Output is bf16: fp4 is an input-only format, so unlike the other dtypes the output of a
  product is not the input of the next one. The FLOP count is the same.
- Scale factors are fixed at 1.0 (no dynamic quantization overhead).
- `m` must be a multiple of 16 and `n` a multiple of 128.

### Run standalone

```bash
python main.py --number 60 --repeat 90 --m 8192 --n 8192 --dtype fp4
```
