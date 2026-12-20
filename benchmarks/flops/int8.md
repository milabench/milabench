## Overview

**Benchmark:** int8
**dtype:** `torch.int8`
**Matrix size:** 8192 x 8192
**Kernel:** `torch._int_mm` (int8 inputs, int32 output)

### Config (config/synthetic.yaml)

```yaml
int8:
  inherits: _flops
  argv:
    --number: 30
    --repeat: 90
    --m: 8192
    --n: 8192
    --dtype: int8
```

### Notes

- The rate is in Tops (integer operations), logged with the same `Tflops` unit as the other dtypes.
- Output is int32, so like fp4 the output of a product is not the input of the next one:
  both products reuse the same inputs. The operation count is the same as the other dtypes.
- `m` must be greater than 16 and `n` a multiple of 8.
- PyTorch has no int4 GEMM (only weight-only int4 kernels that compute in bf16), so there is no int4 variant.

### Run standalone

```bash
python main.py --number 30 --repeat 90 --m 8192 --n 8192 --dtype int8
```
