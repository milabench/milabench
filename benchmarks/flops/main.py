#!/usr/bin/env python

from argparse import ArgumentParser
import time

import torch
import torch.nn as nn
import torchcompat.core as accelerator

from benchmate.monitor import setupvoir

KILO = 1e3
MEGA = 1e6
GIGA = 1e9
TERA = 1e12
EXA = 1e18

def empty_cache():
    accelerator.empty_cache()


def synchronize():
    accelerator.synchronize()


def modelflops(
    model: torch.nn.Module, shape, repeat=10, dtype=torch.float32, unit=TERA
):
    # Not sure how much thop is correct in its computation
    # it says it return MAC but I feel its methods is wrong
    from thop import profile

    device = accelerator.fetch_device(0)

    # MAC: Multiply–accumulate operation
    batch = torch.randn(*shape, dtype=dtype, device=device)

    flops, _ = profile(model, inputs=(batch,))

    with torch.no_grad():
        # Prepare
        empty_cache()

        batch = batch.to(device)
        model = model.to(dtype=dtype, device=device)

        synchronize()

        # Start
        start = time.time()

        for i in range(repeat):
            _ = model(batch)

        synchronize()
        end = time.time()
        # --

    return (flops * repeat) / (end - start) / unit



def default_mm(x, a, out, device):
    return torch.mm(
        x,
        a,
        out=out,
    )


def mxfp_mm(x, a, out, device):
    # Works
    return torch._scaled_mm(
        x,
        a.t(),
        out=out,
        scale_a=torch.tensor(1.0, device=device),
        scale_b=torch.tensor(1.0, device=device)
    )

def mxfp_tensor_scaling_mm(x, a, out, device):
    #  For TensorWise scaling, a and b should be float8, scales should be float and singletons.
    return torch._scaled_mm(
        x,
        a.t(),
        # out=out,
        out_dtype=torch.bfloat16,
        scale_a=torch.tensor(1.0, device=device),
        scale_b=torch.tensor(1.0, device=device)
    )

def mxfp_rowwise_mm(x, a, out, device):
    # For RowWise scaling, a and b should be float8, 
    #   scales should be float, scale_a should be (8192, 1) and scale_b should be (1, 8192), and both should be contiguous.
    _, n = x.shape()

    return torch._scaled_mm(
        x,
        a.t(),
        # out=out,
        out_dtype=torch.bfloat16,
        scale_a=torch.ones((1, n), device=device),
        scale_b=torch.ones((n, 1), device=device)
    )

def feedback_step(m, n, dtype, mm, device):
    """Two (m x n) @ (n x n) products, the output of one is the input of the next"""
    a = torch.eye(n, dtype=torch.float32, device=device).to(dtype)
    x = torch.randn((m, n), dtype=torch.float32, device=device).to(dtype)
    y = torch.zeros_like(x)

    def step():
        # No allocation in main loop using dual-out strategy
        nonlocal x, y
        y = mm(x, a, out=y, device=device)
        x = mm(y, a, out=x, device=device)

    return step


def fp4_step(m, n, dtype, mm, device):
    """Two (m x n) @ (n x n) products with fp4 inputs and bf16 outputs.

    The tensor cores multiply the fp4 values directly, but fp4 is an input-only
    format: the GEMM cannot write fp4, so unlike the other dtypes the output is
    never fed back as input.

    * CUDA: NVFP4, one e4m3 scale per 16 values (Blackwell)
    * ROCm: MXFP4, one e8m0 scale per 32 values (MI350 series, ROCm >= 7.0)
    """
    if torch.version.hip:
        block, scale_dtype = 32, torch.float8_e8m0fnu
    else:
        block, scale_dtype = 16, torch.float8_e4m3fn

    # K has to be a multiple of 128 on ROCm, M & N multiples of 16
    assert m % 16 == 0 and n % 128 == 0, "fp4 requires m % 16 == 0 and n % 128 == 0"

    def fp4_randn(rows):
        # float4_e2m1fn_x2 packs 2 values per byte along the last dimension,
        # it has no inf/nan so any byte is a valid pair
        data = torch.randint(0, 256, (rows, n // 2), dtype=torch.uint8, device=device)
        return data.view(dtype)

    def unit_scales(rows):
        # rows are padded to 128, blocks to 4
        rows = -(-rows // 128) * 128
        blocks = -(-n // (block * 4)) * 4
        return torch.ones(rows * blocks, dtype=scale_dtype, device=device)

    x, a = fp4_randn(m), fp4_randn(n)
    scale_x, scale_a = unit_scales(m), unit_scales(n)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    def step():
        for _ in range(2):
            mm(x, a.t(), scale_a=scale_x, scale_b=scale_a, out_dtype=out.dtype, out=out)

    return step


def int8_step(m, n, dtype, mm, device):
    """Two (m x n) @ (n x n) products with int8 inputs and int32 outputs.

    Like fp4, the output (int32) cannot be the input of the next product,
    so both products reuse the same inputs.
    """
    # CUDA requires m > 16 and n a multiple of 8
    assert m > 16 and n % 8 == 0, "int8 requires m > 16 and n % 8 == 0"

    x = torch.randint(-128, 128, (m, n), dtype=dtype, device=device)
    a = torch.randint(-128, 128, (n, n), dtype=dtype, device=device)
    out = torch.empty((m, n), dtype=torch.int32, device=device)

    def step():
        for _ in range(2):
            mm(x, a, out=out)

    return step


def f(N, R=30, m=5000000, n=256, unit=TERA, dtype_mm=(torch.float32, default_mm, feedback_step), log=None):
    device = accelerator.fetch_device(0)

    empty_cache()
    dtype, mm, make_step = dtype_mm

    step = make_step(m, n, dtype, mm, device)

    F = N * (2 * m * n * n + 2 * m * n * n)

    for i in range(R):
        synchronize()
        ts = -time.time()

        for _ in range(N):
            step()
            accelerator.mark_step()

        synchronize()
        ts += time.time()

        if log is not None:
            log({"task": "train", "rate": F / ts / unit, "units": "Tflops", "time": time.time()})

    empty_cache()


def main():
    dtypes = {
        "bf16": (torch.bfloat16, default_mm, feedback_step),
        "fp16": (torch.float16, default_mm, feedback_step),
        "fp32": (torch.float32, default_mm, feedback_step),
        "fp8": (torch.float8_e4m3fn, mxfp_mm, feedback_step),
        "fp4": (torch.float4_e2m1fn_x2, torch._scaled_mm, fp4_step),
        # rate is in Tops for int8
        "int8": (torch.int8, torch._int_mm, int8_step),
    }

    parser = ArgumentParser()
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--number", type=int, default=100)
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--dtype", type=str, default="fp32", choices=dtypes.keys())
    parser.add_argument("--tf32", action="store_true", default=False)

    args = parser.parse_args()

    accelerator.set_enable_tf32(args.tf32)

    log, monitor = setupvoir(interval=0.1)

    f(args.number, args.repeat, args.m, args.n, TERA, dtypes[args.dtype], log)

    monitor.stop()


if __name__ == "__main__":
    main()
    print("done")
