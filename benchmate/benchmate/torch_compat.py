"""Patches that keep torchcompat importable on newer torch releases.

torch 2.15 removed ``torch.xpu.amp`` (use ``torch.amp`` with ``device_type="xpu"``); torchcompat 1.1.4's XPU plugin
still reads ``torch.xpu.amp.GradScaler`` at import, so ``import torchcompat.core`` fails on an XPU machine. Call
``patch()`` before importing torchcompat: it puts back a ``torch.xpu.amp`` made of ``torch.amp``'s equivalents.
"""

import functools
import types


def patch():
    try:
        import torch
    except ImportError:
        return
    xpu = getattr(torch, "xpu", None)
    if xpu is None or hasattr(xpu, "amp"):
        return
    amp = types.ModuleType("torch.xpu.amp")
    amp.autocast = functools.partial(torch.autocast, "xpu")
    if hasattr(torch.amp, "GradScaler"):
        amp.GradScaler = functools.partial(torch.amp.GradScaler, "xpu")
    xpu.amp = amp
