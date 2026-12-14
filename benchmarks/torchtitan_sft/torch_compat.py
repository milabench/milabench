"""PyTorch / voir shims for the TorchTitan SFT benchmark."""

from __future__ import annotations

import os
import sys


def ensure_voir_pipe_compat() -> None:
    """Avoid hung torchrun teardown when voir logger close hits broken pipes."""
    try:
        from voir.overseer import JsonlFileLogger
    except ImportError:
        return

    if getattr(JsonlFileLogger.close, "_milabench_compat", False):
        return

    _orig_close = JsonlFileLogger.close

    def close(self):
        try:
            _orig_close(self)
        except OSError as exc:
            if getattr(exc, "errno", None) not in (22, 32):
                raise

    close._milabench_compat = True  # type: ignore[attr-defined]
    JsonlFileLogger.close = close


def _ensure_nccl_init_env() -> None:
    """Defaults for long meta-device parallelize on multi-rank jobs."""
    os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
    os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "14400")


def ensure_public_functional_collectives() -> None:
    """Expose ``torch.distributed.functional_collectives`` on torch < 2.17.

    TorchTitan main imports the public name, added after torch 2.15 (Qwen4's
    row-sharded PLE embedding: ``all_to_all_single``, ``wait_tensor``). torch
    2.15 has the same functions under the private name; 2.17 adds a
    keyword-only ``config`` argument that TorchTitan does not pass.
    """
    name = "torch.distributed.functional_collectives"
    if name in sys.modules:
        return
    try:
        import torch.distributed.functional_collectives  # noqa: F401

        return
    except ImportError:
        pass
    import torch.distributed as dist
    import torch.distributed._functional_collectives as private

    sys.modules[name] = private
    dist.functional_collectives = private


def ensure_torchtitan_torch_compat() -> None:
    """Apply the shims; call before torchtitan is imported."""
    _ensure_nccl_init_env()
    ensure_voir_pipe_compat()
    ensure_public_functional_collectives()
