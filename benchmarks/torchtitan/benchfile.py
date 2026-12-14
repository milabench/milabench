"""TorchTitan milabench pack: torchrun/srun launcher for ``torchtitan.train``.

main.py runs either a native precision recipe (``--recipe``, recipes.py:
Qwen3.8-27B dense / Qwen4-35B-A3B MoE SFT, bf16 / MXFP8 / NVFP4) or a
tt_configs recipe (``--config``, dev.yaml); voirfile.py instruments both.
The launcher comes from the TorchTitan pack of the amd_mi355 branch.
"""

from __future__ import annotations

import os

from milabench.commands import (
    PackCommand,
    TorchrunAllGPU,
    TorchrunAllNodes,
    VoirCommand,
    max_node_count,
)
from milabench.commands.srun import (
    ForeachSrun,
    SrunCommand,
    TorchrunSrun,
    _node_hostlist_token,
)
from milabench.utils import select_nodes
from milabench.pack import Package


def default_cache_dir() -> str:
    import getpass

    return f"/tmp/{getpass.getuser()}/torchtitan_cache"


def _is_smoke(config) -> bool:
    return "smoke" in (config.get("tags") or []) or "smoke" in str(config.get("name", ""))


class TorchtitanRun(TorchrunAllGPU):
    """Always go through benchrun/torchrun, even on a single GPU.

    ``gpus_per_node`` (bench config) caps the processes per node; default: all
    GPUs. Smoke benches (``smoke`` in the name or tags) run one process.
    """

    def should_wrap(self):
        return True

    def _argv(self, **kwargs):
        argv = list(super()._argv(**kwargs))
        nproc = 1 if _is_smoke(self.pack.config) else self.pack.config.get("gpus_per_node")
        if nproc is None:
            return argv
        return [
            f"--nproc-per-node={nproc}" if str(a).startswith("--nproc-per-node=") else a
            for a in argv
        ]


class TorchtitanSrun(TorchrunSrun):
    """Main node locally; workers through one ``srun -w <selected nodes>``.

    Same as milabench's ``TorchrunSrun`` but always wrapped by torchrun.
    No ``WorkingDir`` wrapper: its ``env -`` clears the environment, which
    drops voir's ``DATA_FD`` and this pack's ``make_env`` variables.
    Workers get ``--node-rank`` from ``SLURM_NODEID`` (see benchrun).
    """

    def __init__(self, executor, *args, **kwargs) -> None:
        # Static rendezvous waits for every node: fail within a few minutes
        # if one never joins (torchrun default: 600 s). Configurable per
        # bench with `rdzv_timeout` (seconds).
        rdzv_timeout = int(executor.pack.config.get("rdzv_timeout", 300))
        base_exec = TorchrunAllNodes.make_base_executor(
            TorchtitanRun,
            executor,
            f"--rdzv-conf=timeout={rdzv_timeout}",
            *args,
            **kwargs,
        )
        ForeachSrun.__init__(self, base_exec)

    @property
    def executors(self):
        # Workers on exactly the selected nodes (``srun -w``), not on every
        # other node of the allocation (``srun -x main``): a run may use fewer
        # nodes than allocated (e.g. n3 inside a 4-node job, or a node subset
        # chosen for a topology test).
        config = self.executor.pack.config
        nodes = select_nodes(config["system"]["nodes"], max_node_count(config))
        if len(nodes) <= 1:
            return [self.single_node()]
        workers = ",".join(_node_hostlist_token(n) for n in nodes[1:])
        return [
            self.main_executor(),
            SrunCommand(self.worker_executor(), nodelist=workers),
        ]


class Torchtitan(Package):
    prepare_script = "prepare.py"
    main_script = "main.py"

    def make_env(self):
        env = super().make_env()
        code = str(self.dirs.code)
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = code if not prev else f"{code}{os.pathsep}{prev}"
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        env.setdefault("VOIR_PLAIN_SMUGGLE", "1")
        if max_node_count(self.config) <= 1:
            # Single node only: some dev hosts have no A/AAAA record for their
            # hostname and c10d getaddrinfo hangs. Loopback would break
            # cross-node Gloo/NCCL, so multi-node runs keep the real
            # interface (auto-detected, or set *_SOCKET_IFNAME explicitly).
            env.setdefault("MASTER_ADDR", "127.0.0.1")
            env.setdefault("GLOO_SOCKET_IFNAME", "lo")
            env.setdefault("NCCL_SOCKET_IFNAME", "lo")
        # CUDA device index = DCGM GPU index (per_rank.local_rank joins telemetry).
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        # Compile caches on node-local disk: home is read-only on some compute
        # nodes (Trillium), and the shared filesystem is slow for many ranks
        # writing small files. The path must not depend on the job: cache
        # entries store absolute paths, so a pre-warmed archive only works if
        # it is restored at the same location (not under $SLURM_TMPDIR).
        cache = os.environ.get("TORCHTITAN_CACHE_DIR") or default_cache_dir()
        env.setdefault("TRITON_CACHE_DIR", f"{cache}/triton")
        env.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{cache}/inductor")
        if _is_smoke(self.config):
            env["CUDA_VISIBLE_DEVICES"] = "0"
        # Compute nodes have no internet access.
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("HF_DATASETS_OFFLINE", "1")
        return env

    def build_run_plan(self):
        plan = VoirCommand(PackCommand(self, lazy=True))
        return TorchtitanSrun(plan).use_stdout()


__pack__ = Torchtitan
