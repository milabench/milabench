"""Build the scaling profile of an unknown GPU: the lower bound of the GPUs we measured."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from argklass.command import Command
from argklass.arguments import argument


class EnvelopeScaling(Command):
    """Build config/scaling/default.yaml from the per-GPU scaling profiles (lower bound of all).

    The sizer uses it for a GPU without its own config/scaling/<GPU>.yaml: the batch size is
    never above the one any measured GPU would pick for the same capacity.

        milabench tools envelope-scaling config/scaling/B200.yaml config/scaling/MI355X.yaml \\
            --output config/scaling/default.yaml
    """

    name = "envelope-scaling"

    # fmt: off
    @dataclass
    class Arguments:
        """Build the scaling profile of an unknown GPU (lower bound of the measured GPUs)."""
        files             : list[str] = argument(nargs="+")  # Per-GPU scaling profiles (the file name is the GPU)
        output            : str   = "config/scaling/default.yaml"  # Output path
        single_gpu_margin : float = 1.25        # Memory per sample margin when only one GPU type was measured
        overhead          : str   = "10%"       # Context / library memory: share of the capacity
        overhead_min      : str   = "4096 MiB"  # ... at least this much
        cap_factor        : float = 2.0         # Batch size cap: this x the largest batch size measured
        capacity          : list[str] = argument(nargs="*", default=None)  # GPU=GiB of the inputs not in the built-in table, e.g. B300=270
    # fmt: on

    @staticmethod
    def execute(args):
        from ...sizer import build_envelope_scaling, write_envelope_scaling

        missing = [f for f in args.files if not Path(f).is_file()]
        if missing:
            raise SystemExit("envelope-scaling: file(s) not found: " + ", ".join(missing))
        if any(Path(f).resolve() == Path(args.output).resolve() for f in args.files):
            raise SystemExit("envelope-scaling: the output cannot be one of the inputs")

        capacities = {}
        for item in args.capacity or []:
            gpu, sep, gib = item.partition("=")
            if not sep:
                raise SystemExit(f"envelope-scaling: --capacity {item}: expected GPU=GiB")
            capacities[gpu] = float(gib)

        profile, report = build_envelope_scaling(
            args.files,
            single_gpu_margin=args.single_gpu_margin,
            overhead=args.overhead,
            overhead_min=args.overhead_min,
            cap_factor=args.cap_factor,
            capacities=capacities,
        )
        write_envelope_scaling(profile, args.output, files=args.files, report=report)

        benches = [k for k in profile if k != "version"]
        print(f"Wrote {len(benches)} benchmark envelopes to {args.output}")
        uncovered = sorted({b for b, _, _ in report})
        if uncovered:
            print(f"Not covered ({len(uncovered)}, keep their default batch size): {', '.join(uncovered)}")
        return 0


COMMANDS = EnvelopeScaling
