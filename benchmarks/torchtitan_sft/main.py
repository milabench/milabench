#!/usr/bin/env python
"""Entry point: milabench argv -> TorchTitan config options -> torchtitan.train.

Usage (one process per GPU, under torchrun/benchrun, instrumented by voirfile.py):

    main.py --recipe qwen38_27b_sft --precision mxfp8 --seq-len 4096 ...

Every ``Options`` field in ``options.py`` is a ``--kebab-case`` flag;
``--recipe`` names the config function in ``recipes``.
"""

import time

_PROCESS_START = time.time()

import argparse
import json
import os
import sys
import typing
from dataclasses import fields


def _parse_args(argv):
    from options import OPTIONS_ENV, Options

    hints = typing.get_type_hints(Options)
    parser = argparse.ArgumentParser(description=__doc__)
    for f in fields(Options):
        flag = "--" + f.name.replace("_", "-")
        hint = hints[f.name]
        args = typing.get_args(hint)
        if hint is bool:
            parser.add_argument(flag, type=lambda v: v.lower() in ("1", "true", "yes"))
        elif typing.get_origin(hint) is typing.Literal:
            parser.add_argument(flag, choices=args)
        else:
            # Optional[X] -> X
            base = next((a for a in args if a is not type(None)), hint)
            parser.add_argument(flag, type=base)
    ns = parser.parse_args(argv)
    options = {k: v for k, v in vars(ns).items() if v is not None}
    os.environ[OPTIONS_ENV] = json.dumps(options)
    return options


def main():
    import instrument

    instrument.PROCESS_START = _PROCESS_START
    options = _parse_args(sys.argv[1:])

    from torch_compat import ensure_torchtitan_torch_compat

    ensure_torchtitan_torch_compat()

    from torchtitan.train import main as torchtitan_main

    recipe = options.get("recipe", "qwen38_27b_sft")
    sys.argv = [sys.argv[0], "--module", "recipes", "--config", recipe]
    torchtitan_main()


if __name__ == "__main__":
    main()
