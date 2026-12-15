"""`milabench cherrybin prefetch` — download the selected benches' HF models, in parallel."""

from __future__ import annotations

import os
from dataclasses import dataclass

from argklass.arguments import argument, group
from argklass.command import Command

from milabench.common import CommonArguments, get_multipack

from .util import load_fingerprints, pack_fingerprint, uses_generated_dataset


def selected_models(mp, *, shared: str = "", only_stale: bool = False) -> dict[str, list[str]]:
    """repo -> benches of the selection that download it (``pack.hf_models()``).
    With ``only_stale``, skip the benches already in the archive ``shared`` with the same
    fingerprint (``cherrybin update --only-stale`` would not prepare them)."""
    recorded = load_fingerprints(shared) if (shared and only_stale) else {}
    models: dict[str, list[str]] = {}
    for pack in mp.packs.values():
        if uses_generated_dataset(pack):
            continue
        bench = pack.config["name"]
        if only_stale and recorded.get(bench) == pack_fingerprint(pack):
            continue
        for repo in pack.hf_models():
            models.setdefault(repo, []).append(bench)
    return models


def default_cache() -> str:
    return os.environ.get("MILABENCH_HF_PREFETCH", "")


class Prefetch(Command):
    """Download the Hugging Face models of the selected benches into a shared cache.

    Every distinct repo once, ``--jobs`` repos at a time, each with ``--workers``
    download connections. Runs outside of the environment lock of the prepare
    (only milabench is needed, no bench venv): ``cherrybin update --prefetch``
    then hardlinks the models into each bench's HF hub cache, so the prepares find
    their files there, and removes them from this cache once archived.

    A model that fails to download is reported and left to the bench's prepare.
    """

    name = "prefetch"

    # fmt: off
    @dataclass
    class Arguments:
        """Download the HF models of the selected benches, in parallel."""
        common    : CommonArguments = group(CommonArguments)
        cache     : str             = argument("--cache", default="")  # Prefetch cache (default: $MILABENCH_HF_PREFETCH)
        shared    : str             = argument("--shared", default="")  # cherrybin archive .db (with --only-stale)
        only_stale: bool            = False                 # Skip the benches already archived (same fingerprint)
        jobs      : int             = 4                     # Repos downloaded at the same time
        workers   : int             = 16                    # Download connections per repo
        list      : bool            = False                 # Print the repos and their benches, download nothing
    # fmt: on

    @staticmethod
    def execute(args):
        from .hfcache import download_all

        cache = args.cache or default_cache()
        if not cache and not args.list:
            print("error: --cache (or $MILABENCH_HF_PREFETCH) is required")
            return 1

        mp = get_multipack(args, run_name="cherrybin.prefetch.{time}")
        models = selected_models(mp, shared=args.shared, only_stale=args.only_stale)
        for repo, benches in sorted(models.items()):
            print(f"[prefetch] {repo}: {', '.join(benches)}")
        if args.list or not models:
            return 0

        token = os.environ.get("MILABENCH_HF_TOKEN") or os.environ.get("HF_TOKEN") or None
        failures = download_all(cache, sorted(models), jobs=args.jobs, workers=args.workers, token=token)
        # Not fatal: the prepares download what is missing
        if failures:
            print(f"[prefetch] {failures} model(s) not prefetched, their prepare will download them")
        return 0


COMMANDS = Prefetch
