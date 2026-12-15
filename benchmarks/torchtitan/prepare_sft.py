#!/usr/bin/env python
"""Download what a run reads: the model's bf16 weights and tokenizer, and the SFT chats.

Called by prepare.py (``milabench prepare``) when the bench argv has ``--recipe``;
only ``--recipe`` matters here. Needs internet access; the runs are offline.
"""

import argparse
import json
import os
import random

# make_env sets the runs offline; prepare is the step that downloads.
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["HF_DATASETS_OFFLINE"] = "0"

from options import HF_MODELS, hf_assets, sft_data_file  # noqa: E402

HF_PATTERNS = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "*.jinja",
    "*.safetensors",
    "model.safetensors.index.json",
    # Qwen4 ships a tiktoken tokenizer at the root and the HF `tokenizers`
    # version TorchTitan reads (tokenizer.json) only under tokenizer-compat/.
    "tokenizer-compat/*",
]

# Files of tokenizer-compat/ copied to the model's snapshot folder (TorchTitan
# reads the tokenizer from hf_assets_path, next to the weights).
COMPAT_DIR = "tokenizer-compat"

_WORDS = (
    "the model reads a long question about a training run and answers with a "
    "detailed explanation of throughput memory precision batches gradients "
    "optimizer steps tokens experts attention layers kernels and accelerators"
).split()

SAMPLES = 4000


def _token():
    return os.environ.get("MILABENCH_HF_TOKEN") or os.environ.get("HF_TOKEN")


def stage_sft_dataset() -> None:
    """Synthetic single-turn chats with a spread of lengths (about 150 to 2,000
    tokens each), so microbatches pack several documents of different sizes."""
    target = sft_data_file()
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    tmp = target.with_suffix(".tmp")
    with open(tmp, "w") as fp:
        for i in range(SAMPLES):
            question = " ".join(rng.choices(_WORDS, k=rng.randint(20, 200)))
            answer = " ".join(rng.choices(_WORDS, k=rng.randint(100, 1400)))
            fp.write(json.dumps({"question": f"{i}: {question}?", "answer": answer}) + "\n")
    tmp.rename(target)
    print(f"Staged SFT dataset -> {target}")


def download_model(recipe: str) -> None:
    from huggingface_hub import snapshot_download

    from pathlib import Path

    repo_id = HF_MODELS[recipe]
    # The HF hub cache ($HF_HUB_CACHE), not a local_dir: `milabench cherrybin
    # prefetch` puts the files there ahead of the prepare (shared by the benches
    # of the model), and the run reads the snapshot folder (options.hf_assets).
    dest = Path(snapshot_download(
        repo_id=repo_id,
        allow_patterns=HF_PATTERNS,
        token=_token(),
    ))
    use_compat_tokenizer(dest)
    assert dest == hf_assets(recipe), (dest, hf_assets(recipe))
    print(f"{repo_id} at {dest}")


def use_compat_tokenizer(dest) -> None:
    """When the repo has a tokenizer-compat/ (Qwen4: tiktoken at the root), put
    its files (tokenizer.json, its tokenizer_config.json, chat template) at the
    root, where TorchTitan's HuggingFaceTokenizer looks. Done after every
    download: snapshot_download may restore the root tokenizer_config.json."""
    import shutil

    compat = dest / COMPAT_DIR
    if not (compat / "tokenizer.json").exists():
        return
    for file in sorted(compat.iterdir()):
        if file.is_file():
            target = dest / file.name
            # In the hub cache the target is a symlink to a blob, which may be
            # hardlinked to the prefetch cache: replace the link, never write
            # through it.
            if target.is_symlink() or target.exists():
                target.unlink()
            shutil.copy2(file, target)
    print(f"tokenizer: {compat} -> {dest}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", default="qwen38_27b_sft")
    args, _ = parser.parse_known_args()
    if args.recipe not in HF_MODELS:
        raise SystemExit(f"unknown recipe {args.recipe!r}; one of {sorted(HF_MODELS)}")
    download_model(args.recipe)
    stage_sft_dataset()


if __name__ == "__main__":
    main()
