#!/usr/bin/env python
"""Download what a run reads: the model's bf16 weights and tokenizer, and the SFT chats.

Called by prepare.py (``milabench prepare``) when the bench argv has ``--recipe``;
only ``--recipe`` matters here. Needs internet access; the runs are offline.
"""

import argparse
import json
import os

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

# Files of tokenizer-compat/ copied to the model folder (TorchTitan reads the
# tokenizer from hf_assets_path, next to the weights).
COMPAT_DIR = "tokenizer-compat"

# Real single-turn chats: the first user/assistant exchange of UltraChat 200k
# (MIT), read from the first parquet file of the split only (not streamed:
# the streaming reader aborts the interpreter at exit). Questions and answers run
# from a few dozen to a couple of thousand tokens, so microbatches pack several
# documents of different sizes.
SFT_DATASET = "HuggingFaceH4/ultrachat_200k"
SFT_SPLIT = "train_sft"
SAMPLES = 40_000  # ~16M tokens: about 250 steps of 8 GPUs x 2 x 4096 tokens


def _token():
    return os.environ.get("MILABENCH_HF_TOKEN") or os.environ.get("HF_TOKEN")


def _first_exchange(messages):
    """(question, answer) of the first user turn and the assistant reply after it."""
    for user, reply in zip(messages, messages[1:]):
        if user.get("role") == "user" and reply.get("role") == "assistant":
            q, a = (user.get("content") or "").strip(), (reply.get("content") or "").strip()
            return (q, a) if q and a else None
    return None


def stage_sft_dataset() -> None:
    """Write SAMPLES real chats as {"question", "answer"} lines (sft_data_file())."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    target = sft_data_file()
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in list_repo_files(SFT_DATASET, repo_type="dataset", token=_token())
                   if f.endswith(".parquet") and f"/{SFT_SPLIT}-" in f"/{f.rsplit('/', 1)[-1]}")
    if not files:
        raise SystemExit(f"{SFT_DATASET}: no parquet file for split {SFT_SPLIT}")
    local = hf_hub_download(SFT_DATASET, files[0], repo_type="dataset", token=_token())
    rows = pq.read_table(local, columns=["messages"]).to_pylist()
    tmp = target.with_suffix(".tmp")
    n = 0
    with open(tmp, "w") as fp:
        for row in rows:
            pair = _first_exchange(row["messages"])
            if pair is None:
                continue
            fp.write(json.dumps({"question": pair[0], "answer": pair[1]}) + "\n")
            n += 1
            if n == SAMPLES:
                break
    if n < SAMPLES:
        raise SystemExit(f"{SFT_DATASET}: only {n} usable chats, expected {SAMPLES}")
    tmp.rename(target)
    print(f"Staged SFT dataset ({SFT_DATASET}, {n} chats) -> {target}")


def download_model(recipe: str) -> None:
    from huggingface_hub import snapshot_download

    repo_id = HF_MODELS[recipe]
    dest = hf_assets(recipe)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        allow_patterns=HF_PATTERNS,
        token=_token(),
    )
    use_compat_tokenizer(dest)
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
            shutil.copy2(file, dest / file.name)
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
