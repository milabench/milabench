"""cherrybin prefetch cache: linking a prefetched model into a bench, releasing it."""

import os
from pathlib import Path

from milabench.cli.cherrybin import hfcache


def _fake_repo(cache: Path, repo: str, *, shared_store: bool, payload: bytes = b"weights"):
    """A hub cache entry like huggingface_hub writes it: refs/main, snapshots/<rev>/
    links to blobs/; with ``shared_store`` (huggingface_hub >= 2.7) the blobs are
    themselves links to the hub-level store hub/blobs/<xx>/<sha>."""
    root = cache / "hub" / hfcache.repo_folder(repo)
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("abc123")
    (root / "blobs").mkdir()
    snap = root / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    for name, data in (("config.json", b"{}"), ("model.safetensors", payload)):
        blob = root / "blobs" / f"sha-{name}"
        if shared_store:
            store = cache / "hub" / "blobs" / "ab" / f"{repo.replace('/', '-')}-{name}"
            store.parent.mkdir(parents=True, exist_ok=True)
            store.write_bytes(data)
            os.symlink(os.path.relpath(store, blob.parent), blob)
        else:
            blob.write_bytes(data)
        os.symlink(f"../../blobs/{blob.name}", snap / name)
    return root


def _check_bench(hub: Path, repo: str):
    snap = hub / hfcache.repo_folder(repo) / "snapshots" / "abc123"
    assert (snap / "model.safetensors").read_bytes()
    assert not [p for p in hub.rglob("*") if p.is_symlink() and not p.exists()]
    # the bench's blobs stand alone: regular files (hardlinks), not links out of the repo
    for blob in (hub / hfcache.repo_folder(repo) / "blobs").iterdir():
        assert blob.is_file() and not blob.is_symlink()


def test_seed_and_release_per_repo_blobs(tmp_path):
    cache, hub = tmp_path / "prefetch", tmp_path / "bench" / "hub"
    _fake_repo(cache, "org/model", shared_store=False)

    assert hfcache.seed_hub(cache, ["org/model", "org/absent"], hub) == ["org/model"]
    _check_bench(hub, "org/model")
    blob = hub / hfcache.repo_folder("org/model") / "blobs" / "sha-model.safetensors"
    assert os.stat(blob).st_nlink == 2  # hardlinked, not copied

    hfcache.release(cache, ["org/model"])
    assert not hfcache.repo_path(cache, "org/model").exists()
    _check_bench(hub, "org/model")


def test_seed_and_release_shared_blob_store(tmp_path):
    cache, hub = tmp_path / "prefetch", tmp_path / "bench" / "hub"
    _fake_repo(cache, "org/a", shared_store=True, payload=b"a")
    _fake_repo(cache, "org/b", shared_store=True, payload=b"b")

    hfcache.seed_hub(cache, ["org/a"], hub)
    _check_bench(hub, "org/a")

    hfcache.release(cache, ["org/a"])
    store = list((cache / "hub" / "blobs").rglob("org-a-*"))
    assert store == []  # a's blobs left the store
    # b is untouched and still complete
    b = hfcache.repo_path(cache, "org/b")
    assert not [p for p in b.rglob("*") if p.is_symlink() and not p.exists()]
    _check_bench(hub, "org/a")


def test_seed_keeps_existing_files(tmp_path):
    cache, hub = tmp_path / "prefetch", tmp_path / "bench" / "hub"
    _fake_repo(cache, "org/model", shared_store=False)
    hfcache.seed_hub(cache, ["org/model"], hub)
    # a second seed (retried prepare) adds nothing and does not fail
    assert hfcache._link_tree(hfcache.repo_path(cache, "org/model"), hub / hfcache.repo_folder("org/model")) == 0
