"""Prefetch cache of Hugging Face models, shared by the prepares of a cluster.

``milabench cherrybin prefetch`` downloads the models of the selected benches
(``pack.hf_models()``) into ``<cache>/hub`` (the HF hub layout), several repos at
a time, each with many download workers. ``cherrybin update`` then hardlinks a
model into each bench's own HF hub cache (``data/<bench>/hub``) before its
prepare, which finds every file there and downloads nothing, and removes the
model from the prefetch cache once the benches using it are in the archive.

One lock file per repo (``<cache>/locks/<org>--<name>.lock``): a download holds
it, so two pipelines wanting the same model wait for each other instead of
downloading it twice; linking holds it too, and removing only happens when
nobody holds it.
"""

from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path


def repo_folder(repo: str) -> str:
    return "models--" + repo.replace("/", "--")


def repo_path(cache: str | os.PathLike, repo: str) -> Path:
    return Path(cache) / "hub" / repo_folder(repo)


@contextmanager
def repo_lock(cache: str | os.PathLike, repo: str, *, timeout: float = -1):
    """Exclusive lock of one repo of the cache (filelock: fcntl, works on lustre)."""
    from filelock import FileLock

    locks = Path(cache) / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(locks / (repo.replace("/", "--") + ".lock")), timeout=timeout)
    with lock:
        yield


def download(cache: str | os.PathLike, repo: str, *, workers: int = 16, token=None) -> Path:
    """Download the whole repo (what vllm needs; the other prepares take a subset)
    into ``<cache>/hub``. Already there: only checks it against the hub."""
    from huggingface_hub import snapshot_download

    with repo_lock(cache, repo):
        path = snapshot_download(
            repo_id=repo,
            cache_dir=str(Path(cache) / "hub"),
            max_workers=workers,
            token=token,
        )
    return Path(path)


def download_all(cache, repos: list[str], *, jobs: int = 4, workers: int = 16, token=None) -> int:
    """Download ``repos`` in parallel (``jobs`` repos at a time). Returns the number of failures."""
    # Before huggingface_hub is imported: xet downloads use more connections and memory
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ["HF_HUB_OFFLINE"] = "0"

    failures = 0
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(download, cache, repo, workers=workers, token=token): repo for repo in repos}
        for future in as_completed(futures):
            repo = futures[future]
            try:
                print(f"[prefetch] {repo} -> {future.result()}", flush=True)
            except Exception as err:  # the bench's prepare downloads it itself
                failures += 1
                print(f"[prefetch] {repo} failed: {type(err).__name__}: {err}", flush=True)
    return failures


def _hardlink(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:  # another filesystem
        shutil.copy2(source, target)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _link_tree(src: Path, dst: Path) -> int:
    """Hardlink the files of the repo folder ``src`` into ``dst``.

    Symlinks inside the repo (snapshots/ -> ../../blobs) are kept as symlinks.
    Symlinks leaving it (huggingface_hub >= 2.7 keeps blobs in a store shared by
    the repos, hub/blobs/<xx>/<sha256>) are replaced by a hardlink of their target:
    the bench's copy must stand alone (it is archived, the prefetch cache is
    removed). Existing files are kept. Returns the number of files added."""
    src = Path(src).resolve()
    count = 0
    for root, dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        # symlinks to folders are listed in dirs by os.walk (not followed)
        for name in list(dirs) + files:
            source = Path(root) / name
            target = target_dir / name
            if target.exists() or target.is_symlink():
                continue
            if source.is_symlink():
                resolved = source.resolve()
                if _inside(resolved, src):
                    os.symlink(os.readlink(source), target)
                elif resolved.is_file():
                    _hardlink(resolved, target)
                else:
                    continue  # dangling
                count += 1
            elif source.is_file():
                _hardlink(source, target)
                count += 1
    return count


def _outside_targets(repo_dir: Path) -> set[Path]:
    """Files a repo folder links to outside of itself (the shared blob store)."""
    repo_dir = repo_dir.resolve()
    targets = set()
    for root, dirs, files in os.walk(repo_dir):
        for name in list(dirs) + files:
            path = Path(root) / name
            if path.is_symlink():
                resolved = path.resolve()
                if not _inside(resolved, repo_dir):
                    targets.add(resolved)
    return targets


def seed_hub(cache, repos: list[str], hub: str | os.PathLike) -> list[str]:
    """Hardlink the prefetched ``repos`` into the HF hub cache ``hub`` (a bench's
    ``$HF_HUB_CACHE``). Returns the repos found in the prefetch cache."""
    seeded = []
    for repo in repos:
        source = repo_path(cache, repo)
        if not source.exists():
            continue
        with repo_lock(cache, repo):
            if not (source / "refs").exists():  # removed while we waited
                continue
            count = _link_tree(source, Path(hub) / repo_folder(repo))
        seeded.append(repo)
        print(f"[prefetch] {repo}: {count} files linked into {hub}", flush=True)
    return seeded


def release(cache, repos: list[str]) -> None:
    """Remove ``repos`` from the prefetch cache (their benches are in the archive).
    A repo another pipeline is downloading or linking (lock held) is kept."""
    from filelock import Timeout

    for repo in repos:
        source = repo_path(cache, repo)
        if not source.exists():
            continue
        try:
            with repo_lock(cache, repo, timeout=0):
                # its blobs in the shared store, unless another repo of the cache uses them
                shared = _outside_targets(source)
                for other in (Path(cache) / "hub").glob("models--*"):
                    if other.resolve() != source.resolve():
                        shared -= _outside_targets(other)
                shutil.rmtree(source, ignore_errors=True)
                shutil.rmtree(Path(cache) / "hub" / ".locks" / repo_folder(repo), ignore_errors=True)
                for blob in shared:
                    if _inside(blob, (Path(cache) / "hub").resolve()):
                        for path in (blob, blob.with_name(blob.name + ".refs"), blob.with_name(blob.name + ".lock")):
                            path.unlink(missing_ok=True)
            print(f"[prefetch] {repo} removed from {cache}", flush=True)
        except Timeout:
            print(f"[prefetch] {repo} in use by another pipeline, kept in {cache}", flush=True)
