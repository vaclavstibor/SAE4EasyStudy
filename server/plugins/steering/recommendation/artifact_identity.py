"""Identity of what produced a participant's numbers: the model files, the encoder, the application's commit.

Written into every ``unit_effect`` record and into the export's manifest, so a list can be recomputed later from the very
files that made it. Files are hashed ONCE per process in a background thread, never inside a participant's request:
``current()`` returns at once, ``{"status": "pending"}`` until the thread is done. A request that finds it pending is
recorded as pending; nothing waits. (Under ``gunicorn --preload`` threads do not survive the fork, so the thread is
started by the first request of each worker process, keyed by the process id.)

Several data files are symbolic links to files outside the repository: the link is resolved and the file it points to is
hashed; both names are recorded. No git command is run: HEAD is read from the ``.git`` files (a file in a work tree).
"""

from __future__ import annotations

import copy
import datetime
import glob
import hashlib
import importlib.metadata
import os
import threading
import time
from typing import Dict, Optional

_LOCK = threading.Lock()
_RESULTS: Dict[tuple, dict] = {}  # (pid, model id) -> identity (ready) or {"status": "error", ...}
_STARTED: set = set()
_LIBRARIES = ("torch", "numpy", "sentence-transformers", "transformers")
_CHUNK = 1 << 20
RETRY_AFTER = 60.0  # seconds before a failed hashing is tried again


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def code_digest(root: str) -> dict:
    """SHA-256 over the application's own Python files under ``root`` (sorted relative paths and contents). It names the code
    that actually ran, also when the working files differ from HEAD (an uncommitted change): compare it with the digest of a
    clean checkout of the commit (``qa/code_hash.py``)."""
    digest = hashlib.sha256()
    count = 0
    for base, dirs, names in os.walk(root):
        # virtual environments (the Mac's is server/.venv39) and caches are not the application's code
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git", "node_modules", "site-packages")
                         and not d.startswith((".venv", "venv")))
        for name in sorted(names):
            if not name.endswith(".py"):
                continue
            path = os.path.join(base, name)
            digest.update(os.path.relpath(path, root).replace(os.sep, "/").encode("utf-8") + b"\0")
            with open(path, "rb") as fh:
                digest.update(fh.read())
            digest.update(b"\0")
            count += 1
    return {"root": os.path.basename(os.path.normpath(root)), "n_files": count, "sha256": digest.hexdigest()}


def describe_file(path: str) -> dict:
    """Name, resolved name, size and SHA-256 of a file (a link is followed); ``status: missing`` when it is not there."""
    real = os.path.realpath(path)
    if not os.path.isfile(real):
        return {"file": os.path.basename(path), "status": "missing"}
    return {
        "file": os.path.basename(path),
        "resolved": os.path.basename(real),
        "resolved_dir": os.path.dirname(real),  # where a link points to (the name alone is the link's own name for the study files)
        "size": os.path.getsize(real),
        "sha256": sha256_of(real),
    }


def read_commit(start: str) -> dict:
    """HEAD of the git checkout that contains ``start``, read from the ``.git`` files (no git command). In a work tree
    ``.git`` is a file naming the real directory. Falls back to the environment variable APP_COMMIT (an image built
    without ``.git``), else ``commit: null``."""
    path = os.path.abspath(start)
    for _ in range(12):
        dot = os.path.join(path, ".git")
        if os.path.exists(dot):
            try:
                return _head(dot, path)
            except Exception as exc:  # noqa: BLE001
                return {"commit": None, "error": f"{type(exc).__name__}: {exc}"[:200]}
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    env = os.environ.get("APP_COMMIT", "").strip()
    return {"commit": env or None, "branch": None, "source": "APP_COMMIT" if env else "none"}


def _head(dot: str, root: str) -> dict:
    gitdir = dot
    if os.path.isfile(dot):
        with open(dot, encoding="utf-8") as fh:
            line = fh.read().strip()
        if not line.startswith("gitdir:"):
            raise ValueError(".git file without gitdir")
        gitdir = os.path.normpath(os.path.join(root, line[len("gitdir:"):].strip()))
    common = gitdir
    if os.path.isfile(os.path.join(gitdir, "commondir")):
        with open(os.path.join(gitdir, "commondir"), encoding="utf-8") as fh:
            common = os.path.normpath(os.path.join(gitdir, fh.read().strip()))
    with open(os.path.join(gitdir, "HEAD"), encoding="utf-8") as fh:
        head = fh.read().strip()
    if not head.startswith("ref:"):
        return {"commit": head, "branch": None, "source": ".git"}
    ref = head[4:].strip()
    for base in (gitdir, common):
        candidate = os.path.join(base, ref)
        if os.path.isfile(candidate):
            with open(candidate, encoding="utf-8") as fh:
                return {"commit": fh.read().strip(), "branch": ref.replace("refs/heads/", "", 1), "source": ".git"}
    packed = os.path.join(common, "packed-refs")
    if os.path.isfile(packed):
        with open(packed, encoding="utf-8") as fh:
            for row in fh:
                parts = row.split()
                if len(parts) == 2 and parts[1] == ref:
                    return {"commit": parts[0], "branch": ref.replace("refs/heads/", "", 1), "source": ".git"}
    return {"commit": None, "branch": ref.replace("refs/heads/", "", 1), "source": ".git"}


def _version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)  # package metadata only: nothing is imported
    except Exception:  # noqa: BLE001
        return None


def collect(model_id: str, *, data_dir: str, models_dir: str, pools_dir: str, encoder: Optional[str], app_dir: str) -> dict:
    """Hash everything. Slow (reads the files): call it from the background thread or from the export, never from a
    participant's request."""
    from .model_store import iter_local_model_paths

    files: Dict[str, dict] = {}
    checkpoint = next((p for p in iter_local_model_paths(model_id) if os.path.exists(p)), None)
    files["sae_checkpoint"] = describe_file(str(checkpoint or os.path.join(models_dir, f"{model_id}.ckpt")))
    for role, name in (
        ("item_embeddings", "item_embeddings.pt"),
        ("item_sae_features", f"item_sae_features_{model_id}.pt"),
        ("concept_labels", f"llm_labels_{model_id}_llm.json"),
        ("concept_map", f"semantic_merged_{model_id}.json"),
    ):
        files[role] = describe_file(os.path.join(data_dir, name))
    # the concept Gram matrix feeds the slider suggestions a participant sees; its name carries the dataset variant
    for path in sorted(glob.glob(os.path.join(data_dir, f"concept_gram_{model_id}_*.npz"))):
        files["concept_gram:" + os.path.basename(path)] = describe_file(path)
    for path in sorted(glob.glob(os.path.join(pools_dir, f"*_{model_id}.json"))):
        files["slider_pool:" + os.path.basename(path)[: -len(f"_{model_id}.json")]] = describe_file(path)
    bridge = (
        [os.path.join(data_dir, f"text_bridge_{encoder.split('/')[-1]}.npz")]
        if encoder
        else sorted(glob.glob(os.path.join(data_dir, "text_bridge_*.npz")))
    )
    for path in bridge:
        files["text_bridge:" + os.path.basename(path)] = describe_file(path)
    return {
        "status": "ready",
        "computed_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "model_id": model_id,
        "app": {**read_commit(app_dir), "code": _code(app_dir)},
        "files": files,
        "sentence_encoder": {"name": encoder, "revision": os.environ.get("STEERING_TEXT_ENCODER_REVISION", "").strip() or None},
        "libraries": {name: _version(name) for name in _LIBRARIES},
    }


def _code(app_dir: str) -> dict:
    """Digest of the ``server`` directory that holds the plugin (the plugin directory itself if it is not inside one)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(app_dir)))
    try:
        return code_digest(root if os.path.basename(root) == "server" else app_dir)
    except Exception as exc:  # noqa: BLE001
        return {"error": type(exc).__name__}


def _paths(recommender) -> dict:
    plugin_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return dict(
        data_dir=getattr(recommender, "data_dir", None) or os.path.join(plugin_dir, "data"),
        models_dir=getattr(recommender, "models_dir", None) or os.path.join(plugin_dir, "models"),
        pools_dir=os.path.join(plugin_dir, "slider_pools"),
        encoder=os.environ.get("STEERING_TEXT_ENCODER", "").strip() or None,
        app_dir=plugin_dir,
    )


def _work(key: tuple, model_id: str, paths: dict) -> None:
    try:
        result = collect(model_id, **paths)
    except Exception as exc:  # noqa: BLE001
        print(f"[identity] not hashed: {type(exc).__name__}: {exc}")
        result = {"status": "error", "error": type(exc).__name__, "at": time.time()}  # type only: no path of this machine
    with _LOCK:
        _RESULTS[key] = result


def _start(key: tuple, model_id: str, paths: dict) -> None:
    """Start the hashing thread for ``key`` (caller holds the lock); the key counts as started only if the thread did."""
    threading.Thread(target=_work, args=(key, model_id, paths), name="artifact-identity", daemon=True).start()
    _STARTED.add(key)


def current(recommender, model_id: str) -> dict:
    """The identity of this process's files, or ``{"status": "pending"}``; starts the hashing thread on the first call.
    Never blocks, never reads a file. A failed hashing is tried again after ``RETRY_AFTER`` seconds. Returns a copy."""
    key = (os.getpid(), model_id)
    with _LOCK:
        got = _RESULTS.get(key)
        if got is not None and not (got.get("status") == "error" and time.time() - got.get("at", 0) > RETRY_AFTER):
            return copy.deepcopy(got)
        if got is not None:  # an error older than RETRY_AFTER: try once more
            del _RESULTS[key]
            _STARTED.discard(key)
        if key not in _STARTED:
            try:
                _start(key, model_id, _paths(recommender))
            except Exception as exc:  # noqa: BLE001 - a thread that cannot start leaves the key free for the next list
                print(f"[identity] thread not started: {type(exc).__name__}: {exc}")
    return {"status": "pending"}


def _after_fork_in_child() -> None:
    """A forked worker (``gunicorn --preload``) has no hashing thread and must not inherit a held lock: start the hashing
    for the default model at once, so that no participant's list is recorded as pending."""
    global _LOCK
    _LOCK = threading.Lock()
    try:
        from ..constants import DEFAULT_TOPK_SAE_MODEL_ID

        key = (os.getpid(), DEFAULT_TOPK_SAE_MODEL_ID)
        _RESULTS.pop(key, None)
        _STARTED.discard(key)
        with _LOCK:
            _start(key, DEFAULT_TOPK_SAE_MODEL_ID, _paths(None))
    except Exception as exc:  # noqa: BLE001
        print(f"[identity] warm-up not started: {type(exc).__name__}: {exc}")


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def manifest_identity() -> dict:
    """For the export's manifest (not a participant request, so it may read the files): the identity of every model this
    process served, else of the default model, hashed now."""
    from ..constants import DEFAULT_TOPK_SAE_MODEL_ID

    pid = os.getpid()
    with _LOCK:
        known = {k[1]: v for k, v in _RESULTS.items() if k[0] == pid and v.get("status") == "ready"}
    if not known:
        result = collect(DEFAULT_TOPK_SAE_MODEL_ID, **_paths(None))  # once per process: the files do not change while it runs
        with _LOCK:
            _RESULTS[(pid, DEFAULT_TOPK_SAE_MODEL_ID)] = result
        known = {DEFAULT_TOPK_SAE_MODEL_ID: result}
    return {
        "note": "hashed by the process that wrote the export; every list's debug.unit_effect.identity is the one of the serving process",
        "models": known,
    }


def _reset_for_tests() -> None:
    with _LOCK:
        _RESULTS.clear()
        _STARTED.clear()
