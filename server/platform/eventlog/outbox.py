"""Durable fallback for events the database could not take.

A failed write is appended to a JSONL file (``fsync``-ed). ``replay`` later inserts the
lines again; the unique key (participation_id, event_id) makes this idempotent, so a
line may safely be replayed twice. Errors are also appended to ``write_errors.jsonl``
so that a monitor can count them across worker processes.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import threading
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

LOG = logging.getLogger("eventlog.outbox")
_LOCK = threading.Lock()
_DEFAULT_NAME = "study_events_outbox.jsonl"


def default_path() -> Path:
    explicit = os.environ.get("EVENT_OUTBOX_PATH")
    if explicit:
        return Path(explicit)
    try:  # inside an app context the configured path wins
        from flask import current_app

        configured = current_app.config.get("EVENT_OUTBOX_PATH")
        if configured:
            return Path(configured)
    except RuntimeError:
        pass
    from server.platform.persistence.db import DEFAULT_INSTANCE_PATH

    return Path(DEFAULT_INSTANCE_PATH) / "outbox" / _DEFAULT_NAME


def errors_path(path: Optional[Path] = None) -> Path:
    path = Path(path or default_path())
    return path.with_name("write_errors.jsonl")


def rejected_path(path: Optional[Path] = None) -> Path:
    path = Path(path or default_path())
    return path.with_name("study_events_rejected.jsonl")


def _append_lines(path: Path, lines: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = ("".join(line.rstrip("\n") + "\n" for line in lines)).encode("utf-8")
    with _LOCK:
        fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o640)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)


def append(envelopes: Iterable[dict], path: Optional[Path] = None) -> int:
    """Append envelopes to the outbox; raise OSError if even that fails."""
    lines = [json.dumps(e, default=str, sort_keys=True) for e in envelopes]
    if lines:
        _append_lines(Path(path or default_path()), lines)
    return len(lines)


def note_error(kind: str, detail: str, n_events: int, path: Optional[Path] = None) -> None:
    """Record one write error (best effort; never raises)."""
    row = {
        "ts": datetime.datetime.utcnow().isoformat(),
        "kind": kind,
        "detail": str(detail)[:500],
        "events": int(n_events),
    }
    try:
        _append_lines(errors_path(path), [json.dumps(row)])
    except OSError as exc:  # pragma: no cover - last resort
        LOG.error("could not record write error: %s", exc)


def count_errors(since: datetime.datetime, path: Optional[Path] = None) -> int:
    p = errors_path(path)
    if not p.exists():
        return 0
    n = 0
    cutoff = since.isoformat()
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                if json.loads(line).get("ts", "") >= cutoff:
                    n += 1
            except ValueError:
                continue
    return n


def backlog(path: Optional[Path] = None) -> int:
    """Number of envelopes waiting in the outbox."""
    p = Path(path or default_path())
    if not p.exists():
        return 0
    with p.open("rb") as fh:
        return sum(1 for line in fh if line.strip())


def _recover_stale_work_files(p: Path, max_age_s: float = 600.0) -> None:
    """Put lines of a replay that crashed (work file older than ``max_age_s``) back."""
    import time

    for stale in p.parent.glob(p.name + ".replay.*"):
        try:
            if time.time() - stale.stat().st_mtime < max_age_s:
                continue
            lines = [ln.strip() for ln in stale.read_text(encoding="utf-8").splitlines() if ln.strip()]
            _append_lines(p, lines)
            stale.unlink()
        except OSError as exc:  # pragma: no cover
            LOG.warning("could not recover %s: %s", stale, exc)


def pending_for(participation_id: int, path: Optional[Path] = None) -> int:
    """Number of outbox envelopes waiting for one participation."""
    p = Path(path or default_path())
    if not p.exists():
        return 0
    n = 0
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                if json.loads(line).get("participation_id") == participation_id:
                    n += 1
            except ValueError:
                continue
    return n


def replay(ingest_one: Callable[[dict], str], path: Optional[Path] = None) -> Dict[str, int]:
    """Replay the outbox through ``ingest_one``.

    ``ingest_one(envelope)`` returns ``"inserted"`` or ``"duplicate"``, raises
    ``EventValidationError`` for an envelope that can never be stored (it goes to the
    rejected file) and any other exception for a transient failure (the line stays).
    The file is moved aside first, so writers keep appending to a fresh outbox.
    """
    from .schema import EventValidationError

    p = Path(path or default_path())
    stats = {"inserted": 0, "duplicate": 0, "rejected": 0, "kept": 0}
    _recover_stale_work_files(p)
    if not p.exists() or p.stat().st_size == 0:
        return stats
    work = p.with_name(p.name + ".replay.%d" % os.getpid())
    with _LOCK:
        os.replace(str(p), str(work))
    keep: List[str] = []
    rejected: List[str] = []
    with work.open("r", encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    for line in lines:
        try:
            env = json.loads(line)
        except ValueError:
            rejected.append(line)
            stats["rejected"] += 1
            continue
        try:
            outcome = ingest_one(env)
            stats[outcome] = stats.get(outcome, 0) + 1
        except EventValidationError as exc:
            LOG.error("outbox line rejected: %s", exc)
            rejected.append(line)
            stats["rejected"] += 1
        except Exception as exc:  # transient: keep the line for the next replay
            LOG.warning("outbox replay kept a line: %s", exc)
            keep.append(line)
            stats["kept"] += 1
    if keep:
        _append_lines(p, keep)
    if rejected:
        _append_lines(rejected_path(p), rejected)
    try:
        os.remove(str(work))
    except OSError:  # pragma: no cover
        pass
    return stats
