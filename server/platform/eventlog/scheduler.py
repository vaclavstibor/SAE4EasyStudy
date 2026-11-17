"""Scheduled database backups and outbox replay while the server runs.

Enabled with ``BACKUP_INTERVAL_MINUTES`` (default 0 = off, e.g. ``60``). A daemon thread
wakes every minute; a snapshot is taken when the newest one is older than the interval.
Several worker processes may run this thread: an exclusive ``flock`` on a lock file in
the backup directory lets one of them take the snapshot, the others skip. Failures are
logged and counted in the write-error file shown in the admin view.

Without the thread, run ``python -m server.scripts.backup_db`` from cron (see
docs/data-recording.md).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

from . import outbox

LOG = logging.getLogger("eventlog.scheduler")
_started = [False]


def newest_backup_age_s(backup_dir: Path) -> Optional[float]:
    files = [p for p in backup_dir.glob("db_*.gz") if p.is_file()]
    if not files:
        return None
    return time.time() - max(p.stat().st_mtime for p in files)


def backup_if_due(interval_s: float) -> Optional[Path]:
    """Take a snapshot if the newest is older than ``interval_s``; one process at a time."""
    from server.platform.shared.common import resolve_backup_dir
    from server.scripts.backup_db import create_backup_now

    backup_dir = resolve_backup_dir()
    backup_dir.mkdir(parents=True, exist_ok=True)
    lock_path = backup_dir / ".backup.lock"
    with open(lock_path, "a+") as lock:
        try:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # Windows: no cross-process lock, accept a rare double backup
            pass
        except OSError:
            return None  # another process is taking the snapshot
        age = newest_backup_age_s(backup_dir)
        if age is not None and age < interval_s:
            return None
        try:
            return create_backup_now()
        except Exception as exc:
            LOG.exception("scheduled backup failed")
            outbox.note_error("backup", str(exc), 0)
            return None


def start(interval_minutes: Optional[float] = None) -> bool:
    """Start the background thread once per process; returns True if it was started."""
    if interval_minutes is None:
        interval_minutes = float(os.environ.get("BACKUP_INTERVAL_MINUTES", "0") or 0)
    if interval_minutes <= 0 or _started[0]:
        return False
    _started[0] = True

    def loop():
        while True:
            time.sleep(60)
            try:
                backup_if_due(interval_minutes * 60)
            except Exception:  # never let the thread die
                LOG.exception("backup scheduler iteration failed")

    threading.Thread(target=loop, name="backup-scheduler", daemon=True).start()
    LOG.info("backup scheduler on: every %s min", interval_minutes)
    return True
