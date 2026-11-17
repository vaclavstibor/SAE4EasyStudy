"""SQLite connection settings for studies run on a local file database.

WAL lets readers (admin pages, exports) run while a participant request writes;
``busy_timeout`` makes a writer wait for the lock instead of failing at once.
Postgres connections are left alone.
"""

from sqlalchemy import event
from sqlalchemy.engine import Engine

BUSY_TIMEOUT_MS = 10000
_INSTALLED = False


def _on_connect(dbapi_connection, connection_record):
    driver = type(dbapi_connection).__module__ or ""
    if "sqlite" not in driver.lower():
        return
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=%d" % BUSY_TIMEOUT_MS)
        # In-memory databases answer 'memory'; that is fine.
        cursor.execute("PRAGMA journal_mode=WAL")
    finally:
        cursor.close()


def install_sqlite_pragmas() -> None:
    """Register the connect hook once per process (idempotent)."""
    global _INSTALLED
    if not _INSTALLED:
        event.listen(Engine, "connect", _on_connect)
        _INSTALLED = True
