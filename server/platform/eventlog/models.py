"""Tables of the append-only study event log.

``study_event`` is the complete, ordered record of everything that happened in a
participation. The typed domain tables of a plugin stay as derived views; the event
log is what an analysis can always fall back on.
"""

from server.platform.persistence.db import db

# BigInteger primary keys do not auto-increment on SQLite, so fall back to Integer there.
_BIGINT_PK = db.BigInteger().with_variant(db.Integer, "sqlite")


class StudyEvent(db.Model):
    __tablename__ = "study_event"

    id = db.Column(_BIGINT_PK, primary_key=True, autoincrement=True)
    # Client UUID (or server uuid4). Unique per participation, so a retry is idempotent.
    event_id = db.Column(db.String(64), nullable=False)
    participation_id = db.Column(
        db.Integer, db.ForeignKey("participation.id", ondelete="CASCADE"), nullable=False
    )
    study_id = db.Column(db.Integer)
    approach_id = db.Column(db.String)
    condition = db.Column(db.String)
    order_slot = db.Column(db.Integer)
    approach_index = db.Column(db.Integer)
    iteration = db.Column(db.Integer)
    # Write order within the participation (1, 2, 3, ...), allocated by the server.
    seq = db.Column(db.Integer, nullable=False)
    # Order in which the browser produced the event (client events only).
    client_seq = db.Column(db.Integer)
    client_ts = db.Column(db.DateTime)
    server_ts = db.Column(db.DateTime, nullable=False)
    type = db.Column(db.String(64), nullable=False)
    schema_version = db.Column(db.Integer, nullable=False, default=1)
    source = db.Column(db.String(16), nullable=False, default="server")
    # True when the event went through the outbox file (its seq is then later than its time).
    replayed = db.Column(db.Boolean, nullable=False, default=False)
    payload = db.Column(db.JSON, nullable=False, default=dict)

    __table_args__ = (
        db.UniqueConstraint("participation_id", "event_id", name="uq_study_event_pid_eid"),
        db.UniqueConstraint("participation_id", "seq", name="uq_study_event_pid_seq"),
        db.Index("ix_study_event_type", "type"),
        db.Index("ix_study_event_study_ts", "study_id", "server_ts"),
        db.Index("ix_study_event_server_ts", "server_ts"),
    )


class StudyEventCounter(db.Model):
    """Per-participation counter behind ``StudyEvent.seq`` (row-locked on update)."""

    __tablename__ = "study_event_counter"

    participation_id = db.Column(
        db.Integer, db.ForeignKey("participation.id", ondelete="CASCADE"), primary_key=True
    )
    last_seq = db.Column(db.Integer, nullable=False, default=0)


class StudyCompleteness(db.Model):
    """Latest completeness verdict per participation (see ``completeness.py``)."""

    __tablename__ = "study_completeness"

    participation_id = db.Column(
        db.Integer, db.ForeignKey("participation.id", ondelete="CASCADE"), primary_key=True
    )
    study_id = db.Column(db.Integer)
    checked_at = db.Column(db.DateTime, nullable=False)
    complete = db.Column(db.Boolean, nullable=False)
    missing = db.Column(db.JSON, nullable=False, default=list)
    counts = db.Column(db.JSON, nullable=False, default=dict)
    rules_version = db.Column(db.Integer, nullable=False, default=1)
