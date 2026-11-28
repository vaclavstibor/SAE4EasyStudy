# Study data recording

How the platform records what happens in a study, how to run it safely, and how to get the
data out. The field-by-field reference is [data-dictionary.md](data-dictionary.md), generated
from the code.

## Design

* **Append-only event log** (`study_event`). One row per event with `event_id` (UUID),
  `participation_id`, `study_id`, `approach_id`, `condition`, `order_slot`, `approach_index`,
  `iteration`, `seq` (write order per participation, gap-free), `client_seq`, `client_ts`,
  `server_ts`, `type`, `schema_version`, `source`, `replayed`, `payload` (JSON). The unique key
  `(participation_id, event_id)` makes every retry idempotent.
* **Per-type schemas** (`server/plugins/steering/service/event_types.py`, registry in
  `server/platform/eventlog/schema.py`). The server validates every payload; an invalid or
  unknown event is rejected with a 4xx and a log line, never stored half-way, never swallowed.
* **One transaction.** `audit.record_*` write the typed rows, the legacy `sae_steering_event`
  envelope and the `study_event` row together (`eventlog.transaction()`); the typed tables stay
  as derived views for the results pages; the per-approach figures of the results page and
  `scripts/reconstruct_journey.py` (every step of a participant) read the `study_event` log.
* **Outbox.** If the database fails, the transaction is rolled back and the event(s) are
  appended (fsync) to `server/instance/outbox/study_events_outbox.jsonl` (`EVENT_OUTBOX_PATH`).
  The error is logged and counted (`write_errors.jsonl`). The outbox is replayed at startup,
  opportunistically every 30 s while events arrive, and on demand
  (`python -m server.scripts.eventlog replay`). Replay is idempotent; unstorable lines go to
  `study_events_rejected.jsonl`. Events restored this way have `replayed = true` and a `seq`
  that is later than their time (`server_ts` is the original time). The derived typed rows of
  that action are not restored: the event payload carries the same data. If even the outbox
  cannot be written the request fails with 503/500 and the browser retries.
* **Browser queue** (`server/platform/eventlog/static/eventlog.js`, loaded by
  `participant_flow/templates/header.html` and the steering page). Every control click, every
  request and response (fetch wrapper), page lifecycle and JS error becomes an event. Batches of
  50 go to `POST /eventlog/ingest`; the answer acks event ids. Retry with exponential backoff
  and jitter; the queue survives page loads (sessionStorage); `sendBeacon` on page hide. Logging
  never blocks the UI and never throws into the page. Typed text is never captured by the click
  logger; query strings of requests are reduced to their length.
* **Database.** Postgres for real studies (`DATABASE_URL`). SQLite (dev) runs with WAL,
  `busy_timeout` 10 s and foreign keys (`eventlog/sqlite.py`). Tables are created by
  `db.create_all()` at startup, as before; the new tables (`study_event`, `study_event_counter`,
  `study_completeness`, `sae_order_slot`) appear on the next start, existing tables and columns
  are not changed, so no migration is needed. Old participations simply have no events.
* **Sessions** are no longer in the study database (`persistence/sessions.py`): own database
  (`SESSION_DATABASE_URL`, default `instance/sessions.sqlite`) and written back only when a request
  changed them (`SESSION_REFRESH_EACH_REQUEST=False`), so read-only requests (event ingestion)
  cannot overwrite a concurrent change (A-20). Study data never depends on session content.
* **Counterbalancing slots** are claimed atomically (`sae_order_slot`, unique study+slot): two
  concurrent joins cannot take the same slot; the loser retries. Slots of dropouts are taken over
  by compare-and-swap. Works on SQLite and Postgres.

## Operations

| Task | Command |
|---|---|
| Live counters, completeness, exports | Results page of the study (panel "Data recording") |
| Counters as JSON | `GET /eventlog/admin/status/<guid>` or `python -m server.scripts.eventlog status` |
| Completeness per participation | `python -m server.scripts.eventlog completeness --guid G [--recheck] [--fail-on-incomplete]` |
| Replay the outbox | `python -m server.scripts.eventlog replay` |
| Regenerate the dictionary | `python -m server.scripts.eventlog dictionary --out docs/data-dictionary.md` |
| Backup now | `python -m server.scripts.backup_db` or the admin button |
| Scheduled backup | `BACKUP_INTERVAL_MINUTES=60` (a thread, one process takes the snapshot), or cron: `*/30 * * * * cd /app && python -m server.scripts.backup_db` |

Backups keep the last `KEEP_LAST` (14) snapshots in `BACKUP_DIR`. SQLite snapshots use the
SQLite backup API (a plain file copy would miss data still in the WAL). Also back up the outbox
directory if the process may die with a non-empty outbox. Watch the panel during a study:
*write errors* and *outbox backlog* should stay 0; *incomplete participations* lists finished
participations whose log fails the check.

## Completeness check

`service/completeness.py` checks per participation: `study-started`, `approach-order-assigned`,
`elicitation-completed`, for every approach `approach-started`, a `recommendations-shown` per
iteration (both columns when side by side), `approach-complete`, the approach questionnaire
(when the study has one), the final questionnaire, `study-complete`, a gap-free `seq` (a gap is a
lost write) and an empty outbox for that participation. It runs after each participation
(`complete_study_run`; a failing check never blocks the participant), stores the verdict in
`study_completeness`, logs a `completeness-checked` event, and is shown in the admin view.

## Export and privacy

`GET /eventlog/admin/export/<guid>` or `python -m server.scripts.eventlog export --guid G --out x.zip`
writes a versioned ZIP (`manifest.json`, `events.csv`, `events.jsonl`, `participants.csv`, the
derived tables). Participant identifiers (participation id, uuid, e-mail, Prolific ids) are
replaced by random codes drawn at export time; the mapping is never written. With
`EXPORT_CODE_KEY` (or `--code-key`) the codes are an HMAC of the uuid, so repeated exports of one
study agree. Free-text fields (goal, text requests, searches, questionnaire comments) are
**withheld** unless `free_text=1` / `--include-free-text` is given after a review. `raw=1` /
`--raw` (administrators only) keeps identifiers; raw exports must stay outside git (`exports/`
and `*_raw*.zip` are ignored).

## Time rule (exclusions)

`participants.csv` has `duration_s` (joined to finished), `block_s` (seconds per block, in the
order taken: first list of iteration 1 to `approach-complete`; the goal page is not counted) and
`time_excluded` (`true` when total < 5 min or any block < 1 min; empty while it cannot be
decided, e.g. the participant did not finish). Thresholds: `MIN_TOTAL_SECONDS`,
`MIN_BLOCK_SECONDS` in `server/platform/eventlog/export.py`. The goal (`goal-text`), the final
choices mapped to conditions (`forced_choice_conditions`) and the label of each condition
(`label_to_condition`) are events of the same log.

## Tests

* Without torch (any machine with flask, flask-sqlalchemy, flask-wtf, flask-session,
  flask-login, pytest; `imdb` is stubbed if missing):
  `python -m pytest --noconftest tests/platform/test_eventlog_*.py tests/platform/test_sessions_and_backup.py tests/platform/test_qa_event_export_check.py tests/plugins/steering/test_slot_claim.py tests/plugins/steering/test_audit_eventlog.py tests/plugins/steering/test_completeness_and_monitor.py`
* Browser queue (node): part of `test_eventlog_client.py`.
* Full app + browser (Mac): `qa/walkthrough.py --check-events --two-tabs`, see `qa/README.md`.
