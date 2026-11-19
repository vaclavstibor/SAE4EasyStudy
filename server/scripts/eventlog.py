#!/usr/bin/env python3
"""Command line entry for the event log: export, dictionary, replay, completeness, status.

Runs without the model stack (no torch): it builds a small Flask app on ``DATABASE_URL``.

    python -m server.scripts.eventlog dictionary --out docs/data-dictionary.md
    python -m server.scripts.eventlog export --guid <study-guid> --out export.zip
    python -m server.scripts.eventlog export --guid <guid> --raw --out raw.zip   # admin, stays outside git
    python -m server.scripts.eventlog replay
    python -m server.scripts.eventlog completeness --guid <guid> [--recheck]
    python -m server.scripts.eventlog status
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def make_app():
    from flask import Flask

    from server.platform.eventlog import models as _m  # noqa: F401
    from server.platform.eventlog.sqlite import install_sqlite_pragmas
    from server.platform.persistence import base_models as _b  # noqa: F401
    from server.platform.persistence.db import db, resolve_database_url
    from server.plugins.steering.persistence import models as _s  # noqa: F401
    from server.plugins.steering.service import event_types, export_spec  # noqa: F401

    install_sqlite_pragmas()
    app = Flask("eventlog-cli")
    app.config["SQLALCHEMY_DATABASE_URI"] = resolve_database_url()
    db.init_app(app)
    return app


def cmd_dictionary(args) -> int:
    from server.platform.eventlog.dictionary import render

    app = make_app()
    with app.app_context():
        text = render()
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print("wrote %s" % args.out)
    else:
        sys.stdout.write(text)
    return 0


def cmd_export(args) -> int:
    from server.platform.eventlog.export import build_export, zip_bytes

    app = make_app()
    with app.app_context():
        files = build_export(
            args.guid,
            anonymise=not args.raw,
            include_free_text=args.include_free_text,
            code_key=args.code_key,
            id_map_path=args.id_map,
        )
    out = Path(args.out)
    out.write_bytes(zip_bytes(files))
    manifest = json.loads(files["manifest.json"])
    print("wrote %s: %s" % (out, manifest["row_counts"]))
    return 0


def cmd_replay(args) -> int:
    from server.platform.eventlog import replay_outbox

    app = make_app()
    with app.app_context():
        print(json.dumps(replay_outbox()))
    return 0


def cmd_completeness(args) -> int:
    from server.plugins.steering.service import completeness

    app = make_app()
    with app.app_context():
        rows = completeness.check_study(args.guid, recheck=args.recheck)
    incomplete = [r for r in rows if not r["complete"]]
    for r in rows:
        print("%s\t%s\t%s" % (r["participation_id"], "complete" if r["complete"] else "INCOMPLETE", "; ".join(r["missing"])))
    print("%d participations, %d incomplete" % (len(rows), len(incomplete)))
    return 1 if (incomplete and args.fail_on_incomplete) else 0


def cmd_status(args) -> int:
    from server.platform.eventlog import monitor

    app = make_app()
    with app.app_context():
        print(json.dumps(monitor.snapshot(), indent=2, default=str))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dictionary")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_dictionary)
    p = sub.add_parser("export")
    p.add_argument("--guid", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--raw", action="store_true", help="admin export with participant identifiers")
    p.add_argument("--include-free-text", action="store_true", help="only after a privacy review")
    p.add_argument("--code-key", help="HMAC key for stable participant codes (default: random per export)")
    p.add_argument(
        "--id-map",
        help="write participant_code <-> Prolific ID / direct code of this export to this CSV (outside git only, "
        "e.g. ../study/private/id_map.csv); only to link Prolific's demographic export",
    )
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("replay")
    p.set_defaults(fn=cmd_replay)
    p = sub.add_parser("completeness")
    p.add_argument("--guid", required=True)
    p.add_argument("--recheck", action="store_true", help="recompute instead of reading the stored verdict")
    p.add_argument("--fail-on-incomplete", action="store_true")
    p.set_defaults(fn=cmd_completeness)
    p = sub.add_parser("status")
    p.set_defaults(fn=cmd_status)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
