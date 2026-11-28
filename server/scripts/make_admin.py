#!/usr/bin/env python3
"""Make an existing account an administrator, on the server's database (``DATABASE_URL``, as the server reads it).

An administrator sees every study, may open any study's results and downloads (also the raw export with identifiers)
and download the database backup (server/platform/auth/access.py). The first account of a new database becomes the
administrator at sign-up; this command is for a database that already has accounts. It runs without the model stack
(no torch). From the repository root, with the server's environment:

    python -m server.scripts.make_admin --list                  # every account; administrators are marked
    python -m server.scripts.make_admin someone@example.com     # make this account an administrator
    python -m server.scripts.make_admin --revoke someone@example.com
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def make_app():
    from flask import Flask

    from server.platform.persistence import base_models as _models  # noqa: F401  (the user table)
    from server.platform.persistence.db import db, resolve_database_url

    app = Flask("make-admin")
    app.config["SQLALCHEMY_DATABASE_URI"] = resolve_database_url()
    # the sessions table (Flask-Session) is bound to its own database; this command never touches it
    app.config["SQLALCHEMY_BINDS"] = {"sessions": "sqlite://"}
    db.init_app(app)
    return app


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("email", nargs="?", help="the account (its e-mail) to make an administrator")
    parser.add_argument("--revoke", action="store_true", help="take the administrator role away instead")
    parser.add_argument("--list", action="store_true", help="list the accounts and who is an administrator")
    args = parser.parse_args(argv)
    if not args.list and not args.email:
        parser.error("name an account (its e-mail) or pass --list")

    from server.platform.persistence.base_models import User
    from server.platform.persistence.db import db, resolve_database_url

    app = make_app()
    with app.app_context():
        target = resolve_database_url()
        users = User.query.order_by(User.email).all()
        if args.list:
            print("accounts in %s:" % target)
            for user in users:
                print("  %s%s" % (user.email, "  (administrator)" if user.admin else ""))
            if not users:
                print("  (none)")
            if not args.email:
                return 0
        user = db.session.get(User, args.email)
        if user is None:
            print("no account %r in %s (--list shows the accounts)" % (args.email, target), file=sys.stderr)
            return 1
        user.admin = not args.revoke
        db.session.commit()
        print("%s is %s an administrator" % (user.email, "no longer" if args.revoke else "now"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
