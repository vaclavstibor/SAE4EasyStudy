#!/usr/bin/env python3
"""Set the password of an existing account from the environment, on the server's database (``DATABASE_URL``).

The deployed server runs it at every start (server/docker-entrypoint.sh) when the variable ``ADMIN_PASSWORD`` is set:
the account ``ADMIN_EMAIL`` (default admin@admin.com) then signs in with that password. Without the variable nothing
is touched, so the password set at sign-up stays (author, 2026-12-29: the administrator's password is changed by one
variable of the hosting service, with no step in the database).

- The password is read from the environment only, never from the command line (the process list would show it).
  Blanks around it are dropped. It must have the length the login form accepts.
- It is stored as a hash, as sign-up stores it, and neither the password nor the hash is ever printed.
- An account is never created here (that is sign-up) and no other field of the account changes.
- A start with the password the account already has writes nothing.

It runs without the model stack (no torch). From the repository root, with the server's environment:

    ADMIN_PASSWORD=... python -m server.scripts.set_password                    # the account $ADMIN_EMAIL
    ADMIN_PASSWORD=... python -m server.scripts.set_password someone@example.com

Exit codes: 0 set or already set, 1 no such account, 2 no usable password in the environment, 3 the database
refused the write (only the kind of error is printed: its message would hold the new hash).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

VARIABLE = "ADMIN_PASSWORD"
EMAIL_VARIABLE = "ADMIN_EMAIL"
DEFAULT_EMAIL = "admin@admin.com"
MIN_LENGTH, MAX_LENGTH = 6, 128  # what the login form accepts (persistence/base_models.py, LoginForm)
# pbkdf2 needs nothing beyond Python's own hashlib, so the hash can be made and checked on every server;
# the login checks whatever method the stored hash names.
HASH_METHOD = "pbkdf2:sha256"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("email", nargs="?",
                        help="the account (its e-mail); default: $%s, else %s" % (EMAIL_VARIABLE, DEFAULT_EMAIL))
    args = parser.parse_args(argv)
    email = (args.email or os.environ.get(EMAIL_VARIABLE) or DEFAULT_EMAIL).strip()
    password = (os.environ.get(VARIABLE) or "").strip()
    if not password:
        print("[set-password] %s is not set: nothing changed" % VARIABLE, file=sys.stderr)
        return 2
    if not MIN_LENGTH <= len(password) <= MAX_LENGTH:
        print("[set-password] %s must have %d to %d characters (the login form accepts no other): nothing changed"
              % (VARIABLE, MIN_LENGTH, MAX_LENGTH), file=sys.stderr)
        return 2

    from werkzeug.security import check_password_hash, generate_password_hash

    from server.platform.persistence.base_models import User
    from server.platform.persistence.db import db
    from server.scripts.make_admin import make_app

    app = make_app()
    with app.app_context():
        user = db.session.get(User, email)
        if user is None:
            print("[set-password] no account %r: nothing changed (an account is made by signing up)" % email,
                  file=sys.stderr)
            return 1
        try:
            already = check_password_hash(user.password or "", password)
        except ValueError:  # the stored value is not a hash this library reads
            already = False
        if already:
            print("[set-password] %s already has the password of %s: nothing changed" % (email, VARIABLE))
            return 0
        user.password = generate_password_hash(password, method=HASH_METHOD)
        try:
            db.session.commit()
        except Exception as exc:  # the driver's message lists the statement's values, the new hash among them
            db.session.rollback()
            print("[set-password] the database refused the write (%s): nothing changed" % type(exc).__name__,
                  file=sys.stderr)
            return 3
        print("[set-password] the password of %s was set from %s" % (email, VARIABLE))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
