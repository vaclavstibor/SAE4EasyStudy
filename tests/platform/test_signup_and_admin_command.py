"""Sign-up, the make-administrator command and the secret key (2026-11-28).

Sign-up is open only while the database has no account at all (the first account becomes the administrator) or when
the server's environment sets EASYSTUDY_ALLOW_SIGNUP=1 (development and QA: scripts/run-dev.sh, the in-process
harness); otherwise GET /signup says it is closed and POST is refused, and the login page offers no link.
``python -m server.scripts.make_admin <email>`` makes an account of an existing database an administrator.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CLOSED = b"Sign-up is closed on this server."


@pytest.fixture()
def empty_app(test_app, monkeypatch):
    """The app on an empty database (no account), CSRF off for the form posts; no outer app context."""
    app, db = test_app
    monkeypatch.delenv("EASYSTUDY_ALLOW_SIGNUP", raising=False)
    saved = app.config.get("WTF_CSRF_ENABLED")
    app.config["WTF_CSRF_ENABLED"] = False
    with app.app_context():
        db.session.remove()
        db.drop_all()
        db.create_all()
    yield app, db
    with app.app_context():
        db.session.remove()
        db.drop_all()
        db.create_all()
    app.config["WTF_CSRF_ENABLED"] = saved


def _users(app, db):
    from server.platform.persistence.base_models import User

    with app.app_context():
        out = {u.email: bool(u.admin) for u in User.query.all()}
        db.session.remove()
    return out


def _signup(app, email, password="password-1"):
    return app.test_client().post("/signup", data={"email": email, "password": password})


def test_signup_is_open_on_an_empty_database_and_the_first_account_is_the_administrator(empty_app):
    app, db = empty_app
    client = app.test_client()
    page = client.get("/signup")
    assert page.status_code == 200 and b"Create an account" in page.data and CLOSED not in page.data
    assert b'href="/signup"' in client.get("/login").data

    resp = _signup(app, "first@example.org")
    assert resp.status_code == 302 and resp.headers["Location"].endswith("/login")
    assert _users(app, db) == {"first@example.org": True}  # the first account is the administrator

    # the database has an account now and the switch is not set: closed
    page = client.get("/signup")
    assert page.status_code == 200 and CLOSED in page.data and b"Create an account" not in page.data
    assert b'href="/signup"' not in client.get("/login").data
    refused = _signup(app, "second@example.org")
    assert refused.status_code == 403 and CLOSED in refused.data
    assert _users(app, db) == {"first@example.org": True}


def test_the_first_account_logs_in_as_an_administrator(empty_app, monkeypatch, tmp_path):
    from server.platform.admin import routes as admin_routes

    app, db = empty_app
    backup = tmp_path / "backup.gz"
    backup.write_bytes(b"x")
    monkeypatch.setattr(admin_routes, "create_backup_now", lambda: backup)
    assert _signup(app, "first@example.org").status_code == 302
    client = app.test_client()
    login = client.post("/login", data={"email": "first@example.org", "password": "password-1"})
    assert login.status_code == 302 and login.headers["Location"].endswith("/administration")
    assert client.get("/administration/db-backup").status_code == 200


@pytest.mark.parametrize("switch, open_", [("1", True), ("0", False), ("", False), ("yes", False)])
def test_the_switch_opens_signup_on_a_database_with_accounts(empty_app, monkeypatch, switch, open_):
    app, db = empty_app
    assert _signup(app, "first@example.org").status_code == 302
    monkeypatch.setenv("EASYSTUDY_ALLOW_SIGNUP", switch)
    resp = _signup(app, "dev@example.org")
    assert resp.status_code == (302 if open_ else 403)
    expected = {"first@example.org": True}
    if open_:
        expected["dev@example.org"] = False  # only the first account of a database is its administrator
    assert _users(app, db) == expected
    assert (b'href="/signup"' in app.test_client().get("/login").data) == open_


def test_the_development_start_sets_the_switch_and_no_production_start_does():
    assert 'EASYSTUDY_ALLOW_SIGNUP="${EASYSTUDY_ALLOW_SIGNUP:-1}"' in (REPO / "scripts" / "run-dev.sh").read_text()
    for name in ("server/docker-entrypoint.sh", "Dockerfile", "docker-compose.yml", "deployment/app.env.example",
                 "docker/compose.env.example"):
        assert "EASYSTUDY_ALLOW_SIGNUP" not in (REPO / name).read_text(encoding="utf-8"), name


# ---- python -m server.scripts.make_admin -----------------------------------------------------------------------


@pytest.fixture()
def accounts_db(tmp_path, monkeypatch):
    """A database with accounts and no administrator besides admin@example.com (tests/_minimal_app.py)."""
    from server.platform.persistence.base_models import User
    from server.platform.persistence.db import db
    from tests._minimal_app import make_app

    app = make_app(tmp_path, name="accounts.sqlite")
    with app.app_context():
        db.session.add(User(email="researcher@example.org", password="x", authenticated=False, admin=False))
        db.session.commit()
        db.session.remove()
    url = "sqlite:///%s" % (tmp_path / "accounts.sqlite")
    monkeypatch.setenv("DATABASE_URL", url)

    def admins():
        with app.app_context():
            out = {u.email: bool(u.admin) for u in User.query.all()}
            db.session.remove()
        return out

    return url, admins


def test_make_admin_makes_an_account_an_administrator_and_back(accounts_db, capsys):
    from server.scripts import make_admin

    _, admins = accounts_db
    assert admins() == {"admin@example.com": True, "researcher@example.org": False}
    assert make_admin.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert "admin@example.com  (administrator)" in listed and "researcher@example.org\n" in listed
    assert make_admin.main(["researcher@example.org"]) == 0
    assert admins()["researcher@example.org"] is True
    assert make_admin.main(["--revoke", "researcher@example.org"]) == 0
    assert admins()["researcher@example.org"] is False
    assert make_admin.main(["nobody@example.org"]) == 1  # no such account: nothing changes
    assert admins() == {"admin@example.com": True, "researcher@example.org": False}


def test_make_admin_runs_as_the_documented_command(accounts_db):
    url, admins = accounts_db
    env = dict(os.environ, DATABASE_URL=url)
    done = subprocess.run([sys.executable, "-m", "server.scripts.make_admin", "researcher@example.org"],
                          cwd=str(REPO), env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "researcher@example.org is now an administrator" in done.stdout
    assert admins()["researcher@example.org"] is True


# ---- the administrator's password from the environment (author, 2026-12-29) ----------------------------------------


def _stored_passwords(url):
    import sqlite3

    con = sqlite3.connect(url[len("sqlite:///"):])
    try:
        return dict(con.execute('select email, password from "user"').fetchall())
    finally:
        con.close()


def test_set_password_sets_an_existing_accounts_password_from_the_environment(accounts_db, capsys, monkeypatch):
    from werkzeug.security import check_password_hash

    from server.scripts import set_password

    url, admins = accounts_db
    before = _stored_passwords(url)
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("ADMIN_EMAIL", raising=False)
    # nothing usable in the environment, or no such account: nothing changes
    assert set_password.main(["researcher@example.org"]) == 2
    monkeypatch.setenv("ADMIN_PASSWORD", "   ")
    assert set_password.main(["researcher@example.org"]) == 2
    monkeypatch.setenv("ADMIN_PASSWORD", "five5")  # the login form would refuse it
    assert set_password.main(["researcher@example.org"]) == 2
    monkeypatch.setenv("ADMIN_PASSWORD", "x" * 129)
    assert set_password.main(["researcher@example.org"]) == 2
    monkeypatch.setenv("ADMIN_PASSWORD", "a-good-Pass9")
    assert set_password.main(["nobody@example.org"]) == 1
    assert set_password.main([]) == 1  # the default account, admin@admin.com, is not in this database
    assert _stored_passwords(url) == before
    capsys.readouterr()

    # set: the blanks around the value are dropped, only this account's password changes, nothing secret is printed
    monkeypatch.setenv("ADMIN_PASSWORD", "  a-good-Pass9 \n")
    assert set_password.main(["researcher@example.org"]) == 0
    said = capsys.readouterr()
    stored = _stored_passwords(url)
    assert check_password_hash(stored["researcher@example.org"], "a-good-Pass9")
    assert not check_password_hash(stored["researcher@example.org"], "a-good-Pass8")
    assert stored["researcher@example.org"].startswith("pbkdf2:sha256:")
    assert stored["admin@example.com"] == before["admin@example.com"]
    assert admins() == {"admin@example.com": True, "researcher@example.org": False}  # no other field moved
    assert "was set from ADMIN_PASSWORD" in said.out
    for secret in ("a-good-Pass9", stored["researcher@example.org"]):
        assert secret not in said.out and secret not in said.err

    # the same value again (every later start of the server): nothing is written
    assert set_password.main(["researcher@example.org"]) == 0
    assert "nothing changed" in capsys.readouterr().out
    assert _stored_passwords(url) == stored

    # the account can come from ADMIN_EMAIL; a new value replaces the old one
    monkeypatch.setenv("ADMIN_EMAIL", "admin@example.com")
    monkeypatch.setenv("ADMIN_PASSWORD", "Another-one-7")
    assert set_password.main([]) == 0
    after = _stored_passwords(url)
    assert check_password_hash(after["admin@example.com"], "Another-one-7")
    assert after["researcher@example.org"] == stored["researcher@example.org"]


def test_set_password_prints_no_hash_when_the_database_refuses_the_write(accounts_db, capsys, monkeypatch):
    """The driver's error message lists the values of the statement, the new hash among them: only its kind is said."""
    from server.platform.persistence.db import db
    from server.scripts import set_password

    url, _ = accounts_db
    before = _stored_passwords(url)

    def refused():
        raise RuntimeError("UPDATE user SET password=? [parameters: ('pbkdf2:sha256:1$salt$feed', 'researcher')]")

    monkeypatch.setattr(db.session, "commit", refused, raising=False)
    monkeypatch.setenv("ADMIN_PASSWORD", "a-good-Pass9")
    assert set_password.main(["researcher@example.org"]) == 3
    said = capsys.readouterr()
    assert "the database refused the write (RuntimeError)" in said.err
    assert "pbkdf2" not in said.out + said.err and "a-good-Pass9" not in said.out + said.err
    monkeypatch.undo()
    assert _stored_passwords(url) == before


def test_set_password_runs_as_the_start_script_runs_it_and_the_stored_hash_matches_the_new_password(accounts_db):
    from werkzeug.security import check_password_hash

    url, _ = accounts_db
    env = dict(os.environ, DATABASE_URL=url, ADMIN_PASSWORD="Start-script-pass-1", ADMIN_EMAIL="researcher@example.org")
    done = subprocess.run([sys.executable, str(REPO / "server/scripts/set_password.py")],
                          cwd=str(REPO), env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "the password of researcher@example.org was set from ADMIN_PASSWORD" in done.stdout
    assert "Start-script-pass-1" not in done.stdout + done.stderr
    # the check the login route makes on the stored value (auth/routes.py, login_post)
    assert check_password_hash(_stored_passwords(url)["researcher@example.org"], "Start-script-pass-1")


def _password_block():
    text = (REPO / "server/docker-entrypoint.sh").read_text(encoding="utf-8")
    block = text[text.index('if [ -n "${ADMIN_PASSWORD:-}" ]; then'):]
    return text, block[:block.index("unset ADMIN_PASSWORD") + len("unset ADMIN_PASSWORD")]


def test_the_start_script_sets_the_password_only_when_the_variable_is_set():
    text, block = _password_block()
    assert "timeout 60 python /app/server/scripts/set_password.py" in block  # a step that hangs ends after a minute
    assert "ADMIN_PASSWORD}" not in block.replace('"${ADMIN_PASSWORD:-}"', "")  # the value is never echoed or passed
    # after the schema exists, before the server starts
    assert text.index("init_db.py") < text.index(block) < text.index("exec python -m gunicorn")


@pytest.mark.parametrize("variable, python_exit, called, warned", [
    ("secret-value", 0, True, False),   # set: the script runs
    ("secret-value", 1, True, True),    # the script fails: a warning, and the start goes on
    (None, 0, False, False),            # not set: the script is not called
])
def test_the_start_scripts_password_block_never_stops_the_start(tmp_path, variable, python_exit, called, warned):
    """The block itself, run by a shell as the start script runs it (set -eu), with stand-ins for python and timeout."""
    _, block = _password_block()
    marker = tmp_path / "called"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").write_text("#!/bin/sh\n: > '%s'\nexit %d\n" % (marker, python_exit), encoding="utf-8")
    (bin_dir / "timeout").write_text('#!/bin/sh\nshift\nexec "$@"\n', encoding="utf-8")  # macOS has no timeout
    for stand_in in bin_dir.iterdir():
        stand_in.chmod(0o755)
    env = {"PATH": "%s:%s" % (bin_dir, os.environ.get("PATH", "/usr/bin:/bin"))}
    if variable is not None:
        env["ADMIN_PASSWORD"] = variable
    done = subprocess.run(["sh", "-eu", "-c", block + '\necho "after=${ADMIN_PASSWORD-gone}"'],
                          env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "after=gone"  # the server process does not carry the password
    assert marker.exists() is called
    assert ("WARNING" in done.stderr) is warned
    assert "secret-value" not in done.stdout + done.stderr


# ---- the secret key ---------------------------------------------------------------------------------------------


def test_the_secret_key_is_never_one_written_in_the_repository(tmp_path, monkeypatch):
    from server.platform.app import resolve_secret_key

    monkeypatch.setenv("APP_SECRET_KEY", "an explicit key")
    assert resolve_secret_key(tmp_path) == "an explicit key"
    assert not (tmp_path / "secret_key").exists()
    for unset in ("", "change-me", "PASTE_A_RANDOM_STRING_HERE"):  # a placeholder printed in the repository counts as unset
        monkeypatch.setenv("APP_SECRET_KEY", unset)
        first = resolve_secret_key(tmp_path)
        assert len(first) == 64 and resolve_secret_key(tmp_path) == first  # made once, kept across restarts
        assert (tmp_path / "secret_key").read_text() == first
        assert oct((tmp_path / "secret_key").stat().st_mode & 0o777) == "0o600"
    monkeypatch.delenv("APP_SECRET_KEY")
    assert resolve_secret_key(tmp_path) == first
