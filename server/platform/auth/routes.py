"""Login, signup, and logout endpoints for the administration UI.

Sign-up (2026-11-28, the author's rule) is open only while the database has no account at all (the first account
becomes the administrator) or when the server's environment sets ``EASYSTUDY_ALLOW_SIGNUP=1`` (development and the
QA scripts: scripts/run-dev.sh and the in-process harness set it; nothing that starts a production server does).
Otherwise GET /signup says in one sentence that sign-up is closed and POST is refused. An existing account becomes an
administrator with ``python -m server.scripts.make_admin <email>``.
"""

import os

import flask
from flask_login import current_user, login_user, logout_user
from werkzeug.security import check_password_hash, generate_password_hash

from server.platform.persistence.base_models import LoginForm, SignupForm, User
from server.platform.persistence.db import db

from .access import PAGE, is_local_address, login_required_for

auth = flask.Blueprint("auth", __name__)

#: the environment switch that opens sign-up on a database that already has accounts (development, QA only)
SIGNUP_SWITCH = "EASYSTUDY_ALLOW_SIGNUP"
SIGNUP_CLOSED = "Sign-up is closed on this server."


def no_account_yet() -> bool:
    return User.query.first() is None


def signup_open() -> bool:
    return os.environ.get(SIGNUP_SWITCH) == "1" or no_account_yet()


@auth.route("/login", methods=["POST"])
def login_post():
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.get(form.email.data)
        if user:
            if check_password_hash(user.password, form.password.data):
                user.authenticated = True
                db.session.add(user)
                db.session.commit()
                login_user(user, remember=True)
            else:
                return "Invalid username or password"

            next_url = flask.request.args.get("next")
            print(f"next={next_url}")
            if next_url and not is_local_address(next_url):  # only an address inside this app
                return flask.abort(400)

            return flask.redirect(next_url or flask.url_for("main.administration"))
        return "Invalid username or password"
    return "Invalid username or password"


@auth.route("/login")
def login():
    return flask.render_template(
        "login.html", authenticated=current_user.is_authenticated, signup_open=signup_open()
    )


@auth.route("/logout")
@login_required_for(PAGE)
def logout():
    user = current_user
    user.authenticated = False
    db.session.add(user)
    db.session.commit()
    logout_user()
    return flask.redirect(flask.url_for("auth.login"))


@auth.route("/signup")
def signup():
    return flask.render_template("signup.html", signup_open=signup_open(), closed_text=SIGNUP_CLOSED)


@auth.route("/signup", methods=["POST"])
def signup_post():
    if not signup_open():
        return SIGNUP_CLOSED, 403
    form = SignupForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data).first()
        if user:
            return "The user already exists"

        new_user = User(
            email=form.email.data,
            password=generate_password_hash(form.password.data),
            admin=no_account_yet(),  # the first account of a database is its administrator
        )
        db.session.add(new_user)
        db.session.commit()
        return flask.redirect(flask.url_for("auth.login"))
    print(form.errors)
    return "The password is too short"
