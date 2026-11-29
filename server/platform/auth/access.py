"""Who may use the researcher side (2026-11-28).

One rule for everything that belongs to a study (its results page and every endpoint behind it, every download, a
participant's journey, marking a participation, the preview as a participant, the event log's admin views, setting it
up, closing, reopening and deleting it, notify): its creator or an administrator (``User.admin``). Anyone else who is
logged in gets the answer a study that does not exist gets (404), never a hint that it exists; an anonymous visitor
is sent to the login page (pages) or gets 401 (JSON). Lists show one's own studies; an administrator sees all.

What every logged-in account may use (the administration page, creating a study, the create form and its helpers)
needs a login only; the database backup is for administrators only. The participant side needs no login and reads
only the participant's own session.

``LOGIN_DISABLED`` (flask-login's switch for tests) turns these checks off, as it turns off ``login_required``.
Every route the app registers is classified in tests/platform/test_access_control.py, which checks this rule with
real requests for an anonymous visitor, a participant, another researcher, the creator and an administrator.
"""

from __future__ import annotations

from functools import wraps
from typing import Callable, Optional

import flask
from flask import current_app, request
from is_safe_url import is_safe_url

PAGE = "page"  # an anonymous visitor is sent to the login page
JSON = "json"  # an anonymous visitor gets 401

#: the session key under which DELETE /user-study/<id> remembers the study it removed, so that the plugin's
#: /dispose (the redirect that follows) may clean up its files for the account that deleted it
PENDING_DISPOSE = "_dispose_after_delete"


def checks_off() -> bool:
    return bool(current_app.config.get("LOGIN_DISABLED"))


def account():
    """The logged-in account, or None (also in an app without a login manager)."""
    if getattr(current_app, "login_manager", None) is None:
        return None
    from flask_login import current_user

    user = current_user._get_current_object()
    return user if getattr(user, "is_authenticated", False) else None


def is_admin() -> bool:
    user = account()
    return bool(user is not None and getattr(user, "admin", False))


def can_manage(study) -> bool:
    """True when the logged-in account created ``study`` or is an administrator."""
    if study is None:
        return False
    if checks_off():
        return True
    user = account()
    if user is None:
        return False
    return bool(getattr(user, "admin", False)) or (study.creator is not None and study.creator == user.get_id())


def login_answer(kind: str):
    if kind == PAGE:
        target = request.full_path if request.query_string else request.path
        return flask.redirect(flask.url_for("auth.login", next=target))
    return flask.jsonify({"error": "login required"}), 401


def not_found_answer(kind: str, message: str = "Not found"):
    if kind == PAGE:
        flask.abort(404)  # the same page as any address that does not exist
    return flask.jsonify({"error": message}), 404


def login_required_for(kind: str):
    """Any logged-in account."""

    def decorate(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            if not checks_off() and account() is None:
                return login_answer(kind)
            return view(*args, **kwargs)

        wrapper.access = ("login", kind)
        return wrapper

    return decorate


def admin_required(kind: str):
    """Administrators only; any other logged-in account gets 404."""

    def decorate(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            if not checks_off():
                if account() is None:
                    return login_answer(kind)
                if not is_admin():
                    return not_found_answer(kind)
            return view(*args, **kwargs)

        wrapper.access = ("admin", kind)
        return wrapper

    return decorate


def study_required(kind: str, find: Callable[[dict], object], message: str = "Study not found"):
    """The study ``find(view_kwargs)`` returns, for its creator or an administrator; anyone else who is logged in
    gets the answer of a study that does not exist. The view finds the study in ``flask.g.study``."""

    def decorate(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            if checks_off():
                flask.g.study = find(kwargs)
                return view(*args, **kwargs)
            if account() is None:
                return login_answer(kind)
            study = find(kwargs)
            if not can_manage(study):
                return not_found_answer(kind, message)
            flask.g.study = study
            return view(*args, **kwargs)

        wrapper.access = ("study", kind)
        return wrapper

    return decorate


def remember_disposal(plugin: str, guid: str) -> None:
    pending = list(flask.session.get(PENDING_DISPOSE) or [])
    pending.append("%s:%s" % (plugin, guid))
    flask.session[PENDING_DISPOSE] = pending[-20:]


def dispose_required(plugin: str):
    """DELETE /<plugin>/dispose?guid=...: a plugin's clean-up of a study's files. Allowed right after the same
    account deleted the study (DELETE /user-study/<id> redirects here) and for the creator or an administrator of an
    existing study; anyone else who is logged in gets 404."""

    def decorate(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            if checks_off():
                return view(*args, **kwargs)
            if account() is None:
                return login_answer(JSON)
            guid = request.args.get("guid") or ""
            key = "%s:%s" % (plugin, guid)
            pending = list(flask.session.get(PENDING_DISPOSE) or [])
            if guid and key in pending:
                pending.remove(key)
                flask.session[PENDING_DISPOSE] = pending
                return view(*args, **kwargs)
            if not can_manage(study_by_guid(guid, plugin)):
                return not_found_answer(JSON, "Study not found")
            return view(*args, **kwargs)

        wrapper.access = ("study", JSON)
        return wrapper

    return decorate


# ---- finding the study a request is about ----------------------------------------------------------------------


def study_by_guid(guid, plugin: Optional[str] = None):
    from server.platform.persistence.base_models import UserStudy

    if not guid or not isinstance(guid, str):
        return None
    query = UserStudy.query.filter(UserStudy.guid == guid)
    if plugin:
        query = query.filter(UserStudy.parent_plugin == plugin)
    return query.first()


def study_by_id(value):
    from server.platform.persistence.base_models import UserStudy
    from server.platform.persistence.db import db

    try:
        study_id = int(value)
    except (TypeError, ValueError):
        return None
    return db.session.get(UserStudy, study_id)


def by_guid_arg(plugin: Optional[str] = None):
    """The study named by the route's ``<guid>`` (of ``plugin``, when given)."""
    return lambda kwargs: study_by_guid(kwargs.get("guid"), plugin)


def by_guid_query(plugin: Optional[str] = None):
    """The study named by ``?guid=`` (of ``plugin``, when given)."""
    return lambda kwargs: study_by_guid(request.args.get("guid"), plugin)


def by_id_arg(name: str = "id"):
    return lambda kwargs: study_by_id(kwargs.get(name))


def by_json_study_id(key: str = "user_study_id"):
    def find(kwargs):
        body = request.get_json(silent=True)
        return study_by_id(body.get(key)) if isinstance(body, dict) else None

    return find


def by_participation_arg(name: str = "participation_id", plugin: Optional[str] = None):
    """The study of the participation named by the route's ``<participation_id>``."""

    def find(kwargs):
        from server.platform.persistence.base_models import Participation
        from server.platform.persistence.db import db

        try:
            participation = db.session.get(Participation, int(kwargs.get(name)))
        except (TypeError, ValueError):
            return None
        if participation is None:
            return None
        study = study_by_id(participation.user_study_id)
        if study is None or (plugin and study.parent_plugin != plugin):
            return None
        return study

    return find


def is_local_address(url) -> bool:
    """True for an address inside this app: a path such as ``/sae_steering/on-joined?guid=x``. Never another host
    (``https://…``, ``//host``, ``/\\host``), and nothing with a backslash, a space or a control character (a
    browser drops tabs and newlines from an address, so ``/<tab>/host`` would become ``//host``)."""
    return bool(
        url
        and isinstance(url, str)
        and url.startswith("/")
        and not url.startswith("//")
        and "\\" not in url
        and not any(ord(c) <= 0x20 or ord(c) == 0x7F for c in url)
        and is_safe_url(url, set())
    )


def safe_continuation(url, default: Optional[str] = "/administration") -> Optional[str]:
    """``url`` when it is an address inside this app (is_local_address), else ``default`` (no open redirect)."""
    return url if is_local_address(url) else default
