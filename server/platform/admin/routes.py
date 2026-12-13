"""Administration endpoints: study list, study creation, DB backup, and exports.

Who may use what: server/platform/auth/access.py (a study's endpoints are for its creator and administrators; the
backup is for administrators; the rest needs a login). The legacy list endpoints of upstream EasyStudy
(/user-studies, /participations, /user-study-participants, /user-participated-user-studies, GET /user-study) were
removed on 2026-11-28: nothing used them and they listed every study or participation to any logged-in account.
"""

import datetime
import json
import secrets

import flask
import sqlalchemy
from flask_login import current_user

from server.platform.auth.access import (
    JSON,
    PAGE,
    admin_required,
    by_guid_arg,
    by_guid_query,
    by_id_arg,
    by_json_study_id,
    can_manage,
    is_admin,
    login_required_for,
    remember_disposal,
    study_required,
)
from server.platform.persistence.base_models import Participation, UserStudy
from server.platform.persistence.db import db
from server.platform.shared.common import gen_url_prefix
from server.scripts.backup_db import BackupError, create_backup_now

main = flask.Blueprint("main", __name__)


@main.route("/administration")
@login_required_for(PAGE)
def administration():
    return flask.render_template(
        "administration.html", current_user=getattr(current_user, "email", ""), is_admin=is_admin()
    )


@main.route("/administration/db-backup", methods=["GET"])
@admin_required(PAGE)
def administration_db_backup():
    """Create a fresh DB snapshot on demand and stream it back.

    Works in both local dev (SQLite copy) and any deployment with a Postgres
    ``DATABASE_URL`` (``pg_dump`` in the image). The handler reuses
    :func:`server.scripts.backup_db.create_backup_now`, so the on-disk
    snapshot is preserved (subject to ``KEEP_LAST`` rolling retention) and
    available for the CLI / external schedulers that prefer to call the
    script directly. Administrators only (it holds every study, participant and password hash).
    """
    try:
        latest = create_backup_now()
    except BackupError as exc:
        return (
            flask.jsonify(
                {
                    "error": "Failed to create DB backup.",
                    "detail": str(exc),
                }
            ),
            500,
        )

    return flask.send_file(
        str(latest),
        as_attachment=True,
        download_name=latest.name,
        mimetype="application/gzip",
    )


@main.route("/", methods=["GET"])
def index():
    if current_user.is_authenticated:
        return flask.redirect(flask.url_for("main.administration"))
    return flask.redirect(flask.url_for("auth.login"))


@main.route("/notify")
@study_required(PAGE, by_guid_query())
def notify():
    return flask.render_template("notify.html", guid=flask.request.args.get("guid"))


def get_loaded_plugins():
    """Return plugins that should appear in the admin "Available templates" table.

    A plugin is listed when it (1) registered a ``/<name>/create`` endpoint so
    a researcher can actually instantiate a study, and (2) did not opt out via
    ``PluginMetadata.hidden_from_admin``. The flag lets the platform keep
    internally-useful plugins (developer scaffolding such as ``emptytemplate``,
    or algorithm-wrapper helpers such as ``vae`` that are consumed by another
    plugin) loaded and routable without exposing them as a study type
    researchers can pick.
    """
    endpoints = {str(rule) for rule in flask.current_app.url_map.iter_rules()}
    plugin_contracts = flask.current_app.extensions.get("study_plugin_contracts", [])
    return [
        {
            "plugin_name": plugin.metadata.name,
            "plugin_description": plugin.metadata.description,
            "plugin_version": plugin.metadata.version,
            "create_url": f"/{plugin.metadata.name}/create",
        }
        for plugin in plugin_contracts
        if f"/{plugin.metadata.name}/create" in endpoints
        and not plugin.metadata.hidden_from_admin
    ]


def get_loaded_plugin_names():
    return {plugin["plugin_name"] for plugin in get_loaded_plugins()}


@main.route("/loaded-plugins")
@login_required_for(JSON)
def loaded_plugins():
    return get_loaded_plugins()


def _setup_lines(study):
    """What the steering plugin says a study was set up with (catalogue, step, goal), read from its stored settings;
    [] for another plugin's study or settings that cannot be read."""
    if study.parent_plugin != "sae_steering":
        return []
    try:
        from server.plugins.steering.study_presets import study_setup_lines

        return study_setup_lines(json.loads(study.settings or "{}"))
    except Exception:
        return []


@main.route("/existing-user-studies")
@login_required_for(JSON)
def existing_user_studies():
    """The studies of the logged-in account (an administrator: all)."""
    result = (
        db.session.query(UserStudy, sqlalchemy.func.count(Participation.participant_email))
        .outerjoin(Participation, UserStudy.id == Participation.user_study_id)
        .group_by(UserStudy.id)
        .all()
    )

    def filter_cond(study):
        return can_manage(study)

    return flask.jsonify(
        [
            {
                "id": study.id,
                "creator": study.creator,
                "guid": study.guid,
                "parent_plugin": study.parent_plugin,
                "settings": study.settings,
                "time_created": study.time_created,
                "participants": participant_count,
                "join_url": gen_user_study_invitation_url(study.parent_plugin, study.guid),
                "active": study.active,
                "initialized": study.initialized,
                "results": gen_user_study_results_url(study.parent_plugin, study.guid),
                "error": study.initialization_error,
                "setup_lines": _setup_lines(study),
            }
            for study, participant_count in result
            if filter_cond(study)
        ]
    )


def gen_user_study_url(guid):
    return f"/user-study/{guid}"


def gen_user_study_results_url(parent_plugin, guid):
    return f"/results/{parent_plugin}/{guid}"


def gen_user_study_invitation_url(parent_plugin, guid):
    return f"{gen_url_prefix()}/{parent_plugin}/join?guid={guid}"


@main.route("/results/<parent_plugin>/<guid>", methods=["GET"])
@study_required(PAGE, by_guid_arg())
def get_results(parent_plugin, guid):
    study = getattr(flask.g, "study", None)
    plugin = study.parent_plugin if study is not None else parent_plugin  # the study's own plugin
    try:
        url = flask.url_for(f"{plugin}.results", guid=guid)
    except Exception:
        url = flask.url_for("utils.results", guid=guid)
    return flask.redirect(url)


@main.route("/user-study/<id>", methods=["DELETE"])
@study_required(JSON, by_id_arg("id"), "Not found")
def delete_user_study(id):
    study_query = UserStudy.query.filter(UserStudy.id == id)
    study = study_query.first()
    if study is None:
        return "Not found", 404
    guid = study.guid
    parent_plugin = study.parent_plugin
    study_query.delete()
    db.session.commit()
    # the plugin's /dispose (the redirect) cleans up the study's files for the account that deleted it
    remember_disposal(parent_plugin, guid)
    return flask.redirect(flask.url_for(f"{parent_plugin}.dispose", guid=guid))


@main.route("/user-study-active", methods=["POST"])
@study_required(JSON, by_json_study_id("user_study_id"), "Not found")
def set_user_study_active():
    data = flask.request.get_json()
    user_study_id = data["user_study_id"]
    new_state = bool(data["active"])
    study = UserStudy.query.filter(UserStudy.id == user_study_id).first()
    if study is None:
        return "Not found", 404
    if not study.initialized:
        return "Cannot activate study that was not initialized yet", 500
    study.active = new_state
    db.session.commit()
    return "OK"


@main.route("/add-participant", methods=["POST"])
def add_participant():
    """The shared join page's (utils.join) participation; participant side, no login."""
    json_data = flask.request.get_json()
    user_study = UserStudy.query.filter(UserStudy.guid == json_data["user_study_guid"]).first()
    if not user_study:
        return "GUID not found", 404
    if not (user_study.initialized and user_study.active):
        # a closed study takes no new participants (the join page refuses it; this is its form's post)
        return "The study is closed", 403

    extra_data = {}
    if "PROLIFIC_PID" in flask.session:
        extra_data["PROLIFIC_PID"] = flask.session["PROLIFIC_PID"]
        extra_data["PROLIFIC_STUDY_ID"] = flask.session["PROLIFIC_STUDY_ID"]
        extra_data["PROLIFIC_SESSION_ID"] = flask.session["PROLIFIC_SESSION_ID"]

    participation = Participation(
        participant_email=json_data["user_email"],
        user_study_id=user_study.id,
        time_joined=datetime.datetime.utcnow(),
        time_finished=None,
        age_group=json_data["age_group"],
        gender=json_data["gender"],
        education=json_data["education"],
        ml_familiar=json_data["ml_familiar"],
        language=json_data["lang"],
        uuid=flask.session["uuid"],
        extra_data=json.dumps(extra_data),
    )
    db.session.add(participation)
    db.session.commit()

    flask.session["participation_id"] = participation.id
    flask.session["user_study_id"] = user_study.id
    flask.session["user_study_guid"] = json_data["user_study_guid"]
    return "OK"


@main.route("/create-user-study", methods=["POST"])
@login_required_for(JSON)
def create_user_study():
    guid = secrets.token_urlsafe(24)
    json_data = flask.request.get_json()

    if "parent_plugin" not in json_data:
        return "Bad Request - parent plugin was not specified", 400
    if json_data["parent_plugin"] not in get_loaded_plugin_names():
        return "Bad Request - invalid parent plugin", 400
    if "config" not in json_data:
        json_data["config"] = {}
    if json_data["parent_plugin"] == "sae_steering":
        from server.plugins.steering.study_config import config_errors

        problems = config_errors(json_data["config"])
        if problems:
            return " ".join(problems), 400

    study = UserStudy(
        creator=current_user.email,
        guid=guid,
        parent_plugin=json_data["parent_plugin"],
        settings=json.dumps(json_data["config"]),
        time_created=datetime.datetime.utcnow(),
        active=False,
        initialized=False,
        initialization_error=None,
    )
    db.session.add(study)
    db.session.commit()

    return flask.redirect(
        flask.url_for(
            f"{json_data['parent_plugin']}.initialize",
            continuation_url=flask.url_for("main.administration"),
            guid=guid,
        ),
        Response={"status": "success", "url": gen_user_study_url(guid)},
    )
