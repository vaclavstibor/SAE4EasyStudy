"""Who may use each route (2026-11-28): the access rule of server/platform/auth/access.py, with real requests.

Every route the app registers (``app.url_map``) is classified in ``ROUTES`` below, so a route added later fails
``test_every_route_is_classified`` until someone decides who may use it. For every route and method the matrix sends
the same request as five callers on a small database (two researchers, one administrator, studies of the creator with
participations) and checks the answer of the route's class:

- ``anonymous``: a fresh browser;
- ``participant``: a participant's session (a participation of the creator's study), never logged in;
- ``other``: a logged-in researcher who did not create the study (and has a study of their own);
- ``creator``: the researcher who created the studies the requests are about;
- ``admin``: a logged-in administrator (``User.admin``) who created nothing.

Classes:

- PUBLIC: anyone, the same answer for everyone (health, static files, the login page);
- SIGNUP: sign-up, closed here (the database has accounts, no EASYSTUDY_ALLOW_SIGNUP): one sentence, and 403;
- PARTICIPANT: no login, and a researcher's login changes nothing (the status equals the anonymous visitor's);
  nobody is sent to the login page;
- RESEARCHER_PAGE / RESEARCHER_JSON: any logged-in account; anonymous and participant: the login page / 401;
- STUDY_PAGE / STUDY_JSON: the creator and the administrator; another researcher gets exactly (status and body) the
  answer of a study that does not exist; anonymous and participant: the login page / 401;
- ADMIN_PAGE: the administrator only; any other account 404; anonymous and participant: the login page.

Nothing here writes into the repository: the plugins' cache and uploads go to a temporary root, and the database
backup, the steering study's set-up and the VAE plugin's background process are stand-ins (the access in front of
them is what is tested). Runs without torch (the suite's uv command, qa/README.md).
"""

from __future__ import annotations

import datetime
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse

import pytest

REPO = Path(__file__).resolve().parents[2]

ANON, PART, OTHER, CREATOR, ADMIN = "anonymous", "participant", "other", "creator", "admin"
WHO = (ANON, PART, OTHER, CREATOR, ADMIN)
LOGGED_IN = (OTHER, CREATOR, ADMIN)
EMAIL = {OTHER: "other@example.org", CREATOR: "creator@example.org", ADMIN: "admin@example.org"}
MISSING = "no-such-study-guid"
MISSING_ID = 987654

PUBLIC, SIGNUP, PARTICIPANT = "public", "signup", "participant"
RESEARCHER_PAGE, RESEARCHER_JSON = "researcher-page", "researcher-json"
STUDY_PAGE, STUDY_JSON, ADMIN_PAGE = "study-page", "study-json", "admin-page"

PLUGIN_GUIDS = {
    "sae_steering": "study-of-creator",
    "fastcompare": "fastcompare-of-creator",
    "layoutshuffling": "layoutshuffling-of-creator",
    "emptytemplate": "emptytemplate-of-creator",
    "vae": "vae-of-creator",
}


# ---- the routes and their classes ------------------------------------------------------------------------------
# A study route's spec maps the target (the creator's study, or one that does not exist) to (url, body); its
# ``ok`` is the creator's and the administrator's status.

def _guid(t, plugin="sae_steering"):
    return t["guids"][plugin]


def study(kind, ok, url, body=None, method=None, fresh=False):
    return {"class": kind, "ok": ok, "url": url, "body": body, "method": method, "fresh": fresh}


def plain(kind, url, ok=None, body=None):
    return {"class": kind, "url": url, "ok": ok, "body": body}


ROUTES = {
    # public
    "healthz": plain(PUBLIC, "/healthz", 200),
    "static": plain(PUBLIC, "/static/study.css", 200),
    "eventlog.static": plain(PUBLIC, "/eventlog/static/eventlog.js", 200),
    "utils.static": plain(PUBLIC, "/utils/static/preference_elicitation.js", 200),
    "sae_steering.static": plain(PUBLIC, "/sae_steering/static/languages/en/en.json", 200),
    "layoutshuffling.static": plain(PUBLIC, "/layoutshuffling/static/compare_algorithms.js", 200),
    "auth.login": plain(PUBLIC, "/login", 200),
    "auth.login_post": plain(PUBLIC, "/login", 200),  # a form without a password: "Invalid username or password"
    "main.index": plain(PUBLIC, "/", 302),  # to the login page, or (logged in) to the administration
    "fastcompare.index": plain(PUBLIC, "/fastcompare/", 200),
    "fastcompare.health": plain(PUBLIC, "/fastcompare/health", 200),
    "layoutshuffling.get_num_to_select": plain(PUBLIC, "/layoutshuffling/num-to-select", 200),
    # sign-up (closed in this database)
    "auth.signup": plain(SIGNUP, "/signup", 200),
    "auth.signup_post": plain(SIGNUP, "/signup", 403),
    # researchers: any logged-in account (None: the handler's own answer, the same for every account)
    "main.administration": plain(RESEARCHER_PAGE, "/administration", 200),
    "auth.logout": plain(RESEARCHER_PAGE, "/logout", 302),
    "sae_steering.create": plain(RESEARCHER_PAGE, "/sae_steering/create", 200),
    "fastcompare.create": plain(RESEARCHER_PAGE, "/fastcompare/create", 200),
    "layoutshuffling.create": plain(RESEARCHER_PAGE, "/layoutshuffling/create", 200),
    "emptytemplate.create": plain(RESEARCHER_PAGE, "/emptytemplate/create", 200),
    "main.loaded_plugins": plain(RESEARCHER_JSON, "/loaded-plugins", 200),
    "main.existing_user_studies": plain(RESEARCHER_JSON, "/existing-user-studies", 200),
    "main.create_user_study": plain(RESEARCHER_JSON, "/create-user-study", 302,
                                    {"parent_plugin": "fastcompare", "config": {}}),
    "sae_steering.study_presets": plain(RESEARCHER_JSON, "/sae_steering/study-presets", 200),
    "sae_steering.available_datasets": plain(RESEARCHER_JSON, "/sae_steering/available-datasets", 200),
    "sae_steering.available_sae_models": plain(RESEARCHER_JSON, "/sae_steering/available-sae-models"),
    "sae_steering.available_steering_modes": plain(RESEARCHER_JSON, "/sae_steering/available-steering-modes", 200),
    "sae_steering.available_feature_selection_algorithms": plain(
        RESEARCHER_JSON, "/sae_steering/available-feature-selection-algorithms", 200),
    "sae_steering.available_neurons": plain(RESEARCHER_JSON, "/sae_steering/available-neurons", 200),
    "sae_steering.text_evidence_stats": plain(RESEARCHER_JSON, "/sae_steering/text-evidence-stats"),
    "utils.upload": plain(RESEARCHER_JSON, "/utils/upload", 400),  # logged in, but no file
    # the administrator only
    "main.administration_db_backup": plain(ADMIN_PAGE, "/administration/db-backup", 200),
    # a study's creator and administrators
    "main.get_results": study(STUDY_PAGE, 302, lambda t: "/results/sae_steering/%s" % _guid(t)),
    "main.notify": study(STUDY_PAGE, 200, lambda t: "/notify?guid=%s" % _guid(t)),
    "main.delete_user_study": study(STUDY_JSON, 302, lambda t: "/user-study/%s" % t["id"], fresh=True),
    "main.set_user_study_active": study(STUDY_JSON, 200, lambda t: "/user-study-active",
                                        body=lambda t: {"user_study_id": t["id"], "active": True}),
    "sae_steering.results": study(STUDY_PAGE, 200, lambda t: "/sae_steering/results?guid=%s" % _guid(t)),
    "sae_steering.fetch_results": study(STUDY_JSON, 200, lambda t: "/sae_steering/fetch-results/%s" % _guid(t)),
    "sae_steering.export_raw_data": study(STUDY_PAGE, 200, lambda t: "/sae_steering/export-raw/%s" % _guid(t)),
    "sae_steering.export_csv_data": study(STUDY_PAGE, 200, lambda t: "/sae_steering/export-csv/%s" % _guid(t)),
    "sae_steering.participant_journey": study(STUDY_JSON, 200, lambda t: "/sae_steering/journey/%s" % t["pid"]),
    # the study dashboard's data and the participant's page with its download (rebuild of 2026-11-28)
    "sae_steering.dashboard_data": study(STUDY_JSON, 200, lambda t: "/sae_steering/dashboard-data/%s" % _guid(t)),
    "sae_steering.participant_page": study(STUDY_PAGE, 200,
                                           lambda t: "/sae_steering/results/participant/%s" % t["pid"]),
    "sae_steering.participant_events": study(STUDY_PAGE, 200,
                                             lambda t: "/sae_steering/results/participant/%s/events" % t["pid"]),
    "sae_steering.flag_participation": study(STUDY_JSON, 200,
                                             lambda t: "/sae_steering/participation/%s/flag" % t["pid"],
                                             body=lambda t: {"flag": "test", "value": False}),
    "sae_steering.study_monitor_view": study(STUDY_JSON, 200, lambda t: "/sae_steering/study-monitor/%s" % _guid(t)),
    "sae_steering.initialize": study(
        STUDY_PAGE, 302, lambda t: "/sae_steering/initialize?guid=%s&continuation_url=/administration" % _guid(t)),
    "sae_steering.dispose": study(STUDY_JSON, 200, lambda t: "/sae_steering/dispose?guid=%s" % _guid(t)),
    "eventlog.admin_status": study(STUDY_JSON, 200, lambda t: "/eventlog/admin/status/%s" % _guid(t)),
    "eventlog.admin_export": study(STUDY_PAGE, 200, lambda t: "/eventlog/admin/export/%s" % _guid(t)),
    "utils.results": study(STUDY_PAGE, 200, lambda t: "/utils/results?guid=%s" % _guid(t)),
    "fastcompare.initialize": study(STUDY_PAGE, 302, lambda t: "/fastcompare/initialize?guid=%s" % _guid(t, "fastcompare")),
    "fastcompare.results": study(STUDY_PAGE, 200, lambda t: "/fastcompare/results?guid=%s" % _guid(t, "fastcompare")),
    "fastcompare.dispose": study(STUDY_JSON, 200, lambda t: "/fastcompare/dispose?guid=%s" % _guid(t, "fastcompare")),
    "layoutshuffling.initialize": study(
        STUDY_PAGE, 302, lambda t: "/layoutshuffling/initialize?guid=%s" % _guid(t, "layoutshuffling")),
    "layoutshuffling.results": study(
        STUDY_PAGE, 200, lambda t: "/layoutshuffling/results?guid=%s" % _guid(t, "layoutshuffling")),
    "layoutshuffling.dispose": study(
        STUDY_JSON, 200, lambda t: "/layoutshuffling/dispose?guid=%s" % _guid(t, "layoutshuffling")),
    "emptytemplate.initialize": study(
        STUDY_PAGE, 302, lambda t: "/emptytemplate/initialize?guid=%s" % _guid(t, "emptytemplate")),
    "emptytemplate.dispose": study(
        STUDY_JSON, 200, lambda t: "/emptytemplate/dispose?guid=%s" % _guid(t, "emptytemplate")),
    "vae.initialize": study(STUDY_PAGE, 302, lambda t: "/vae/initialize?guid=%s" % _guid(t, "vae")),
}

# the participant side: no login; the requests carry the creator's study's guid (the join links need it)
PARTICIPANT_ENDPOINTS = [
    "main.add_participant", "eventlog.ingest_events",
    "sae_steering.join", "sae_steering.on_joined", "sae_steering.study_intro", "sae_steering.show_features",
    "sae_steering.goal", "sae_steering.next_phase", "sae_steering._advance_phase", "sae_steering._complete_study",
    "sae_steering.finish_user_study", "sae_steering.get_initial_data", "sae_steering.item_search",
    "sae_steering.steering", "sae_steering.steering_interface", "sae_steering.adjust_features",
    "sae_steering.parse_text_steering", "sae_steering.clear_text_steering", "sae_steering.steering_suggestions",
    "sae_steering.apply_example_steering", "sae_steering.example_mark", "sae_steering.search_features",
    "sae_steering.approve_preferences", "sae_steering.log_movie_feedback", "sae_steering.log_ui_event",
    "sae_steering.reset_steering", "sae_steering.autosave",
    "utils.join", "utils.preference_elicitation", "utils.finish", "utils.movie_search", "utils.final_questionnaire",
    "utils.changed_viewport", "utils.selected_item", "utils.deselected_item", "utils.loaded_page", "utils.on_input",
    "utils.on_message",
    "layoutshuffling.join", "layoutshuffling.on_joined", "layoutshuffling.compare_algorithms",
    "layoutshuffling.refinement_feedback", "layoutshuffling.algorithm_feedback", "layoutshuffling.refine_results",
    "layoutshuffling.finish_user_study", "layoutshuffling.send_feedback",
    "fastcompare.join", "emptytemplate.join", "vae.join",
]
for _endpoint in PARTICIPANT_ENDPOINTS:
    ROUTES[_endpoint] = {"class": PARTICIPANT}

# the preview as a participant: the join link with ?preview=<approach index> (not a route of its own)
PREVIEW = study(STUDY_PAGE, 302, lambda t: "/sae_steering/join?guid=%s&preview=0" % _guid(t), method="GET")


# ---- the world -------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world(test_app, tmp_path_factory):
    from werkzeug.security import generate_password_hash

    from server.platform.admin import routes as admin_routes
    from server.platform.participant_flow import routes as flow_routes
    from server.platform.persistence.base_models import Participation, User, UserStudy
    from server.platform.shared import questionnaire_cache
    from server.plugins import vae
    from server.plugins.steering import paths
    from server.plugins.steering.routes import admin as steering_admin

    app, db = test_app
    root = tmp_path_factory.mktemp("root")
    shutil.copytree(REPO / "server" / "static" / "questionnairs", root / "static" / "questionnairs")
    (root / "secret.txt").write_text("a text file of the server", encoding="utf-8")
    backup = root / "backup.sql.gz"
    backup.write_bytes(b"backup")

    class NoProcess:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    mp = pytest.MonkeyPatch()
    mp.setattr(paths, "PLUGIN_ROOT", root)
    mp.setattr(questionnaire_cache, "get_abs_project_root_path", lambda: root)
    mp.setattr(flow_routes, "get_abs_project_root_path", lambda: root)
    mp.setattr(admin_routes, "create_backup_now", lambda: backup)
    mp.setattr(steering_admin, "long_initialization", lambda guid: None)
    mp.setattr(vae, "Process", NoProcess)
    mp.delenv("EASYSTUDY_ALLOW_SIGNUP", raising=False)
    saved = {k: app.config.get(k) for k in ("WTF_CSRF_ENABLED", "PROPAGATE_EXCEPTIONS", "LOGIN_DISABLED")}
    # CSRF is its own layer (test_csrf_still_guards_researcher_posts); a handler's error is a 500 here
    app.config.update(WTF_CSRF_ENABLED=False, PROPAGATE_EXCEPTIONS=False, LOGIN_DISABLED=False)

    conf = json.loads((REPO / "qa" / "configs" / "study_s_t_c.json").read_text(encoding="utf-8"))
    now = datetime.datetime.utcnow()
    with app.app_context():
        db.session.remove()
        db.drop_all()
        db.create_all()
        for who, email in EMAIL.items():
            db.session.add(User(email=email, password=generate_password_hash("password-1"), authenticated=True,
                                admin=(who == ADMIN)))
        studies = {}
        for plugin, guid in PLUGIN_GUIDS.items():
            studies[plugin] = UserStudy(creator=EMAIL[CREATOR], guid=guid, parent_plugin=plugin,
                                        settings=json.dumps(conf if plugin == "sae_steering" else {}),
                                        time_created=now, active=True, initialized=True)
            db.session.add(studies[plugin])
        db.session.add(UserStudy(creator=EMAIL[OTHER], guid="study-of-other", parent_plugin="sae_steering",
                                 settings=json.dumps(conf), time_created=now, active=True, initialized=True))
        db.session.flush()
        main = studies["sae_steering"]
        data = Participation(user_study_id=main.id, participant_email="5a9d64f5f6dfdd0001eaa73d", time_joined=now,
                             uuid="u-data", language="en",
                             extra_data=json.dumps({"channel": "prolific", "PROLIFIC_PID": "5a9d64f5f6dfdd0001eaa73d"}))
        own = Participation(user_study_id=main.id, participant_email="", time_joined=now, uuid="u-part",
                            language="en", extra_data=json.dumps({"channel": "direct", "participant_code": "D-1"}))
        db.session.add_all([data, own])
        db.session.commit()
        w = {"app": app, "db": db, "root": root, "id": main.id, "pid": data.id, "pid_part": own.id,
             "guids": dict(PLUGIN_GUIDS)}
        db.session.remove()
    yield w
    with app.app_context():
        db.session.remove()
        db.drop_all()
    app.config.update(saved)
    mp.undo()


def client_for(w, who):
    client = w["app"].test_client()
    with client.session_transaction() as s:
        if who in EMAIL:
            s["_user_id"] = EMAIL[who]
            s["_fresh"] = True
        if who == PART:
            s.update({"participation_id": w["pid_part"], "user_study_id": w["id"],
                      "user_study_guid": PLUGIN_GUIDS["sae_steering"], "uuid": "u-part"})
    return client


def send(w, who, method, url, body=None):
    """(status, Location, body) of one request as ``who``, in a fresh browser."""
    client = client_for(w, who)
    kwargs = {"json": body} if body is not None else {}
    resp = client.open(url, method=method, **kwargs)
    out = (resp.status_code, resp.headers.get("Location", ""), resp.get_data())
    resp.close()
    from server.platform.persistence.base_models import User

    with w["app"].app_context():  # /logout clears the account's login flag (for all its sessions): restore it
        User.query.update({"authenticated": True})
        w["db"].session.commit()
        w["db"].session.remove()
    return out


def fresh_study(w):
    """A throwaway study of the creator (for DELETE)."""
    import secrets

    from server.platform.persistence.base_models import UserStudy

    with w["app"].app_context():
        s = UserStudy(creator=EMAIL[CREATOR], guid="fresh-" + secrets.token_hex(6), parent_plugin="fastcompare",
                      settings="{}", time_created=datetime.datetime.utcnow(), active=True, initialized=True)
        w["db"].session.add(s)
        w["db"].session.commit()
        study_id = s.id
        w["db"].session.remove()
    return study_id


def target(w, real=True):
    if real:
        return {"guids": w["guids"], "id": w["id"], "pid": w["pid"]}
    return {"guids": {p: MISSING for p in PLUGIN_GUIDS}, "id": MISSING_ID, "pid": MISSING_ID}


def is_login_page(answer) -> bool:
    status, location, _ = answer
    url = urlparse(location)
    return status == 302 and url.path == "/login" and "next=" in url.query


def is_login_401(answer) -> bool:
    status, _, body = answer
    return status == 401 and b"login required" in body


def methods_of(app, endpoint):
    out = set()
    for rule in app.url_map.iter_rules():
        if rule.endpoint == endpoint:
            out |= rule.methods - {"HEAD", "OPTIONS"}
    return sorted(out)


def participant_url(app, endpoint, w):
    (rule,) = [r for r in app.url_map.iter_rules() if r.endpoint == endpoint]
    assert not rule.arguments, rule  # participant routes take no URL arguments
    return "%s?guid=%s" % (rule.rule, PLUGIN_GUIDS["sae_steering"])


# ---- the tests -------------------------------------------------------------------------------------------------


def test_every_route_is_classified(test_app):
    app, _ = test_app
    registered = {rule.endpoint for rule in app.url_map.iter_rules()}
    unclassified = registered - set(ROUTES)
    stale = set(ROUTES) - registered
    assert not unclassified, "classify these routes in ROUTES (who may use them?): %s" % sorted(unclassified)
    assert not stale, "these classified routes no longer exist: %s" % sorted(stale)


def _check_study_route(w, name, spec):
    kind = spec["class"]
    refused = is_login_page if kind == STUDY_PAGE else is_login_401
    for (method,) in [(spec["method"],)] if spec["method"] else [(m,) for m in methods_of(w["app"], name)]:
        answers = {}
        for who in WHO:
            t = target(w)
            if spec["fresh"]:
                t["id"] = fresh_study(w)
            body = spec["body"](t) if spec["body"] else None
            answers[who] = send(w, who, method, spec["url"](t), body)
        missing_t = target(w, real=False)
        missing_body = spec["body"](missing_t) if spec["body"] else None
        missing = send(w, OTHER, method, spec["url"](missing_t), missing_body)
        for who in (ANON, PART):
            assert refused(answers[who]), (name, method, who, answers[who][:2])
        assert missing[0] == 404, (name, method, "a study that does not exist", missing[:2])
        assert answers[OTHER][0] == 404 and answers[OTHER][2] == missing[2], (
            name, method, "another researcher must get the answer of a study that does not exist",
            answers[OTHER][:2], answers[OTHER][2][:200], missing[2][:200])
        for who in (CREATOR, ADMIN):
            assert answers[who][0] == spec["ok"], (name, method, who, answers[who][:2], answers[who][2][:300])


@pytest.mark.parametrize("name", sorted(ROUTES))
def test_access_matrix(world, name):
    w, spec = world, ROUTES[name]
    kind = spec["class"]
    if kind in (STUDY_PAGE, STUDY_JSON):
        _check_study_route(w, name, spec)
        return
    for method in methods_of(w["app"], name):
        if kind == PARTICIPANT:
            url, body = participant_url(w["app"], name, w), ({} if method in ("POST", "PUT", "DELETE") else None)
        else:
            url, body = spec["url"], spec["body"]
            if body is None and method == "POST" and name != "auth.signup_post":
                body = {}
        answers = {who: send(w, who, method, url, body) for who in WHO}
        if kind == PUBLIC:
            for who in WHO:
                assert answers[who][0] == spec["ok"], (name, method, who, answers[who][:2])
            if name == "main.index":
                assert all(urlparse(answers[who][1]).path == "/login" for who in (ANON, PART))
                assert all(urlparse(answers[who][1]).path == "/administration" for who in LOGGED_IN)
        elif kind == SIGNUP:
            for who in WHO:
                assert answers[who][0] == spec["ok"], (name, method, who, answers[who][:2])
                assert b"Sign-up is closed on this server." in answers[who][2], (name, who)
        elif kind == PARTICIPANT:
            for who in WHO:
                assert not is_login_page(answers[who]) and not is_login_401(answers[who]), (name, method, who)
            statuses = {who: answers[who][0] for who in (ANON, OTHER, CREATOR, ADMIN)}
            assert len(set(statuses.values())) == 1, (name, method, "a login must change nothing here", statuses)
        elif kind in (RESEARCHER_PAGE, RESEARCHER_JSON, ADMIN_PAGE):
            refused = is_login_page if kind in (RESEARCHER_PAGE, ADMIN_PAGE) else is_login_401
            for who in (ANON, PART):
                assert refused(answers[who]), (name, method, who, answers[who][:2])
            allowed = LOGGED_IN if kind != ADMIN_PAGE else (ADMIN,)
            for who in allowed:
                assert not refused(answers[who]) and answers[who][0] not in (401, 403, 404), (
                    name, method, who, answers[who][:2])
                if spec["ok"] is not None:
                    assert answers[who][0] == spec["ok"], (name, method, who, answers[who][:2], answers[who][2][:300])
            assert len({answers[who][0] for who in allowed}) == 1, (name, method, {w_: answers[w_][0] for w_ in allowed})
            if kind == ADMIN_PAGE:
                for who in (OTHER, CREATOR):
                    assert answers[who][0] == 404, (name, method, who, answers[who][:2])
        else:  # pragma: no cover
            raise AssertionError("unknown class %s" % kind)


def test_preview_as_participant_is_the_creators_and_the_administrators(world):
    _check_study_route(world, "sae_steering.join[preview]", PREVIEW)


def test_lists_show_ones_own_studies_and_an_administrator_all(world):
    from server.platform.persistence.base_models import UserStudy

    with world["app"].app_context():
        by_creator = {}
        for s in UserStudy.query.all():
            by_creator.setdefault(s.creator, set()).add(s.guid)
        everything = {s.guid for s in UserStudy.query.all()}
    for who in LOGGED_IN:
        status, _, body = send(world, who, "GET", "/existing-user-studies")
        listed = {row["guid"] for row in json.loads(body)}
        assert status == 200
        assert listed == (everything if who == ADMIN else by_creator.get(EMAIL[who], set())), who
    assert "study-of-other" in by_creator[EMAIL[OTHER]] and PLUGIN_GUIDS["sae_steering"] not in by_creator[EMAIL[OTHER]]


def test_another_researcher_cannot_close_delete_flag_or_reopen_a_study(world):
    """The holes of the study's lifecycle, one by one: the state is unchanged after each refused request."""
    from server.platform.persistence.base_models import Participation, UserStudy

    def state():
        with world["app"].app_context():
            s = UserStudy.query.filter_by(guid=PLUGIN_GUIDS["sae_steering"]).first()
            p = world["db"].session.get(Participation, world["pid"])
            return s is not None, s.active, s.initialized, p.extra_data

    before = state()
    sid, pid, guid = world["id"], world["pid"], PLUGIN_GUIDS["sae_steering"]
    for who in (OTHER, ANON, PART):
        assert send(world, who, "POST", "/user-study-active", {"user_study_id": sid, "active": False})[0] in (401, 404)
        assert send(world, who, "DELETE", "/user-study/%s" % sid)[0] in (401, 404)
        assert send(world, who, "POST", "/sae_steering/participation/%s/flag" % pid,
                    {"flag": "withdrawn", "value": True})[0] in (401, 404)
        assert send(world, who, "DELETE", "/sae_steering/dispose?guid=%s" % guid)[0] in (401, 404)
    assert state() == before
    # closing the study, then an initialize of another plugin with its guid (was open to anyone): it stays closed
    assert send(world, CREATOR, "POST", "/user-study-active", {"user_study_id": sid, "active": False})[0] == 200
    for who in WHO:
        for plugin in ("fastcompare", "layoutshuffling", "vae", "emptytemplate"):
            send(world, who, "GET", "/%s/initialize?guid=%s" % (plugin, guid))
        if who != CREATOR and who != ADMIN:
            send(world, who, "GET", "/sae_steering/initialize?guid=%s" % guid)
    assert state()[1] is False
    assert send(world, CREATOR, "POST", "/user-study-active", {"user_study_id": sid, "active": True})[0] == 200


def test_delete_then_dispose_is_for_the_account_that_deleted(world):
    """DELETE /user-study/<id> removes the row and redirects to the plugin's /dispose, which may clean up the study's
    files once for the account that deleted it; nobody else can dispose of a deleted (or another's) study."""
    from server.platform.persistence.base_models import UserStudy

    study_id = fresh_study(world)
    with world["app"].app_context():
        guid = world["db"].session.get(UserStudy, study_id).guid
    client = client_for(world, CREATOR)
    resp = client.delete("/user-study/%s" % study_id)
    assert resp.status_code == 302 and "/fastcompare/dispose?guid=%s" % guid in resp.headers["Location"]
    with world["app"].app_context():
        assert world["db"].session.get(UserStudy, study_id) is None
    other = client_for(world, OTHER)
    assert other.delete("/fastcompare/dispose?guid=%s" % guid).status_code == 404
    assert client.delete("/fastcompare/dispose?guid=%s" % guid).status_code == 200  # the redirect's request
    assert client.delete("/fastcompare/dispose?guid=%s" % guid).status_code == 404  # once


def test_a_participant_cannot_read_server_files_through_the_questionnaire_name(world):
    """/utils/final-questionnaire?questionnaire_file=... named any text file of the server with ../ (fixed
    2026-11-28: a questionnaire is a file name, never a path); the study's own questionnaire still shows."""
    # the study's questionnaire folder exists on a running server (its set-up made it), so ../ resolves from it
    (world["root"] / "cache" / "sae_steering" / PLUGIN_GUIDS["sae_steering"]).mkdir(parents=True, exist_ok=True)
    for name in ("../../../secret.txt", "..%2F..%2F..%2Fsecret.txt", "/etc/hostname", "..\\..\\..\\secret.txt"):
        status, _, body = send(world, PART, "GET", "/utils/final-questionnaire?questionnaire_file=%s" % name)
        assert status == 404 and b"a text file of the server" not in body, name
    status, _, body = send(world, PART, "GET", "/utils/final-questionnaire?questionnaire_file="
                           "sae_interface_study_block_questionnaire.html&continuation_url=/x")
    assert status == 200 and b'name="g1_goal_met"' in body


def test_the_shared_join_form_refuses_a_closed_study(world):
    """POST /add-participant (the shared join page's form) created participations in a closed study."""
    from server.platform.persistence.base_models import Participation

    sid = world["id"]
    payload = {"user_study_guid": PLUGIN_GUIDS["sae_steering"], "user_email": "", "age_group": None, "gender": None,
               "education": None, "ml_familiar": None, "lang": "en"}

    def joined_by(code):
        client = world["app"].test_client()
        with client.session_transaction() as s:
            s["uuid"] = code
        return client.post("/add-participant", json=payload).status_code

    with world["app"].app_context():
        before = Participation.query.count()
    assert send(world, CREATOR, "POST", "/user-study-active", {"user_study_id": sid, "active": False})[0] == 200
    assert joined_by("u-closed") == 403
    with world["app"].app_context():
        assert Participation.query.count() == before
    assert send(world, CREATOR, "POST", "/user-study-active", {"user_study_id": sid, "active": True})[0] == 200
    assert joined_by("u-open") == 200


def test_the_backup_link_is_shown_to_administrators_only(world):
    for who in LOGGED_IN:
        _, _, body = send(world, who, "GET", "/administration")
        assert (b"/administration/db-backup" in body) == (who == ADMIN), who


def test_the_raw_export_with_identifiers_stays_for_administrators(world):
    url = "/eventlog/admin/export/%s?raw=1" % PLUGIN_GUIDS["sae_steering"]
    assert send(world, CREATOR, "GET", url)[0] == 403
    assert send(world, ADMIN, "GET", url)[0] == 200
    assert send(world, OTHER, "GET", url)[0] == 404


def test_csrf_still_guards_researcher_posts(world):
    app = world["app"]
    app.config["WTF_CSRF_ENABLED"] = True
    try:
        status, _, body = send(world, CREATOR, "POST", "/user-study-active",
                               {"user_study_id": world["id"], "active": True})
        assert status == 400 and b"CSRF" in body
    finally:
        app.config["WTF_CSRF_ENABLED"] = False
