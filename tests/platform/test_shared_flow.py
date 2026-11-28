"""Tests for shared participant flow routes (start, join, finish, export)."""

import json
from datetime import datetime
from io import BytesIO


def _seed_steering_study(db):
    from server.platform.persistence.base_models import Participation, User, UserStudy

    user = User(email="admin@example.com", password="x", authenticated=True, admin=True)
    study = UserStudy(
        creator=user.email,
        guid="shared-flow-guid",
        parent_plugin="sae_steering",
        settings=json.dumps(
            {
                "dataset": "ml-32m-filtered",
                "models": [
                    {
                        "id": "approach_a",
                        "name": "Approach A",
                        "base": "elsa",
                        "sae": "TopKSAE-1024",
                        "steering_mode": "both",
                        "enabled_modalities": ["sliders", "text", "reset"],
                    },
                    {
                        "id": "approach_b",
                        "name": "Approach B",
                        "base": "elsa",
                        "sae": "TopKSAE-1024",
                        "steering_mode": "toggles",
                        "enabled_modalities": ["toggles", "reset"],
                    },
                ],
                "comparison_mode": "sequential",
                "randomize_approach_order": False,
            }
        ),
        time_created=datetime.utcnow(),
        active=True,
        initialized=True,
    )
    db.session.add(user)
    db.session.add(study)
    db.session.flush()

    participation = Participation(
        participant_email="participant@example.com",
        user_study_id=study.id,
        time_joined=datetime.utcnow(),
        uuid="participant-uuid",
        language="en",
    )
    db.session.add(participation)
    db.session.commit()
    return study, participation


def test_utils_blueprint_and_interaction_routes_registered(test_app):
    app, _ = test_app
    endpoints = set(app.url_map._rules_by_endpoint)

    assert {
        "utils.results",
        "utils.join",
        "utils.preference_elicitation",
        "utils.finish",
        "utils.final_questionnaire",
        "utils.upload",
        "utils.changed_viewport",
        "utils.selected_item",
        "utils.deselected_item",
        "utils.loaded_page",
        "utils.on_input",
        "utils.on_message",
    }.issubset(endpoints)


def test_study_intro_renders_with_utils_continuation(app_ctx):
    app, db = app_ctx
    study, participation = _seed_steering_study(db)
    client = app.test_client()

    with client.session_transaction() as session:
        session["user_study_id"] = study.id
        session["participation_id"] = participation.id
        session["approach_order"] = [0, 1]
        session["current_phase"] = 0

    response = client.get("/sae_steering/study-intro")

    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "/utils/preference-elicitation" in body


def test_utils_upload_route_accepts_file(app_ctx, tmp_path, monkeypatch):
    """The create form's questionnaire upload: a logged-in researcher's (2026-11-28), stored under the plugin's
    uploads (here under tmp_path, never the repository's server/cache)."""
    import flask

    from server.platform.participant_flow import routes as flow_routes
    from server.platform.persistence.base_models import User

    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    monkeypatch.setattr(flow_routes, "get_abs_project_root_path", lambda: tmp_path)
    db.session.add(User(email="researcher@example.com", password="x", authenticated=True, admin=False))
    db.session.commit()

    def post(client, plugin_name="sae_steering"):
        flask.g.pop("_login_user", None)  # the test's outer app context caches the logged-in user
        return client.post(
            "/utils/upload",
            data={"plugin_name": plugin_name, "file": (BytesIO(b"hello"), "questionnaire.txt")},
            content_type="multipart/form-data",
        )

    assert post(app.test_client()).status_code == 401  # anonymous: nothing is written
    assert not (tmp_path / "cache").exists()

    client = app.test_client()
    with client.session_transaction() as s:
        s["_user_id"] = "researcher@example.com"
        s["_fresh"] = True
    response = post(client)

    assert response.status_code == 200
    name = response.get_json()["upload_name"]
    assert name.endswith("_questionnaire.txt")
    assert (tmp_path / "cache" / "sae_steering" / "uploads" / name).read_bytes() == b"hello"
    # the plugin name names a folder: never a path of the caller's choice
    for bad in ("../../static", "/tmp", "no-such-plugin"):
        assert post(client, bad).status_code == 400, bad
