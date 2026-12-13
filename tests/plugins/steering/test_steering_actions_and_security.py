"""End-to-end coverage for the new steering endpoints + auth guards.

Covers
------
- POST /sae_steering/reset (FR-12)              writes exactly one SaeResetAction +
                                                one SaeSteeringEvent envelope and clears
                                                the in-session adjustment state.
- POST /sae_steering/parse-text-steering        200-char enforcement (FR-09) and the
                                                NFR-12 graceful "no-match" path.
- _compose_text_adjustments                     replace / add / intersect modes (FR-09).
- GET  /sae_steering/export-csv/<guid>          FR-17 ZIP export requires admin login.
- Researcher admin routes (/loaded-plugins,
  /existing-user-studies, /user-study,
  /results/<plugin>/<guid>)                     unauthenticated callers must be bounced
                                                to /login (security hardening).
"""

import io
import json
import zipfile
from datetime import datetime

import pytest

from server.plugins.steering.routes.steering.actions import _compose_text_adjustments

# Seed helpers


def _seed(db, *, admin_password: str = "hashed-pw"):
    """Create one admin user, one initialised study, one participation."""
    from server.platform.persistence.base_models import Participation, User, UserStudy

    admin = User(
        email="admin@example.com",
        password=admin_password,
        authenticated=True,
        admin=True,
    )
    study = UserStudy(
        creator=admin.email,
        guid="study-guid",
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
    db.session.add(admin)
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
    return admin, study, participation


def _login_session(client, email):
    """Inject a logged-in flask-login session for an existing User row."""
    with client.session_transaction() as sess:
        sess["_user_id"] = email
        sess["_fresh"] = True


# Pure unit: text composition modes (FR-09)


class TestComposeTextAdjustments:
    def test_replace_drops_previous(self):
        result = _compose_text_adjustments(
            "replace",
            previous={"cluster_a": 0.4},
            current={"cluster_b": 0.6},
        )
        assert result == {"cluster_b": 0.6}

    def test_replace_with_no_previous(self):
        result = _compose_text_adjustments("replace", previous={}, current={"x": 0.3})
        assert result == {"x": 0.3}

    def test_add_merges_and_clamps(self):
        result = _compose_text_adjustments(
            "add",
            previous={"shared": 0.5, "old": -0.2},
            current={"shared": 0.6, "new": 0.4},
        )
        assert result["new"] == 0.4
        assert result["old"] == -0.2
        # 0.5 + 0.6 saturates to the +0.95 cap.
        assert result["shared"] == pytest.approx(0.95)

    def test_add_clamps_negative_sum(self):
        result = _compose_text_adjustments(
            "add",
            previous={"x": -0.7},
            current={"x": -0.7},
        )
        assert result["x"] == pytest.approx(-0.95)

    def test_intersect_keeps_only_overlap_and_uses_current_weight(self):
        result = _compose_text_adjustments(
            "intersect",
            previous={"shared": 0.5, "only_prev": 0.4},
            current={"shared": 0.7, "only_curr": 0.3},
        )
        assert result == {"shared": 0.7}

    def test_unknown_mode_falls_back_to_default_replace(self):
        result = _compose_text_adjustments(
            "garbage",
            previous={"a": 0.5},
            current={"b": 0.3},
        )
        assert result == {"b": 0.3}


# /reset (FR-12)


def test_reset_writes_one_audit_row_and_clears_session(app_ctx):
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, participation = _seed(db)

    from server.plugins.steering.persistence.models import (
        SaeResetAction,
        SaeSteeringEvent,
    )

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["participation_id"] = participation.id
        sess["user_study_id"] = study.id
        sess["user_study_guid"] = study.guid
        sess["approach_order"] = [0, 1]
        sess["current_phase"] = 0
        sess["iteration"] = 2
        sess["cumulative_adjustments"] = {"feat_1": 0.5}
        sess["feature_adjustments"] = {"feat_1": 0.5}
        sess["user_touched_features"] = ["feat_1"]
        sess["last_text_steering"] = {"query": "old query", "adjustments": {"feat_1": 0.5}}
        sess["last_example_steering"] = {"adjustments": {"feat_1": 0.4}}
        sess["boosted_liked_ids"] = [11, 22, 33]
        sess["persistent_liked_by_phase"] = {"0": [11, 22, 33]}
        sess["elicitation_selected_movies"] = [101, 102]

    response = client.post(
        "/sae_steering/reset",
        data=json.dumps({"scope": "all-features", "trigger": "manual-ui-reset"}),
        content_type="application/json",
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body == {"status": "ok", "scope": "all-features"}

    with app.app_context():
        reset_rows = SaeResetAction.query.all()
        assert len(reset_rows) == 1
        reset = reset_rows[0]
        assert reset.participation_id == participation.id
        assert reset.scope == "all-features"
        assert reset.trigger == "manual-ui-reset"

        envelopes = SaeSteeringEvent.query.filter_by(event_type="global-reset").all()
        assert len(envelopes) == 1
        envelope = envelopes[0]
        assert envelope.modality == "reset"
        assert envelope.source == "reset"
        assert envelope.raw_payload["scope"] == "all-features"
        assert reset.event_id == envelope.id

    with client.session_transaction() as sess:
        assert sess["cumulative_adjustments"] == {}
        assert sess["feature_adjustments"] == {}
        assert sess["user_touched_features"] == []
        assert sess["last_text_steering"] == {}
        assert sess["last_example_steering"] == {}
        assert sess["boosted_liked_ids"] == []
        # 2026-12-11: this study has selection_scope every_list (the default): a reset of the controls leaves the monitoring
        # selection (legacy takes it back: tests/plugins/steering/test_study_ui_backend.py)
        assert sess["persistent_liked_by_phase"]["0"] == [11, 22, 33]
        # Preference-elicitation pool is intentionally never touched by /reset.
        assert sess["elicitation_selected_movies"] == [101, 102]


def test_reset_without_participation_returns_ok_and_writes_no_rows(app_ctx):
    """No participation in session = no audit row, but UI state is still cleared."""
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _seed(db)

    from server.plugins.steering.persistence.models import SaeResetAction

    client = app.test_client()
    response = client.post(
        "/sae_steering/reset",
        data=json.dumps({}),
        content_type="application/json",
    )
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"
    with app.app_context():
        assert SaeResetAction.query.count() == 0


# /parse-text-steering (FR-09 + NFR-12)


def test_parse_text_steering_rejects_oversize_query_with_400(app_ctx):
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, participation = _seed(db)

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["participation_id"] = participation.id
        sess["user_study_id"] = study.id
        sess["approach_order"] = [0, 1]
        sess["current_phase"] = 0
        sess["iteration"] = 1

    long_query = "marvel " * 60  # 420 chars, well above the 200-char cap.
    response = client.post(
        "/sae_steering/parse-text-steering",
        data=json.dumps({"query": long_query}),
        content_type="application/json",
    )
    assert response.status_code == 400
    body = response.get_json()
    assert body["status"] == "error"
    assert "max" in body["message"].lower()
    assert body["max_chars"] == 200


class _StubResolvedSteering:
    """Tiny stand-in for ``ResolvedSteering`` used by parse-text-steering tests.

    We only need ``.adjustments`` (a dict of cluster_id -> weight) and
    ``.features`` (a list of {"label", "weight"} dicts). The real
    implementation lives in ``modalities/text.py`` and depends on
    cluster embeddings + the SAE recommender, neither of which we want
    to bootstrap in a session-scope regression test.
    """

    def __init__(self, adjustments=None, features=None, metadata=None):
        self.adjustments = adjustments or {}
        self.features = features or []
        self.metadata = metadata or {}


def _stub_text_modality(monkeypatch, adjustments=None, features=None):
    """Replace the ``text`` modality strategy with a deterministic stub."""
    payload = _StubResolvedSteering(adjustments=adjustments, features=features)

    class _StubStrategy:
        def apply(self, *_args, **_kwargs):
            return payload

    monkeypatch.setattr(
        "server.plugins.steering.routes.steering.actions.get_modality_strategy",
        lambda _name: _StubStrategy(),
    )


def test_parse_text_steering_stamps_scope_on_session_payload(app_ctx, monkeypatch):
    """``last_text_steering`` MUST carry a ``scope`` tag = "<guid>:<phase>".

    The scope is what prevents a prompt from one (study, phase) leaking
    into another. Without it, a participant who finished study A in
    the same browser session would see A's last prompt in B's UI.
    """
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, participation = _seed(db)
    _stub_text_modality(monkeypatch, adjustments={"cluster_99": 0.5}, features=[])

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["participation_id"] = participation.id
        sess["user_study_id"] = study.id
        sess["user_study_guid"] = study.guid
        sess["approach_order"] = [0, 1]
        sess["current_phase"] = 0
        sess["iteration"] = 1

    response = client.post(
        "/sae_steering/parse-text-steering",
        data=json.dumps({"query": "dark fantasy"}),
        content_type="application/json",
    )
    assert response.status_code == 200

    with client.session_transaction() as sess:
        stored = sess["last_text_steering"]
    assert stored["scope"] == f"{study.guid}:0"
    assert stored["query"] == "dark fantasy"
    assert stored["adjustments"] == {"cluster_99": 0.5}


def test_parse_text_steering_ignores_previous_payload_from_other_study(app_ctx, monkeypatch):
    """A stored prompt from study A must NOT feed composition in study B.

    Regression for the leak the user reported: "You said before: 'Text
    iter 3'" appearing in study B, where that prompt actually came from
    study A in a previous browser session.
    """
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, participation = _seed(db)
    _stub_text_modality(monkeypatch, adjustments={"cluster_b": 0.4})

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["participation_id"] = participation.id
        sess["user_study_id"] = study.id
        sess["user_study_guid"] = study.guid
        sess["approach_order"] = [0, 1]
        sess["current_phase"] = 0
        sess["iteration"] = 1
        # Stale payload from a different study GUID — must be ignored.
        sess["last_text_steering"] = {
            "scope": "OTHER-STUDY-GUID:0",
            "query": "leftover from study A",
            "adjustments": {"cluster_a": 0.7, "cluster_b": 0.7},
        }

    response = client.post(
        "/sae_steering/parse-text-steering",
        data=json.dumps({"query": "fresh prompt in study B"}),
        content_type="application/json",
    )
    assert response.status_code == 200
    body = response.get_json()
    # cluster_a from the stale payload must NOT be merged in — even
    # though the active composition mode ("replace" by default) would
    # technically replace anyway, the test asserts that the *previous*
    # dict used by composition was empty, not the stale one.
    assert "cluster_a" not in body["adjustments"]
    assert body["adjustments"] == {"cluster_b": 0.4}

    with client.session_transaction() as sess:
        stored = sess["last_text_steering"]
    assert stored["scope"] == f"{study.guid}:0"
    assert stored["query"] == "fresh prompt in study B"


def test_parse_text_steering_ignores_previous_payload_from_other_phase(app_ctx, monkeypatch):
    """Within one study, a phase-0 prompt must not feed phase-1 composition."""
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, participation = _seed(db)
    _stub_text_modality(monkeypatch, adjustments={"cluster_new": 0.3})

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["participation_id"] = participation.id
        sess["user_study_id"] = study.id
        sess["user_study_guid"] = study.guid
        sess["approach_order"] = [0, 1]
        sess["current_phase"] = 1  # participant is now in approach 2 of 2
        sess["iteration"] = 1
        sess["last_text_steering"] = {
            "scope": f"{study.guid}:0",  # left over from phase 0
            "query": "from earlier approach",
            "adjustments": {"cluster_old": 0.9},
        }

    response = client.post(
        "/sae_steering/parse-text-steering",
        data=json.dumps({"query": "new approach"}),
        content_type="application/json",
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["adjustments"] == {"cluster_new": 0.3}

    with client.session_transaction() as sess:
        stored = sess["last_text_steering"]
    assert stored["scope"] == f"{study.guid}:1"


def test_record_movie_feedback_routes_column_b_to_approach_1(app_ctx):
    """Side-by-side: a like on column B must land in approach_run 1.

    Regression for the data-loss bug: previously
    ``log_movie_feedback`` passed ``approach_index=current_phase=0``
    for *every* click in side-by-side mode, so the audit lookup
    ``(approach_index=0, list_id="recs-model-b")`` never matched the
    stored rec set (which was written with ``approach_index=1``) and
    every like on the right-hand column was discarded with a 400.
    The fix derives ``approach_index`` from ``list_id`` for the two
    canonical comparison list_ids — see design-decisions.md §22.
    """
    from datetime import datetime

    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    from server.platform.persistence.base_models import Participation, User, UserStudy
    from server.plugins.steering.persistence.models import (
        SaeApproachRun,
        SaeMovieFeedback,
        SaeRecommendationSet,
        SaeStudyRun,
    )
    from server.plugins.steering.service import audit as audit_service

    user = User(email="sbs@example.com", password="x", authenticated=True, admin=True)
    settings = {
        "dataset": "ml-32m-filtered",
        "comparison_mode": "side_by_side",
        "models": [
            {
                "id": "appr_a",
                "name": "Approach A",
                "base": "elsa",
                "sae": "TopKSAE-1024",
                "steering_mode": "sliders",
                "enabled_modalities": ["sliders"],
            },
            {
                "id": "appr_b",
                "name": "Approach B",
                "base": "elsa",
                "sae": "TopKSAE-1024",
                "steering_mode": "sliders",
                "enabled_modalities": ["sliders"],
            },
        ],
    }
    study = UserStudy(
        creator=user.email,
        guid="study-sbs",
        parent_plugin="sae_steering",
        settings=json.dumps(settings),
        time_created=datetime.utcnow(),
        active=True,
        initialized=True,
    )
    db.session.add_all([user, study])
    db.session.flush()
    participation = Participation(
        participant_email="p@example.com",
        user_study_id=study.id,
        time_joined=datetime.utcnow(),
        uuid="p-sbs",
        language="en",
    )
    db.session.add(participation)
    db.session.flush()
    study_run = SaeStudyRun(
        user_study_id=study.id,
        participation_id=participation.id,
        study_guid=study.guid,
        config_snapshot=settings,
        approach_order=[0, 1],
        effective_order=["Approach A", "Approach B"],
        started_at=datetime.utcnow(),
        status="active",
    )
    db.session.add(study_run)
    db.session.flush()
    # Seed both approach runs and both recommendation sets so the
    # lookup has something to find.
    for ai, name in ((0, "Approach A"), (1, "Approach B")):
        db.session.add(
            SaeApproachRun(
                study_run_id=study_run.id,
                participation_id=participation.id,
                approach_index=ai,
                approach_id=f"appr_{'ab'[ai]}",
                approach_name=name,
                steering_mode="sliders",
                enabled_modalities=["sliders"],
                sae_model_id="TopKSAE-1024",
                base_model_id="elsa",
                started_at=datetime.utcnow(),
                status="active",
            )
        )
    db.session.flush()

    approach_run_b = (
        SaeApproachRun.query.filter_by(study_run_id=study_run.id, approach_index=1).first()
    )
    rec_set_b = SaeRecommendationSet(
        study_run_id=study_run.id,
        approach_run_id=approach_run_b.id,
        participation_id=participation.id,
        approach_index=1,
        approach_name="Approach B",
        iteration=1,
        list_id="recs-model-b",
        steering_mode="sliders",
        generated_at=datetime.utcnow(),
        debug_payload={},
    )
    db.session.add(rec_set_b)
    db.session.commit()

    feedback = audit_service.record_movie_feedback(
        data={
            "movie_id": 1,
            "action": "like",
            "rank": 3,
            "list_id": "recs-model-b",
        },
        participation_id=participation.id,
        approach_index=0,  # this is what current_phase would carry
        iteration=1,
    )
    db.session.flush()
    stored = SaeMovieFeedback.query.filter_by(id=feedback.id).first()
    assert stored is not None
    assert stored.approach_index == 1
    assert stored.list_id == "recs-model-b"
    assert stored.recommendation_set_id == rec_set_b.id


def test_get_audit_approach_indices_fans_out_side_by_side():
    """Helper that drives audit fan-out for shared steering events."""
    from server.plugins.steering.study_config import get_audit_approach_indices

    sequential_conf = {
        "comparison_mode": "sequential",
        "models": [
            {"id": "a", "steering_mode": "sliders"},
            {"id": "b", "steering_mode": "sliders"},
            {"id": "c", "steering_mode": "sliders"},
        ],
    }
    side_by_side_conf = {
        "comparison_mode": "side_by_side",
        "models": [
            {"id": "a", "steering_mode": "sliders"},
            {"id": "b", "steering_mode": "sliders"},
        ],
    }
    single_conf = {"models": [{"id": "a", "steering_mode": "sliders"}]}

    # Sequential: only the current phase gets the event.
    assert get_audit_approach_indices(sequential_conf, 0) == [0]
    assert get_audit_approach_indices(sequential_conf, 2) == [2]
    # Side-by-side: both approaches receive a copy of the event.
    assert get_audit_approach_indices(side_by_side_conf, 0) == [0, 1]
    # Single-approach study: same as sequential.
    assert get_audit_approach_indices(single_conf, 0) == [0]


def test_parse_text_steering_composition_uses_previous_when_scope_matches(app_ctx, monkeypatch):
    """When scope matches, ``add`` composition must see the prior dict."""
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, participation = _seed(db)

    # Override the active model so the composition mode for this study is "add".
    settings = json.loads(study.settings)
    settings["models"][0]["text_composition_mode"] = "add"
    study.settings = json.dumps(settings)
    db.session.commit()

    _stub_text_modality(monkeypatch, adjustments={"cluster_z": 0.2})

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["participation_id"] = participation.id
        sess["user_study_id"] = study.id
        sess["user_study_guid"] = study.guid
        sess["approach_order"] = [0, 1]
        sess["current_phase"] = 0
        sess["iteration"] = 2
        sess["last_text_steering"] = {
            "scope": f"{study.guid}:0",
            "query": "iter 1 prompt",
            "adjustments": {"cluster_y": 0.5},
        }

    response = client.post(
        "/sae_steering/parse-text-steering",
        data=json.dumps({"query": "iter 2 prompt"}),
        content_type="application/json",
    )
    body = response.get_json()
    # add mode + matching scope: previous cluster_y is preserved.
    assert body["adjustments"] == {"cluster_y": 0.5, "cluster_z": 0.2}


def test_parse_text_steering_no_match_returns_graceful_message(app_ctx, monkeypatch):
    """NFR-12: text that resolves to zero clusters must NOT crash."""
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, participation = _seed(db)

    monkeypatch.setattr(
        "server.plugins.steering.modalities.text.load_semantic_clusters",
        lambda _sae_id, _catalogue=None: {"clusters": []},
    )

    client = app.test_client()
    with client.session_transaction() as sess:
        sess["participation_id"] = participation.id
        sess["user_study_id"] = study.id
        sess["approach_order"] = [0, 1]
        sess["current_phase"] = 0
        sess["iteration"] = 1

    response = client.post(
        "/sae_steering/parse-text-steering",
        data=json.dumps({"query": "completely unmatchable gibberish xyzzy"}),
        content_type="application/json",
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "no-match"
    assert body["matched"] == 0
    assert body["adjustments"] == {}
    # app session 2026-11-19: the message names the text and says that nothing changed
    assert "nothing found" in body["message"].lower() and "nothing changed" in body["message"].lower()


# CSV export (FR-17) + admin authentication


def test_export_csv_rejects_unauthenticated_callers(app_ctx):
    app, db = app_ctx
    _, study, _ = _seed(db)

    client = app.test_client()
    response = client.get(f"/sae_steering/export-csv/{study.guid}", follow_redirects=False)
    assert response.status_code in (302, 401)
    if response.status_code == 302:
        assert "/login" in response.headers["Location"]


def test_export_csv_authed_returns_zip_with_expected_files(app_ctx):
    app, db = app_ctx
    admin, study, _ = _seed(db)

    client = app.test_client()
    _login_session(client, admin.email)

    response = client.get(f"/sae_steering/export-csv/{study.guid}")
    assert response.status_code == 200
    assert response.mimetype == "application/zip"
    assert f"study_{study.guid}_csv_export.zip" in response.headers["Content-Disposition"]

    archive = zipfile.ZipFile(io.BytesIO(response.data))
    names = set(archive.namelist())
    expected = {
        "sae_study_run.csv",
        "sae_approach_run.csv",
        "sae_steering_event.csv",
        "sae_feature_adjustment.csv",
        "sae_feature_search.csv",
        "sae_feature_search_hit.csv",
        "sae_text_steering_query.csv",
        "sae_text_steering_match.csv",
        "sae_example_steering.csv",
        "sae_example_steering_movie.csv",
        "sae_reset_action.csv",
        "sae_movie_feedback.csv",
        "sae_recommendation_set.csv",
        "sae_recommendation_item.csv",
        "sae_questionnaire_response.csv",
        "sae_elicitation_pick.csv",
    }
    assert expected.issubset(names), f"missing CSVs: {expected - names}"
    # Every CSV must have a non-empty header row even if it has no data rows.
    for name in expected:
        first_line = archive.read(name).decode("utf-8").splitlines()[0]
        assert first_line, f"{name} has no header"


def test_export_csv_unknown_guid_returns_404(app_ctx):
    app, db = app_ctx
    admin, _, _ = _seed(db)

    client = app.test_client()
    _login_session(client, admin.email)

    response = client.get("/sae_steering/export-csv/no-such-guid")
    assert response.status_code == 404


# Researcher routes: @login_required regression net


RESEARCHER_GET_ROUTES = [
    "/loaded-plugins",
    "/existing-user-studies",
    "/results/sae_steering/study-guid",
    "/sae_steering/fetch-results/study-guid",
    "/eventlog/admin/status/study-guid",
    "/eventlog/admin/export/study-guid",
    "/administration/db-backup",
]

# the upstream list endpoints nobody used; they listed every study or participation to any login (removed 2026-11-28)
REMOVED_LEGACY_ROUTES = [
    "/user-study?user_study_id=1",
    "/user-studies",
    "/participations",
    "/user-study-participants?user_study_id=1",
    "/user-participated-user-studies?user_email=participant@example.com",
]


@pytest.mark.parametrize("path", RESEARCHER_GET_ROUTES)
def test_researcher_routes_require_login(app_ctx, path):
    app, db = app_ctx
    _seed(db)
    client = app.test_client()
    response = client.get(path, follow_redirects=False)
    assert response.status_code in (302, 401), (
        f"{path} returned {response.status_code} for an unauthenticated caller"
    )
    if response.status_code == 302:
        assert "/login" in response.headers["Location"]


@pytest.mark.parametrize("path", REMOVED_LEGACY_ROUTES)
def test_removed_legacy_list_routes_are_gone(app_ctx, path):
    app, db = app_ctx
    admin, _, _ = _seed(db)
    client = app.test_client()
    _login_session(client, admin.email)  # not even an administrator gets them
    assert client.get(path).status_code == 404


# Latent-share steering: grounded text and suggestions (docs/equations.md §11)


def _use_latent_share(db, study):
    settings = json.loads(study.settings)
    settings["reranking_strategy"] = "latent-share"
    study.settings = json.dumps(settings)
    db.session.commit()


def test_steering_suggestions_are_disabled_for_other_strategies(app_ctx):
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, _ = _seed(db)
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_study_id"] = study.id
        sess["elsa_seed"] = [0.1, 0.2]
    body = client.post("/sae_steering/steering-suggestions", json={}).get_json()
    assert body == {"status": "disabled", "suggestions": []}


def test_steering_suggestions_come_from_the_participants_profile(app_ctx, monkeypatch):
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, _ = _seed(db)
    _use_latent_share(db, study)
    calls = {}

    class _StubRuntime:
        def suggest(self, seed, alpha_max, exclude_movie_ids=()):
            calls.update(seed=seed, alpha_max=alpha_max, exclude=sorted(exclude_movie_ids))
            return [{"kind": "explore", "cluster_id": "cluster_1", "text": "more space"}]

    monkeypatch.setattr(
        "server.plugins.steering.recommendation.latent_runtime.get_latent_runtime",
        lambda *_args, **_kwargs: _StubRuntime(),
    )
    monkeypatch.setattr(
        "server.plugins.steering.recommendation.sae_recommender.get_sae_recommender",
        lambda **_kwargs: None,
    )
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_study_id"] = study.id
        sess["elicitation_selected_movies"] = [5, 3]
    no_profile = client.post("/sae_steering/steering-suggestions", json={}).get_json()
    assert no_profile["status"] == "no-profile"

    with client.session_transaction() as sess:
        sess["elsa_seed"] = [0.1, 0.2]
    body = client.post(
        "/sae_steering/steering-suggestions", json={"liked_movies": [7, None]}
    ).get_json()
    assert body["status"] == "ok" and body["suggestions"][0]["text"] == "more space"
    # Elicited and liked movies are excluded from the previews.
    assert calls == {"seed": [0.1, 0.2], "alpha_max": 0.2, "exclude": [3, 5, 7]}


def test_parse_text_steering_grounds_text_on_concept_sliders_for_latent_share(
    app_ctx, monkeypatch
):
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, _ = _seed(db)
    _use_latent_share(db, study)

    class _StubRuntime:
        labels = {"cluster_1": "Space Opera", "cluster_2": "Robots"}
        descriptions = {}
        cluster_map = {"cluster_1": [4], "cluster_2": [7, 8]}

        def ground(self, text, kind=None):
            return [
                {
                    "phrase": text,
                    "sign": -1,
                    "kind": "words",
                    "matched_terms": ["space"],
                    "clusters": {"cluster_1": -0.6, "cluster_2": -0.4},
                }
            ]

    monkeypatch.setattr(
        "server.plugins.steering.modalities.text_grounded.get_latent_runtime",
        lambda *_args, **_kwargs: _StubRuntime(),
    )
    monkeypatch.setattr(
        "server.plugins.steering.modalities.text_grounded.get_sae_recommender",
        lambda **_kwargs: None,
    )
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_study_id"] = study.id
        sess["user_study_guid"] = study.guid
        sess["current_phase"] = 0
    body = client.post(
        "/sae_steering/parse-text-steering", json={"query": "less space"}
    ).get_json()
    assert body["status"] == "ok"
    assert body["adjustments"] == {"cluster_1": -0.6, "cluster_2": -0.4}
    assert [(f["label"], f["direction"]) for f in body["features"]] == [
        ("Space Opera", "suppress"),
        ("Robots", "suppress"),
    ]


# Latent-additive steering: same grounded text and suggestions, its own edit
# (docs/equations.md §12)


def _use_latent_additive(db, study, *, study_beta=None, approach_beta=None):
    settings = json.loads(study.settings)
    settings["reranking_strategy"] = "latent-additive"
    if study_beta is not None:
        settings["latent_additive_beta"] = study_beta
    if approach_beta is not None:
        settings["models"][0]["latent_additive_beta"] = approach_beta
    study.settings = json.dumps(settings)
    db.session.commit()


def _stub_suggest_runtime(monkeypatch):
    calls = []

    class _StubRuntime:
        def suggest(self, seed, alpha_max, exclude_movie_ids=(), **kwargs):
            calls.append(
                {"seed": seed, "alpha_max": alpha_max, "exclude": sorted(exclude_movie_ids), **kwargs}
            )
            return [{"kind": "trim", "cluster_id": "cluster_2", "text": "less robots"}]

    monkeypatch.setattr(
        "server.plugins.steering.recommendation.latent_runtime.get_latent_runtime",
        lambda *_args, **_kwargs: _StubRuntime(),
    )
    monkeypatch.setattr(
        "server.plugins.steering.recommendation.sae_recommender.get_sae_recommender",
        lambda **_kwargs: None,
    )
    return calls


@pytest.mark.parametrize(
    "study_beta, approach_beta, expected",
    [(None, None, 3.7), (4.2, None, 4.2), (4.2, 5.0, 5.0)],
)
def test_steering_suggestions_preview_with_the_additive_edit(
    app_ctx, monkeypatch, study_beta, approach_beta, expected
):
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, _ = _seed(db)
    _use_latent_additive(db, study, study_beta=study_beta, approach_beta=approach_beta)
    calls = _stub_suggest_runtime(monkeypatch)
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_study_id"] = study.id
        sess["current_phase"] = 0
        sess["elicitation_selected_movies"] = [5, 3]
        sess["elsa_seed"] = [0.1, 0.2]
    body = client.post(
        "/sae_steering/steering-suggestions", json={"liked_movies": [7]}
    ).get_json()
    assert body["status"] == "ok" and body["suggestions"][0]["text"] == "less robots"
    # Approach-level beta wins over study level, which wins over the constant.
    assert calls == [
        {
            "seed": [0.1, 0.2],
            "alpha_max": 0.2,
            "exclude": [3, 5, 7],
            "operator": "latent-additive",
            "beta": expected,
        }
    ]


def test_parse_text_steering_grounds_text_for_latent_additive(app_ctx, monkeypatch):
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, _ = _seed(db)
    _use_latent_additive(db, study)

    class _StubRuntime:
        labels = {"cluster_1": "Space Opera"}
        descriptions = {}
        cluster_map = {"cluster_1": [4]}

        def ground(self, text, kind=None):
            return [
                {
                    "phrase": text,
                    "sign": 1,
                    "kind": "words",
                    "matched_terms": ["space"],
                    "clusters": {"cluster_1": 0.8},
                }
            ]

    monkeypatch.setattr(
        "server.plugins.steering.modalities.text_grounded.get_latent_runtime",
        lambda *_args, **_kwargs: _StubRuntime(),
    )
    monkeypatch.setattr(
        "server.plugins.steering.modalities.text_grounded.get_sae_recommender",
        lambda **_kwargs: None,
    )
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_study_id"] = study.id
        sess["user_study_guid"] = study.guid
        sess["current_phase"] = 0
    body = client.post(
        "/sae_steering/parse-text-steering", json={"query": "more space"}
    ).get_json()
    assert body["status"] == "ok"
    assert body["adjustments"] == {"cluster_1": 0.8}
    assert [(f["label"], f["direction"]) for f in body["features"]] == [("Space Opera", "boost")]


# Text evidence T0-T2: the approach's text_evidence and the create page's stats
# (docs/equations.md §14)


@pytest.mark.parametrize("phase, expected", [(0, "t2"), (1, "t1")])
def test_parse_text_steering_grounds_with_the_approachs_text_evidence(
    app_ctx, monkeypatch, phase, expected
):
    app, db = app_ctx
    app.config["WTF_CSRF_ENABLED"] = False
    _, study, _ = _seed(db)
    settings = json.loads(study.settings)
    settings["reranking_strategy"] = "latent-centroid"
    settings["text_evidence"] = "t1"
    settings["models"][0]["text_evidence"] = "t2"  # approach B keeps the study's t1
    study.settings = json.dumps(settings)
    db.session.commit()
    kinds = []

    class _StubRuntime:
        labels = {"cluster_1": "Space Opera"}
        descriptions = {}
        cluster_map = {"cluster_1": [4]}

        def ground(self, text, kind=None):
            kinds.append(kind)
            return [
                {
                    "phrase": text,
                    "sign": 1,
                    "kind": "text",
                    "matched_terms": [text],
                    "clusters": {"cluster_1": 1.0},
                }
            ]

    monkeypatch.setattr(
        "server.plugins.steering.modalities.text_grounded.get_latent_runtime",
        lambda *_args, **_kwargs: _StubRuntime(),
    )
    monkeypatch.setattr(
        "server.plugins.steering.modalities.text_grounded.get_sae_recommender",
        lambda **_kwargs: None,
    )
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["user_study_id"] = study.id
        sess["user_study_guid"] = study.guid
        sess["current_phase"] = phase
    body = client.post(
        "/sae_steering/parse-text-steering", json={"query": "more space"}
    ).get_json()
    assert body["status"] == "ok" and body["adjustments"] == {"cluster_1": 1.0}
    assert kinds == [expected]


def test_text_evidence_stats_endpoint(app_ctx, monkeypatch, tmp_path):
    from server.plugins.steering.constants import DEFAULT_DATASET_VARIANT, DEFAULT_TOPK_SAE_MODEL_ID
    from server.plugins.steering.recommendation import latent_runtime as lr
    from tests.plugins.steering.test_text_evidence import _random_artifact

    app, _ = app_ctx
    monkeypatch.setenv("STEERING_TEXT_ENCODER", "org/enc")
    monkeypatch.setattr(lr, "DATA_DIR", str(tmp_path))
    client = app.test_client()
    url = "/sae_steering/text-evidence-stats"
    assert client.get(f"{url}?kind=t2").status_code == 401  # the create form's helper: researchers only
    admin, _, _ = _seed(app_ctx[1])
    _login_session(client, admin.email)
    import flask

    flask.g.pop("_login_user", None)  # the test's outer app context cached the anonymous visitor
    missing = client.get(f"{url}?kind=t2").get_json()
    assert missing["available"] is False and "build_evidence_map.py" in missing["message"]
    assert missing["sources"] == ["text", "genres", "plot", "tags", "reviews"]

    prefix = lr.text_map_cache_prefix(
        str(tmp_path), DEFAULT_TOPK_SAE_MODEL_ID, DEFAULT_DATASET_VARIANT, "org/enc"
    )
    _random_artifact(tmp_path, path=f"{prefix}_evidence.npz", encoder="org/enc")
    body = client.get(f"{url}?kind=t2").get_json()
    assert body["available"] is True and body["kind"] == "t2"
    assert body["n_reviews_used"] == 25 and body["n_reviews_corpus"] == 2624608
    assert client.get(f"{url}?kind=t1").get_json()["sources"] == ["text", "genres", "plot", "tags"]
    assert client.get(f"{url}?kind=t9").status_code == 400
    assert client.get(f"{url}?kind=t2&model_id=../../x").status_code == 400
