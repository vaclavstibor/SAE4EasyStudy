"""Smoke tests for the upstream FastCompare plugin contract and routes."""

from server.plugins.fastcompare import get_plugin


def test_fastcompare_contract_metadata():
    plugin = get_plugin()
    assert plugin.metadata.name == "fastcompare"
    assert plugin.blueprint.url_prefix == "/fastcompare"


def test_fastcompare_health_route(test_app):
    app, _ = test_app
    client = app.test_client()

    response = client.get("/fastcompare/health")

    assert response.status_code == 200
    assert response.get_json()["plugin_id"] == "fastcompare"


def _seed_study(db, guid="fastcompare-demo-guid"):
    import datetime

    from server.platform.persistence.base_models import User, UserStudy

    db.session.add(User(email="admin@example.com", password="x", authenticated=True, admin=True))
    db.session.add(
        UserStudy(
            creator="admin@example.com",
            guid=guid,
            parent_plugin="fastcompare",
            settings="{}",
            time_created=datetime.datetime.utcnow(),
            active=False,
            initialized=False,
            initialization_error=None,
        )
    )
    db.session.commit()


def _creator_client(app):
    """The study's creator (initialize and results are its creator's and the administrators': auth/access.py)."""
    client = app.test_client()
    with client.session_transaction() as s:
        s["_user_id"] = "admin@example.com"
        s["_fresh"] = True
    return client


def test_fastcompare_lifecycle_routes(app_ctx):
    app, db = app_ctx
    _seed_study(db)
    client = _creator_client(app)

    initialize_response = client.get(
        "/fastcompare/initialize?guid=fastcompare-demo-guid&continuation_url=/administration"
    )
    join_response = client.get("/fastcompare/join")
    results_response = client.get("/fastcompare/results?guid=fastcompare-demo-guid")

    assert initialize_response.status_code == 302
    assert initialize_response.headers["Location"].endswith("/administration")
    assert join_response.status_code == 200
    assert results_response.status_code == 200
    # an anonymous visitor can neither set a study up nor read its results (2026-11-28)
    import flask

    flask.g.pop("_login_user", None)  # the test's outer app context caches the logged-in user
    anonymous = app.test_client()
    assert "/login" in anonymous.get("/fastcompare/initialize?guid=fastcompare-demo-guid").headers["Location"]
    assert "/login" in anonymous.get("/fastcompare/results?guid=fastcompare-demo-guid").headers["Location"]


def test_fastcompare_initialize_activates_user_study(app_ctx):
    """`/fastcompare/initialize?guid=...` (by the study's creator) must flip the matching UserStudy row
    to initialized + active so the admin "Initialize" button completes the
    create → initialize → join flow.
    """
    app, db = app_ctx
    from server.platform.persistence.base_models import UserStudy

    _seed_study(db)

    client = _creator_client(app)
    response = client.get(
        "/fastcompare/initialize?guid=fastcompare-demo-guid&continuation_url=/administration"
    )

    db.session.remove()
    refreshed = UserStudy.query.filter_by(guid="fastcompare-demo-guid").first()

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/administration")
    assert refreshed.initialized is True
    assert refreshed.active is True

    join_response = client.get("/fastcompare/join?guid=fastcompare-demo-guid")
    assert join_response.status_code == 200
