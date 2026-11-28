"""The create form's questionnaire switch (2026-11-28): "The same for every approach" or "A different one for each
approach", and a questionnaire of your own by upload or by pasting HTML.

The switch stores nothing new: each approach's questionnaire is its model's ``phase_questionnaire_file`` and the end of
the study is ``questionnaire_file`` (the form's pure functions are tested in node, in
test_every_approach_renders_its_control.py). Here the server side: each block shows the questionnaire of its own
approach, and a pasted questionnaire (the page turns the text into a file named pasted_questionnaire.html and posts it
to /utils/upload, as an upload) is stored and served exactly like an uploaded file."""

import io
import re
from urllib.parse import parse_qs, urlparse

from tests.plugins.steering.test_threeway_study import CONFIG, _env

BLOCK = "sae_interface_study_block_questionnaire.html"
EXPLICIT = "sae_explicit_feedback_approach_questionnaire.html"
PASTED = ('<div class="q-wrap"><div class="form-group"><label class="font-weight-bold">A pasted statement.</label>'
          '<div class="likert-row">%s</div></div></div>'
          % "".join('<label><input type="radio" name="pasted_item" value="%d"><span>%d</span></label>' % (v, v)
                    for v in range(1, 8)))


def _upload(client, name, text):
    # the upload is the researcher's (create form; login required, tests/platform/test_access_control.py): this
    # minimal app has no login manager, so the login check is switched off as flask-login's tests do
    client.application.config["LOGIN_DISABLED"] = True
    r = client.post("/utils/upload", data={"file": (io.BytesIO(text.encode("utf-8")), name), "plugin_name": "sae_steering"},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    return r.get_json()["upload_name"]


def test_a_pasted_questionnaire_is_stored_and_served_like_an_uploaded_one(tmp_path, monkeypatch):
    gen = _env(tmp_path, monkeypatch, CONFIG)
    app, pid, order, labels, client = next(gen)
    try:
        pasted = _upload(client, "pasted_questionnaire.html", PASTED)
        uploaded = _upload(client, "my_questionnaire.html", PASTED)
        uploads = tmp_path / "root" / "cache" / "sae_steering" / "uploads"
        for name, own in ((pasted, "pasted_questionnaire.html"), (uploaded, "my_questionnaire.html")):
            assert re.fullmatch(r"[A-Za-z0-9_-]{22}_" + re.escape(own), name)  # the same naming
            assert (uploads / name).read_text(encoding="utf-8") == PASTED  # the same storage, word for word
        pages = []
        for name in (pasted, uploaded):
            r = client.get("/utils/final-questionnaire?questionnaire_file=%s&continuation_url=/x" % name)
            assert r.status_code == 200
            pages.append(r.get_data(as_text=True))
        assert all('name="pasted_item"' in page for page in pages)
        assert pages[0].replace(pasted, "X") == pages[1].replace(uploaded, "X")  # served the same way
    finally:
        gen.close()


def test_each_block_shows_the_questionnaire_of_its_own_approach(tmp_path, monkeypatch):
    """A custom study with "A different one for each approach": s the block questionnaire, t an old template, c a
    pasted one. In each block the next step is that approach's questionnaire, and its page is that file."""
    settings = dict(CONFIG)
    settings["models"] = [dict(m) for m in CONFIG["models"]]
    gen = _env(tmp_path, monkeypatch, settings)
    app, pid, order, labels, client = next(gen)
    from server.plugins.steering import paths

    # the plugin's own cache and uploads under the test's root (never the repository's server/cache)
    monkeypatch.setattr(paths, "PLUGIN_ROOT", tmp_path / "root")
    try:
        pasted = _upload(client, "pasted_questionnaire.html", PASTED)
        files = [BLOCK, EXPLICIT, pasted]
        from server.platform.persistence.base_models import UserStudy
        from server.platform.persistence.db import db

        import json

        with app.app_context():
            for model, name in zip(settings["models"], files):
                model["phase_questionnaire_file"] = name
            db.session.get(UserStudy, 1).settings = json.dumps(settings)
            db.session.commit()
        markers = {BLOCK: 'name="g1_goal_met"', EXPLICIT: 'name="p2e_responsiveness"', pasted: 'name="pasted_item"'}
        for block in range(3):
            with client.session_transaction() as s:
                s.update({"approach_order": [0, 1, 2], "current_phase": block, "iteration": 4})
            r = client.get("/sae_steering/next-phase")
            assert r.status_code == 302, block
            assert "questionnaire_file" in r.headers["Location"], (block, r.headers["Location"])
            asked = parse_qs(urlparse(r.headers["Location"]).query)["questionnaire_file"][0]
            assert asked == files[block], block
            page = client.get(r.headers["Location"]).get_data(as_text=True)
            for name, marker in markers.items():
                assert (marker in page) == (name == files[block]), (block, name)
    finally:
        gen.close()
