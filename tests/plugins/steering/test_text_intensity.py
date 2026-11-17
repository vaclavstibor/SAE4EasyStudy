"""Parser intensity words (item 6) and the slider-grid snap of text values (A-6)."""

import importlib
import sys
import types

import numpy as np
import pytest

from server.plugins.steering.recommendation import latent_steering as ls
from tests.plugins.steering.test_latent_steering import _bow, _grounder, _write_csvs


def _dense_grounder(tmp_path):
    tags, movies = _write_csvs(tmp_path)
    docs = ls.movie_documents([1, 2, 3, 4], movies, tags_csv=tags)
    labels = np.stack([_bow(t) for t in ("Space Adventures", "Romantic Stories", "Misc")])
    concepts = _grounder(tmp_path).concepts
    tm = ls.TextConceptMap.fit(np.stack([_bow(d) for d in docs]), concepts, labels.mean(axis=0))
    return _grounder(tmp_path, text_map=tm, encode=_bow)


def _total(text, gr):
    return sum(sum(p["clusters"].values()) for p in ls.ground_request(text, gr))


def test_read_intensity_lexicon():
    assert ls.read_intensity("a bit more space") == ("more space", 0.5, False)
    assert ls.read_intensity("slightly less romance") == ("less romance", 0.5, False)
    assert ls.read_intensity("a little more comedy") == ("more comedy", 0.5, False)
    assert ls.read_intensity("somewhat more comedy") == ("more comedy", 0.5, False)
    # strengthening words are ignored (D-night-5): removed, no error, multiplier stays 1
    for word in ("much", "very", "a lot", "really", "way"):
        assert ls.read_intensity("%s more space" % word) == ("more space", 1.0, False)
        assert word not in ls.INTENSITY_LEXICON.get("up", {}).get("words", ())
    assert "up" not in ls.INTENSITY_LEXICON
    assert ls.read_intensity("more space") == ("more space", 1.0, False)
    # a weakener wins over an ignored word; an unrelated word is not a booster
    assert ls.read_intensity("a bit too much space")[1] == 0.5
    assert ls.read_intensity("more waybill stories")[1] == 1.0


def test_read_intensity_negation():
    assert ls.read_intensity("no horror at all") == ("no horror", 1.0, True)
    assert ls.read_intensity("without any violence") == ("violence", 1.0, True)
    assert ls.read_intensity("none of the gore") == ("gore", 1.0, True)
    # "no" alone is a plain cue (handled by the sign), not a negation phrase
    assert ls.read_intensity("no horror")[2] is False


def test_intensity_words_do_not_split_the_phrase(tmp_path):
    gr = _dense_grounder(tmp_path)
    for text in ("much more space", "way less space", "a lot less space", "slightly more space"):
        assert len(ls.ground_request(text, gr)) == 1, text
    assert ls.parse_request("way less romance, much more space") == [
        ("way less romance", -1),
        ("much more space", 1),
    ]


class _SpreadGrounder:
    """A phrase spread over 4 concepts (shares .5/.33/.17/0): nothing clips at x1.5."""

    cluster_ids = ["a", "b", "c", "d"]
    concept_std = np.ones(4)

    def is_title(self, text):
        return False

    def resolve(self, clause, sign):
        return ls.Phrase(clause, sign, "text", terms=[clause])

    def text_score(self, phrase, sign):
        return np.array([0.18, 0.12, 0.06, 0.0])

    def evidence(self, phrase):
        return []

    def read_words(self, phrase):
        return []


def test_intensity_scales_the_step_and_is_monotone():
    gr = _SpreadGrounder()
    for sign_word, sign in (("more", 1), ("less", -1)):
        totals = [
            sum(abs(v) for v in ls.ground_request("%s%s x" % (pre, sign_word), gr)[0]["clusters"].values())
            for pre in ("a bit ", "", "much ")
        ]
        assert totals == pytest.approx([0.5, 1.0, 1.0])  # "much" is ignored: never above 1
        got = ls.ground_request("much %s x" % sign_word, gr)[0]["clusters"]
        assert all(v * sign > 0 for v in got.values() if v)


def test_intensity_is_monotone_and_clipped(tmp_path):
    gr = _dense_grounder(tmp_path)
    low = _total("a bit more space", gr)
    plain = _total("more space", gr)
    high = _total("much more space", gr)
    assert 0 < low < plain == high  # "much" changes nothing
    assert low == pytest.approx(0.5 * plain, rel=1e-6)
    # an exact concept label is one full step on one concept; "really" is ignored
    label_high = ls.ground_request("really more romantic stories", gr)[0]
    assert label_high["kind"] == "label"
    assert list(label_high["clusters"].values()) == [1.0]
    assert all(abs(v) <= 1.0 for p in ls.ground_request("a lot less space", gr)
               for v in p["clusters"].values())
    # the same for lowering: weakened < plain == "way", sign kept
    neg = [_total(t, gr) for t in ("a bit less space", "less space", "way less space")]
    assert neg[0] > neg[1] == neg[2] and neg[2] < 0


def test_negation_is_a_full_step_away(tmp_path):
    gr = _dense_grounder(tmp_path)
    full = ls.ground_request("no romantic stories at all", gr)[0]
    assert full["negated"] is True and full["kind"] == "label"
    assert full["clusters"] == {"romance": -1.0}
    # "none of ..." has no cue word of its own; the negation forces the sign
    assert ls.ground_request("none of the romantic stories", gr)[0]["clusters"] == {"romance": -1.0}
    assert ls.ground_request("without any romantic stories", gr)[0]["clusters"] == {"romance": -1.0}
    # an ignored booster does not change a negation
    assert ls.ground_request("really no romantic stories at all", gr)[0]["clusters"] == {
        "romance": -1.0
    }


def test_negation_is_minus_one_on_every_concept_ignoring_weights():
    gr = _SpreadGrounder()
    plain = ls.ground_request("less x", gr)[0]["clusters"]
    assert len(plain) > 1 and len(set(plain.values())) > 1  # unequal weights
    for text in ("no x at all", "without any x", "none of the x", "much no x at all"):
        got = ls.ground_request(text, gr)[0]
        assert got["negated"] is True
        assert set(got["clusters"]) == set(plain)
        assert all(v == -1.0 for v in got["clusters"].values()), text


def test_titles_keep_their_words(tmp_path):
    gr = _grounder(tmp_path)
    got = ls.ground_request("like Star Voyage", gr)[0]
    assert got["kind"] == "title" and got["intensity"] == 1.0


def test_snap_to_slider_grid():
    assert ls.snap_to_slider_grid(0.33) == 0.35
    assert ls.snap_to_slider_grid(-0.33) == -0.35
    assert ls.snap_to_slider_grid(1.7) == 1.0
    assert ls.snap_to_slider_grid(-3) == -1.0
    assert ls.snap_to_slider_grid(0.02) == 0.0
    assert str(ls.snap_to_slider_grid(-0.01)) == "0.0"  # no negative zero


@pytest.fixture()
def text_grounded(monkeypatch):
    """modalities.text_grounded without torch: the recommender module is stubbed."""
    stub = types.ModuleType("server.plugins.steering.recommendation.sae_recommender")
    stub.get_sae_recommender = lambda **kw: object()
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    sys.modules.pop("server.plugins.steering.modalities.text_grounded", None)
    module = importlib.import_module("server.plugins.steering.modalities.text_grounded")
    yield module
    sys.modules.pop("server.plugins.steering.modalities.text_grounded", None)


def test_a6_text_values_are_on_the_slider_grid_before_they_act(text_grounded, monkeypatch):
    class Runtime:
        labels = {"a": "A", "b": "B", "c": "C"}
        descriptions = {}
        cluster_map = {"a": [0], "b": [1], "c": [2]}

        def ground(self, query, kind=None):
            # one phrase split over three concepts, plus a tiny value that snaps to 0
            return [{"phrase": "more x", "sign": 1, "kind": "text", "matched_terms": [],
                     "clusters": {"a": 0.33, "b": 0.33, "c": 0.02}, "evidence": [], "words": [],
                     "intensity": 1.0, "negated": False}]

    monkeypatch.setattr(text_grounded, "get_latent_runtime", lambda *a, **k: Runtime())
    res = text_grounded.apply_grounded_text("more x", active_model={"text_evidence": "t0"})
    assert res.adjustments == {"a": 0.35, "b": 0.35}  # on the grid; 0.02 -> 0 dropped
    assert {f["id"]: f["weight"] for f in res.features} == res.adjustments
    assert all(abs(v / 0.05 - round(v / 0.05)) < 1e-9 for v in res.adjustments.values())
    assert res.metadata["segments"][0]["intensity"] == 1.0
