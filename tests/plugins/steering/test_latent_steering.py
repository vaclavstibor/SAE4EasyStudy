"""Tests for latent share steering, grounded text and steering suggestions."""

import re

import numpy as np
import pytest

from server.plugins.steering.recommendation import latent_steering as ls


def _steering(seed=0, n_items=30, d=8, d_s=12, k=4):
    rng = np.random.default_rng(seed)
    items = rng.normal(size=(n_items, d))
    encoder_w = rng.normal(size=(d, d_s))
    encoder_b = np.zeros(d_s)
    decoder_w = rng.normal(size=(d_s, d))
    decoder_b = rng.normal(size=d) * 0.1
    clusters = {"c0": [0, 1], "c1": [2, 3, 4], **{f"c{j}": [j + 3] for j in range(2, 9)}}
    tmp = ls.ShareSteering(
        items, encoder_w, encoder_b, decoder_w, decoder_b, k, np.ones((n_items, d_s)), clusters
    )
    codes = np.stack([tmp.encode_standardised(tmp._standardise(row)[0]) for row in tmp.items])
    return ls.ShareSteering(items, encoder_w, encoder_b, decoder_w, decoder_b, k, codes, clusters)


def _code(d_s=12):
    z = np.zeros(d_s)
    z[[0, 2, 5, 7]] = [3.0, 1.0, 0.5, 0.5]
    return z


def test_single_raise_is_the_knots_to_knobs_convex_combination():
    z = _code()
    target = np.zeros_like(z)
    target[9] = 1.0
    steered = ls.ShareSteering.steer(z, [(target, 0.3)])
    expected = (1 - 0.3) * z / z.sum() + 0.3 * target
    np.testing.assert_allclose(steered / z.sum(), expected)


def test_raises_preserve_mass_and_non_negativity():
    z = _code()
    p = np.zeros_like(z)
    p[[9, 10]] = [0.5, 0.5]
    q = np.zeros_like(z)
    q[[0, 2]] = [0.25, 0.75]
    # The two raises sum to 1.3 and are scaled down to MAX_TOTAL_RAISE.
    steered = ls.ShareSteering.steer(z, [(p, 0.4), (q, 0.9)])
    assert steered.min() >= 0
    assert steered.sum() == pytest.approx(z.sum())
    assert steered[[9, 10]].sum() / z.sum() == pytest.approx(0.4 / 1.3 * ls.MAX_TOTAL_RAISE)


def test_negative_step_moves_mass_away_even_from_an_absent_concept():
    z = _code()
    p = np.zeros_like(z)
    p[[9, 10]] = [0.5, 0.5]  # the user has no mass there
    steered = ls.ShareSteering.steer(z, [(p, -0.2)])
    np.testing.assert_allclose(steered, z - 0.2 * z.sum() * p)
    # Up and down steps combine: the raise is a convex combination, the
    # step away is added on top.
    q = np.zeros_like(z)
    q[0] = 1.0
    both = ls.ShareSteering.steer(z, [(q, 0.3), (p, -0.2)])
    np.testing.assert_allclose(both, 0.7 * z + z.sum() * (0.3 * q - 0.2 * p))


def test_no_edit_returns_exact_elsa_scores_and_edits_are_linear():
    st = _steering()
    h = st.items[[1, 4, 7]].mean(axis=0)
    state = st.user_state(h)
    np.testing.assert_allclose(st.scores(state, state.z.copy()), st.items @ h)
    dz = np.zeros_like(state.z)
    dz[3] = 1.0
    gain = st.scores(state, state.z + 2 * dz) - st.scores(state)
    np.testing.assert_allclose(gain, 2 * (st.scores(state, state.z + dz) - st.scores(state)))


def test_slider_values_raise_and_remove_clusters():
    st = _steering()
    state = st.user_state(st.items[[0, 1, 2]].mean(axis=0))
    shares_before = st.cluster_shares(state.z)
    z_up = st.edit_from_cluster_values(state.z, {"c1": 1.0}, alpha_max=0.2)
    assert st.cluster_shares(z_up)["c1"] == pytest.approx(0.8 * shares_before.get("c1", 0.0) + 0.2)
    owned = max(shares_before, key=shares_before.get)
    z_down = st.edit_from_cluster_values(state.z, {owned: -0.5}, alpha_max=0.2)
    neurons = st.cluster_map[owned]
    # Half a step down removes 0.1 of the profile mass from the concept,
    # spread like the user's own pattern inside it.
    removed = state.z[neurons] - z_down[neurons]
    assert removed.sum() == pytest.approx(0.1 * state.z.sum())
    np.testing.assert_allclose(removed / removed.sum(), state.z[neurons] / state.z[neurons].sum())


def test_the_example_under_the_text_box_is_read_as_it_is_meant():
    """The grey line under the text box of the study page shows one example request (2026-12-17). A participant may
    type it as it stands, so the parser must read it as two parts with the signs it names."""
    from pathlib import Path

    page = Path(__file__).resolve().parents[3] / "server/plugins/steering/templates/steering_interface.html"
    example = re.search(r'id="text-input-hint">[^<]*“([^”]+)”', page.read_text(encoding="utf-8")).group(1)
    assert ls.parse_request(example) == [('more feel-good comedies', 1), ('less romance', -1)]


def test_parse_request_signs():
    parsed = ls.parse_request("less romance and violence, more action and comedy but no horror")
    assert parsed == [
        ("less romance", -1),
        ("violence", -1),
        ("more action", +1),
        ("comedy", +1),
        ("no horror", -1),
    ]


@pytest.mark.parametrize(
    "text, expected",
    [
        # A cue inside a clause starts a new phrase; words before it keep their sign.
        ("comedy without romance", [("comedy", +1), ("without romance", -1)]),
        (
            "I like tom cruise but in action not romance",
            [("I like tom cruise", +1), ("in action", +1), ("not romance", -1)],
        ),
        ("less romance more action", [("less romance", -1), ("more action", +1)]),
        # Cue words without content stay with the phrase they introduce.
        ("I don't want horror", [("I don't want horror", -1)]),
        ("I want comedy without romance", [("I want comedy", +1), ("without romance", -1)]),
        ("not too dark", [("not too dark", -1)]),
    ],
)
def test_parse_request_cue_scope(text, expected):
    assert ls.parse_request(text) == expected


def test_verb_like_is_not_a_title_cue():
    # "I'd like action" used to resolve to the movie "Vacation" (difflib ratio 0.86).
    assert ls._title_refs("i'd like action") == []
    assert ls._title_refs("i don't like horror") == []
    for low in ("like heat", "something like heat", "i like movies like heat"):
        assert [low[ref:] for _, ref in ls._title_refs(low)] == ["heat"]


def test_parse_request_keeps_titles_whole():
    def is_title(s):
        return s.strip().lower() == "no country for old men"

    assert ls.parse_request("more like No Country for Old Men", is_title) == [
        ("more like No Country for Old Men", +1)
    ]
    assert ls.parse_request("horror like No Country for Old Men", is_title) == [
        ("horror", +1),
        ("like No Country for Old Men", +1),
    ]
    assert ls.parse_request("less like No Country for Old Men", is_title) == [
        ("less like No Country for Old Men", -1)
    ]


def _write_csvs(tmp_path):
    (tmp_path / "movies.csv").write_text(
        "movieId,title,genres\n"
        "1,Star Voyage (1999),Sci-Fi\n"
        "2,Space Station (2001),Sci-Fi\n"
        "3,Love Letters (2003),Romance\n"
        "4,Paris Hearts (2005),Romance|Comedy\n",
        encoding="utf-8",
    )
    rows = ["userId,movieId,tag,timestamp"]
    for user in range(4):
        rows += [
            f"{user},1,space opera,0",
            f"{user},2,space,0",
            f"{user},3,love story,0",
            f"{user},4,love,0",
        ]
    (tmp_path / "tags.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return str(tmp_path / "tags.csv"), str(tmp_path / "movies.csv")


def _grounder(tmp_path, **kwargs):
    tags, movies = _write_csvs(tmp_path)
    index = ls.build_term_index(tags, movies)
    codes = np.array([[2.0, 0.0, 0.1], [1.5, 0.0, 0.2], [0.0, 2.0, 0.1], [0.0, 1.8, 0.3]])
    clusters = {"space": [0], "romance": [1], "misc": [2]}
    labels = {"space": "Space Adventures", "romance": "Romantic Stories", "misc": "Misc"}
    return ls.TextGrounder(
        [1, 2, 3, 4], index, ls.load_titles(movies), codes, clusters, labels, min_df=1, **kwargs
    )


_STEMS = ["space", "star", "station", "sci", "love", "letter", "roman", "heart"]


def _bow(text):
    """A stand-in sentence encoder: normalised counts of a few word stems."""
    words = re.findall(r"[a-z]+", text.lower())
    v = np.array([float(sum(w.startswith(t) for w in words)) for t in _STEMS])
    return v / max(np.linalg.norm(v), 1e-9)


def test_text_concept_map_recovers_a_linear_relation_and_its_limit():
    rng = np.random.default_rng(0)
    E = rng.normal(size=(400, 6))
    C = E @ rng.normal(size=(6, 3)) + 0.01 * rng.normal(size=(400, 3)) + 5.0
    centre = E.mean(axis=0)
    tm = ls.TextConceptMap.fit(E, C, query_mean=centre)
    assert tm.r2 > 0.99
    assert np.corrcoef(tm.contrast(E[0]), C[0] - C.mean(axis=0))[0, 1] > 0.99
    # lam -> inf: the similarity-weighted contrast sum_i <q, e_i> (C_i - mu), up to scale.
    limit = ls.TextConceptMap.fit(E, C, query_mean=centre, lam=np.inf).contrast(E[0])
    cov = ((E - centre) @ (E[0] - centre)) @ (C - C.mean(axis=0))
    assert np.allclose(limit / np.linalg.norm(limit), cov / np.linalg.norm(cov), atol=1e-4)


def test_text_concept_map_round_trips(tmp_path):
    rng = np.random.default_rng(1)
    E, C = rng.normal(size=(50, 4)), rng.random((50, 3))
    tm = ls.TextConceptMap.fit(E, C, E.mean(axis=0), cluster_ids=["a", "b", "c"])
    tm.save(str(tmp_path / "map.npz"))
    back = ls.TextConceptMap.load(str(tmp_path / "map.npz"))
    assert back.cluster_ids == ["a", "b", "c"] and back.lam == tm.lam
    assert np.allclose(back.contrast(E[3]), tm.contrast(E[3]))


def test_dense_grounding_goes_through_the_text_map(tmp_path):
    tags, movies = _write_csvs(tmp_path)
    docs = ls.movie_documents([1, 2, 3, 4], movies, tags_csv=tags)
    assert docs[0] == "Star Voyage (1999). Genres: Sci-Fi. Tags: space opera."
    labels = np.stack([_bow(t) for t in ("Space Adventures", "Romantic Stories", "Misc")])
    concepts = _grounder(tmp_path).concepts
    tm = ls.TextConceptMap.fit(np.stack([_bow(d) for d in docs]), concepts, labels.mean(axis=0))
    gr = _grounder(tmp_path, text_map=tm, encode=_bow)
    more = ls.ground_request("more space", gr)[0]
    assert more["kind"] == "text" and max(more["clusters"], key=more["clusters"].get) == "space"
    less = ls.ground_request("no love stories", gr)[0]["clusters"]
    assert min(less, key=less.get) == "romance"
    # Titles and exact concept labels still resolve directly.
    assert ls.ground_request("like Star Voyage", gr)[0]["kind"] == "title"
    assert ls.ground_request("less romantic stories", gr)[0]["kind"] == "label"


def test_term_index_counts_tag_terms_per_movie(tmp_path):
    tags, movies = _write_csvs(tmp_path)
    index = ls.build_term_index(tags, movies)
    pairs = {
        (int(m), index.terms[t]): c
        for m, t, c in zip(index.movie_ids, index.term_ids, index.counts)
    }
    assert pairs[(1, "space opera")] == 4
    assert pairs[(1, "space")] == 4
    assert pairs[(4, "comedy")] == 1


def test_grounding_maps_words_labels_and_titles(tmp_path):
    gr = _grounder(tmp_path)
    words = ls.ground_request("more space", gr)
    assert list(words[0]["clusters"]) == ["space"]
    assert words[0]["kind"] == "words"
    label = ls.ground_request("less romantic stories", gr)
    assert label[0]["kind"] == "label" and label[0]["clusters"] == {"romance": -1.0}
    title = ls.ground_request("like Star Voyage", gr)
    assert (
        title[0]["kind"] == "title"
        and max(title[0]["clusters"], key=title[0]["clusters"].get) == "space"
    )


def test_more_uses_specific_concepts_and_less_the_concepts_x_is_made_of(tmp_path):
    tags, movies = _write_csvs(tmp_path)
    # "space" describes movies 1 and 2. "big" carries most of their mass but is
    # common in the catalogue; "small" is weak but specific to them.
    codes = np.array([[10.0, 0.5], [10.0, 0.5], [9.0, 0.0], [0.0, 0.0]])
    gr = ls.TextGrounder(
        [1, 2, 3, 4],
        ls.build_term_index(tags, movies),
        ls.load_titles(movies),
        codes,
        {"big": [0], "small": [1]},
        {"big": "Big Concept", "small": "Small Concept"},
        min_df=1,
    )
    more = ls.ground_request("more space", gr)[0]["clusters"]
    less = ls.ground_request("less space", gr)[0]["clusters"]
    assert max(more, key=more.get) == "small" and sum(more.values()) == pytest.approx(1.0)
    assert min(less, key=less.get) == "big" and sum(less.values()) == pytest.approx(-1.0)


def test_concept_ease_recommends_co_occurring_concepts():
    rng = np.random.default_rng(1)
    a = rng.random(200)
    codes = np.stack([a, a + 0.05 * rng.random(200), rng.random(200)], axis=1)
    b = ls.concept_ease(codes.T @ codes)
    assert np.allclose(np.diag(b), 0)
    scores = np.array([1.0, 0.0, 0.0]) @ b
    assert scores[1] > scores[2]


def test_encode_rows_matches_single_user_encoding():
    st = _steering()
    h = np.stack([st.items[[0, 3]].mean(axis=0), st.items[[5, 6, 9]].mean(axis=0)])
    batch = st.encode_rows(h)
    for row, z in zip(h, batch):
        np.testing.assert_allclose(z, st.user_state(row).z)


def test_user_concept_gram_uses_liked_movies_only(tmp_path):
    st = _steering()
    index_of = {100 + i: i for i in range(len(st.items))}
    (tmp_path / "ratings.csv").write_text(
        "userId,movieId,rating,timestamp\n"
        "u1,100,5.0,0\nu1,103,4.0,0\nu1,107,1.0,0\n"
        "u2,105,4.5,0\nu2,999,5.0,0\n"
        "u3,101,2.0,0\n",
        encoding="utf-8",
    )
    gram, n_users = ls.user_concept_gram(
        str(tmp_path / "ratings.csv"), index_of, st.items, st, st.cluster_map
    )
    # u3 has no like; u2's unknown movie is skipped.
    assert n_users == 2
    expected = np.zeros_like(gram)
    for liked in ([0, 3], [5]):
        z = st.user_state(st.items[liked].mean(axis=0)).z
        s = ls.concept_matrix(z[None, :], st.cluster_map)[0] / z.sum()
        expected += np.outer(s, s)
    np.testing.assert_allclose(gram, expected, rtol=1e-4, atol=1e-7)


def test_suggestions_require_movies_that_carry_the_concept():
    st = _steering()
    state = st.user_state(st.items[[0, 1, 2]].mean(axis=0))
    ids = list(st.cluster_map)
    concepts = ls.concept_matrix(st.item_codes, st.cluster_map)
    ease = ls.concept_ease(concepts.T @ concepts)
    labels = {c: c for c in ids}
    rows = ls.SuggestionEngine(st, ids, ease, labels, concepts).suggest(
        state, alpha_max=0.5, top_n=5
    )
    assert {row["kind"] for row in rows} == {"explore", "trim"}
    for row in rows:
        carriers = concepts[row["entering_item_indices"], ids.index(row["cluster_id"])] > 0
        if row["kind"] == "explore":
            assert carriers.sum() >= 2 and carriers[0]
    # No movie carries any concept -> nothing can be suggested.
    silent = ls.SuggestionEngine(st, ids, ease, labels, np.zeros_like(concepts))
    assert silent.suggest(state, alpha_max=0.5, top_n=5) == []


def test_runtime_reads_cluster_values_from_expanded_neuron_map():
    from server.plugins.steering.recommendation.latent_runtime import LatentRuntime

    runtime = LatentRuntime.__new__(LatentRuntime)
    runtime.slider_scale = 2.0
    runtime.steering = _steering()
    # The iteration controller stores v * 2 on every neuron of a cluster.
    values = runtime.cluster_values({"2": 1.2, "3": 1.2, "4": 1.2, "0": -2.0, "1": -2.0})
    assert values == {"c1": pytest.approx(0.6), "c0": pytest.approx(-1.0)}


def test_prototype_map_scores_by_cosine_to_concept_prototypes():
    rng = np.random.default_rng(2)
    E = rng.normal(size=(300, 5))
    C = np.zeros((300, 2))
    C[:100, 0] = rng.random(100) + 1.0  # concept 0 lives on the movies 0..99
    C[100:150, 1] = 50.0 * rng.random(50)  # concept 1: few movies, heavy tail
    E[:100] += 3.0 * np.eye(5)[0]  # concept 0's movies share a direction
    tm = ls.PrototypeConceptMap.fit(E, C, query_mean=E.mean(axis=0), cluster_ids=["a", "b"])
    proto = (C[:, 0] @ (E - E.mean(axis=0))) / C[:, 0].sum()
    q = E.mean(axis=0) + np.eye(5)[0]
    expected = proto @ np.eye(5)[0] / np.linalg.norm(proto)
    assert np.isclose(tm.lift(q)[0], expected, atol=1e-5)
    assert np.all(np.abs(tm.lift(q)) <= 1.0 + 1e-6)  # cosines: a scale does not buy a win
    assert np.argmax(tm.lift(q)) == 0
    assert all(i < 100 for i in tm.evidence(q))  # read as concept 0's movies


def test_prototype_map_round_trips(tmp_path):
    rng = np.random.default_rng(3)
    E, C = rng.normal(size=(40, 4)), rng.random((40, 3))
    tm = ls.PrototypeConceptMap.fit(E, C, E.mean(axis=0), cluster_ids=["a", "b", "c"])
    tm.save(str(tmp_path / "map.npz"))
    back = ls.PrototypeConceptMap.load(str(tmp_path / "map.npz"))
    assert back.cluster_ids == ["a", "b", "c"]
    assert np.allclose(back.lift(E[3]), tm.lift(E[3]))
    assert back.evidence(E[3]) == tm.evidence(E[3])


def test_ridge_evidence_are_the_dual_weights_of_its_prediction():
    rng = np.random.default_rng(4)
    E = rng.normal(size=(200, 6))
    C = E @ rng.normal(size=(6, 3)) + 5.0
    tm = ls.TextConceptMap.fit(E, C, query_mean=E.mean(axis=0))
    q = E[7]
    alpha = tm.docs @ (tm.whiten @ (q - tm.query_mean))
    Z = (C - C.mean(axis=0)) / C.std(axis=0)
    assert np.allclose(alpha @ Z, tm.lift(q), atol=1e-3)
    assert tm.evidence(q, k=1) == [int(np.argmax(alpha))]


@pytest.mark.parametrize("kind", ["prototype", "ridge"])
def test_every_phrase_names_its_evidence(tmp_path, kind):
    tags, movies = _write_csvs(tmp_path)
    docs = ls.movie_documents([1, 2, 3, 4], movies, tags_csv=tags)
    labels = np.stack([_bow(t) for t in ("Space Adventures", "Romantic Stories", "Misc")])
    concepts = _grounder(tmp_path).concepts
    cls = ls.PrototypeConceptMap if kind == "prototype" else ls.TextConceptMap
    tm = cls.fit(np.stack([_bow(d) for d in docs]), concepts, labels.mean(axis=0))
    gr = _grounder(tmp_path, text_map=tm, encode=_bow)
    more = ls.ground_request("more space", gr)[0]
    assert max(more["clusters"], key=more["clusters"].get) == "space"
    assert set(more["evidence"]) <= {0, 1} and more["evidence"]  # the two space movies
    less = ls.ground_request("no love stories", gr)[0]
    assert min(less["clusters"], key=less["clusters"].get) == "romance"
    assert set(less["evidence"]) <= {2, 3} and less["evidence"]
    assert ls.ground_request("like Star Voyage", gr)[0]["evidence"] == [0]
    assert ls.ground_request("less romantic stories", gr)[0]["evidence"][0] in {2, 3}


def test_word_phrases_name_their_best_tf_idf_matches(tmp_path):
    gr = _grounder(tmp_path)
    assert set(ls.ground_request("more space", gr)[0]["evidence"]) <= {0, 1}


def test_word_contrasts_are_the_one_word_tag_contrasts(tmp_path):
    gr = _grounder(tmp_path)
    terms, K = gr.word_contrasts(chunk=3)  # small chunks: the chunk boundaries are exercised
    assert set(terms) == set(gr.idf) and K.shape == (len(terms), 3)
    for term, row in zip(terms, K):
        phrase = ls.Phrase(term, 1, "words", terms=[term])
        assert np.allclose(row, gr.concept_contrast(phrase), atol=1e-5)


def _word_map(seed=5, n_terms=60, d=6, m=4):
    """Terms in four tight groups of the encoder space; a group shares its concept contrast."""
    rng = np.random.default_rng(seed)
    group = np.arange(n_terms) % m
    emb = 3.0 * np.eye(d)[group] + 0.3 * rng.normal(size=(n_terms, d))
    K = 2.0 * np.eye(m)[group] + 0.1 * rng.normal(size=(n_terms, m))
    wm = ls.WordConceptMap.fit(
        [f"t{i}" for i in range(n_terms)], emb, K, np.ones(m), np.zeros(d), k=10, cluster_ids=list("abcd")
    )
    return wm, emb, group


def test_word_map_reads_a_term_as_itself_and_other_phrases_by_their_nearest_terms():
    wm, emb, group = _word_map()
    idx, p = wm.posterior(emb[7])
    assert idx[0] == 7 and p[0] == p.max() and np.isclose(p.sum(), 1.0)
    assert np.argmax(wm.lift(emb[7])) == group[7]
    # A phrase among group 2's terms, but none of them, reads as group 2.
    q = emb[group == 2].mean(axis=0)
    assert np.argmax(wm.score(q, 1)) == 2 and np.argmax(wm.score(q, -1)) == 2
    assert np.allclose(wm.score(q, -1), wm.contrast(q))  # "less" ranks by mass, "more" by lift
    assert [int(w[1:]) % 4 for w, _ in wm.read_words(q)] == [2] * len(wm.read_words(q))


def test_word_map_chooses_tau_by_leave_one_out():
    wm, _, _ = _word_map()
    assert set(wm.loo) == set(ls.WORD_MAP_TAUS) and wm.tau == max(wm.loo, key=wm.loo.get)
    assert wm.loo[wm.tau] > 0.5  # neighbours in the encoder share the meaning here
    # Unrelated meanings: neighbours predict nothing beyond the average term.
    rng = np.random.default_rng(6)
    noise = ls.WordConceptMap.fit(
        [f"t{i}" for i in range(60)], rng.normal(size=(60, 6)), rng.normal(size=(60, 4)), np.ones(4),
        np.zeros(6), k=10,
    )
    assert max(noise.loo.values()) < 0.3


def test_word_map_round_trips(tmp_path):
    wm, emb, _ = _word_map()
    wm.save(str(tmp_path / "words.npz"))
    back = ls.WordConceptMap.load(str(tmp_path / "words.npz"))
    assert back.terms == wm.terms and back.tau == wm.tau and back.k == wm.k
    assert back.cluster_ids == list("abcd") and set(back.loo) == set(wm.loo)
    assert np.allclose(back.lift(emb[3]), wm.lift(emb[3]))
    rng = np.random.default_rng(8)
    E = rng.normal(size=(20, 6))
    ls.PrototypeConceptMap.fit(E, rng.random((20, 4)), E.mean(axis=0)).save(str(tmp_path / "proto.npz"))
    with pytest.raises(ValueError):
        ls.WordConceptMap.load(str(tmp_path / "proto.npz"))


def test_fusion_adds_the_standardised_scores_of_documents_and_words():
    wm, emb, _ = _word_map()
    rng = np.random.default_rng(7)
    docs = ls.PrototypeConceptMap.fit(
        rng.normal(size=(80, 6)), rng.random((80, 4)), np.zeros(6), cluster_ids=list("abcd")
    )
    fm = ls.FusionConceptMap(docs, wm)
    q = emb[5]

    def z(v):
        return (v - v.mean()) / v.std()

    for sign in (1, -1):
        assert np.allclose(fm.score(q, sign), z(docs.lift(q)) + z(wm.score(q, sign)), atol=1e-5)
    assert fm.cluster_ids == list("abcd") and fm.read_words(q)[0][0] == "t5"
    assert fm.evidence(q) == docs.evidence(q)


def _word_and_fusion_maps(tmp_path):
    tags, movies = _write_csvs(tmp_path)
    gr = _grounder(tmp_path)
    terms, K = gr.word_contrasts()
    q0 = np.stack([_bow(t) for t in ("Space Adventures", "Romantic Stories", "Misc")]).mean(axis=0)
    ids = ["space", "romance", "misc"]
    wm = ls.WordConceptMap.fit(terms, np.stack([_bow(t) for t in terms]), K, gr.concept_std, q0, cluster_ids=ids)
    docs = ls.movie_documents([1, 2, 3, 4], movies, tags_csv=tags)
    pm = ls.PrototypeConceptMap.fit(np.stack([_bow(d) for d in docs]), gr.concepts, q0, cluster_ids=ids)
    return {"words": wm, "fusion": ls.FusionConceptMap(pm, wm)}


@pytest.mark.parametrize("kind", ["words", "fusion"])
def test_dense_grounding_through_words_and_fusion(tmp_path, kind):
    gr = _grounder(tmp_path, text_map=_word_and_fusion_maps(tmp_path)[kind], encode=_bow)
    more = ls.ground_request("more space", gr)[0]
    assert more["kind"] == "text" and max(more["clusters"], key=more["clusters"].get) == "space"
    assert more["words"] and more["words"][0][0].startswith("space")
    less = ls.ground_request("no love stories", gr)[0]["clusters"]
    assert min(less, key=less.get) == "romance"
    # A word with no term of its own reads as its nearest terms.
    typo = ls.ground_request("more spaceships", gr)[0]
    assert max(typo["clusters"], key=typo["clusters"].get) == "space"
    assert ls.ground_request("like Star Voyage", gr)[0]["words"] == []  # titles still resolve directly


def _runtime(tmp_path, monkeypatch, kind):
    import sys
    import types

    from server.plugins.steering.recommendation.latent_runtime import LatentRuntime

    class FakeEncoder:
        def __init__(self, name, device="cpu"):
            pass

        def encode(self, texts, batch_size=64, normalize_embeddings=True):
            return np.stack([_bow(t) for t in texts])

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeEncoder))
    from server.plugins.steering.recommendation import latent_runtime as _lr

    monkeypatch.setattr(_lr, "_EMBED_FNS", {})  # the encoder cache is shared by the runtimes: start each test empty
    tags, movies = _write_csvs(tmp_path)
    runtime = LatentRuntime.__new__(LatentRuntime)
    runtime.text_encoder = "fake-encoder"
    runtime.cluster_map = {"space": [0], "romance": [1], "misc": [2]}
    runtime.labels = {"space": "Space Adventures", "romance": "Romantic Stories", "misc": "Misc"}
    runtime.item_ids = [1, 2, 3, 4]
    runtime.movies_csv, runtime.tags_csv = movies, tags
    runtime.plots_csv = str(tmp_path / "plots.csv")  # absent: documents without plots
    runtime.concepts = _grounder(tmp_path).concepts
    runtime.text_map_kind = kind
    runtime.text_map_cache = str(tmp_path / "text_map")
    runtime._embed_fn = None
    return runtime


@pytest.mark.parametrize("kind", ["prototype", "ridge", "words", "fusion"])
def test_runtime_builds_and_caches_the_text_map(tmp_path, monkeypatch, kind):
    runtime = _runtime(tmp_path, monkeypatch, kind)
    gr = _grounder(tmp_path)
    text_map, encode = runtime._text_map(gr)
    expected = {"prototype": ls.PrototypeConceptMap, "ridge": ls.TextConceptMap,
                "words": ls.WordConceptMap, "fusion": ls.FusionConceptMap}[kind]
    assert isinstance(text_map, expected)
    assert text_map.cluster_ids == ["space", "romance", "misc"]
    assert int(np.argmax(text_map.score(encode("space"), 1))) == 0
    cached, _ = runtime._text_map(gr)  # second call reads the cache
    assert np.allclose(cached.score(encode("love"), 1), text_map.score(encode("love"), 1))
    assert cached.evidence(encode("space")) == text_map.evidence(encode("space"))
    parts = {"prototype": ["prototype"], "ridge": ["ridge"], "words": ["words"], "fusion": ["prototype", "words"]}
    assert sorted(f.name for f in tmp_path.glob("text_map_*.npz")) == [f"text_map_{p}.npz" for p in parts[kind]]


def test_runtime_rebuilds_a_cache_of_another_kind(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, monkeypatch, "prototype")
    gr = _grounder(tmp_path)
    runtime._text_map(gr)
    # A prototype map where the ridge map's cache belongs is rebuilt, not loaded.
    (tmp_path / "text_map_prototype.npz").replace(tmp_path / "text_map_ridge.npz")
    runtime.text_map_kind = "ridge"
    rebuilt, encode = runtime._text_map(gr)
    assert isinstance(rebuilt, ls.TextConceptMap)
    assert int(np.argmax(rebuilt.lift(encode("space")))) == 0


def test_runtime_ground_reports_words_and_movies(tmp_path, monkeypatch):
    import threading

    runtime = _runtime(tmp_path, monkeypatch, "fusion")
    gr = _grounder(tmp_path)
    gr.text_map, gr.encode = runtime._text_map(gr)
    runtime._grounders, runtime._lock = {"fusion": gr}, threading.Lock()
    runtime._titles = ls.load_titles(runtime.movies_csv)
    phrase = runtime.ground("more space")[0]
    assert phrase["words"] and set(phrase["words"][0]) == {"term", "p"}
    assert {m["title"] for m in phrase["evidence"]} <= {"Star Voyage (1999)", "Space Station (2001)"}


# Latent additive steering: z' = z + beta * sum_c v_c p_c (docs/equations.md §12)


def _unit(j, d_s=12):
    e = np.zeros(d_s)
    e[j] = 1.0
    return e


def test_additive_single_unit_concept_is_the_textbook_edit():
    st = _steering()
    z = st.user_state(st.items[[0, 1, 2]].mean(axis=0)).z
    beta = 3.7
    # c3 = neuron 6 is owned, c2 = neuron 5 is not: either way p = e_j, so
    # z' = z + alpha e_j with alpha = beta * v (thesis Eq. 2.11), bit for bit.
    for cluster, j, v in (("c3", 6, 0.6), ("c3", 6, -0.25), ("c2", 5, -0.4), ("c2", 5, 1.0)):
        z_new = st.edit_additive_from_cluster_values(z, {cluster: v}, beta)
        assert np.array_equal(z_new, z + beta * v * _unit(j))
        np.testing.assert_allclose(z_new - z, beta * v * _unit(j), rtol=0, atol=1e-12)
    # No clip and no TopK: a full step away with beta above the user's own
    # activation goes past it, and a step towards adds a (k+1)-th active unit.
    big = 2.0 * float(z[6])
    z_new = st.edit_additive_from_cluster_values(z, {"c3": -1.0}, big)
    assert z_new[6] == z[6] - big < 0
    assert np.count_nonzero(z) == 4
    assert np.count_nonzero(st.edit_additive_from_cluster_values(z, {"c2": 1.0}, beta)) == 5


def test_additive_concepts_superpose_in_the_code_and_in_the_scores():
    st = _steering()
    state = st.user_state(st.items[[1, 4, 7]].mean(axis=0))
    z, beta = state.z, 3.7
    values = {"c1": 0.7, "c0": -0.4, "c4": 1.0, "c6": -1.0}
    # The user's own pattern inside each concept they have; e_j for single units.
    p_c1 = np.zeros_like(z)
    p_c1[[2, 3, 4]] = z[[2, 3, 4]] / z[[2, 3, 4]].sum()
    p_c0 = np.zeros_like(z)
    p_c0[[0, 1]] = z[[0, 1]] / z[[0, 1]].sum()
    expected = beta * (0.7 * p_c1 - 0.4 * p_c0 + 1.0 * _unit(7) - 1.0 * _unit(9))
    z_new = st.edit_additive_from_cluster_values(z, values, beta)
    np.testing.assert_allclose(z_new - z, expected, rtol=0, atol=1e-12)
    # Independent of the order of the concepts.
    reordered = dict(reversed(list(values.items())))
    np.testing.assert_allclose(
        st.edit_additive_from_cluster_values(z, reordered, beta), z_new, rtol=0, atol=1e-12
    )
    # Score changes add up (the decoder is linear and every p_c comes from z).
    base = st.scores(state)
    joint = st.scores(state, z_new) - base
    parts = sum(
        st.scores(state, st.edit_additive_from_cluster_values(z, {c: v}, beta)) - base
        for c, v in values.items()
    )
    np.testing.assert_allclose(joint, parts, rtol=0, atol=1e-10)
    # Values are clipped to [-1, 1]; unknown concepts and tiny values are ignored.
    noisy = {**values, "c4": 1.7, "nope": 1.0, "c8": 1e-9}
    np.testing.assert_allclose(
        st.edit_additive_from_cluster_values(z, noisy, beta), z_new, rtol=0, atol=1e-12
    )


def test_additive_no_edit_returns_exact_elsa_scores():
    st = _steering()
    state = st.user_state(st.items[[1, 4, 7]].mean(axis=0))
    for values in ({}, {"c3": 1e-9, "unknown": 1.0}):
        z_same = st.edit_additive_from_cluster_values(state.z, values, 3.7)
        assert np.array_equal(z_same, state.z)
        assert np.array_equal(st.scores(state, z_same), st.items @ state.h)


def test_additive_step_away_lowers_owned_concepts_and_acts_on_absent_ones():
    st = _steering()
    beta = 3.7
    # Owned multi-unit concept c1 (neurons 2, 3 active, 4 not): lowered along
    # the user's own pattern, the inactive neuron stays at 0.
    z = st.user_state(st.items[[1, 4, 7]].mean(axis=0)).z
    z_new = st.edit_additive_from_cluster_values(z, {"c1": -0.5}, beta)
    own = z[[2, 3, 4]] / z[[2, 3, 4]].sum()
    np.testing.assert_allclose(z_new[[2, 3, 4]], z[[2, 3, 4]] - 0.5 * beta * own)
    assert z_new[4] == 0.0 and np.all(z_new[[2, 3]] < z[[2, 3]])
    assert z_new.sum() == pytest.approx(z.sum() - 0.5 * beta)
    others = np.setdiff1d(np.arange(z.size), [2, 3, 4])
    assert np.array_equal(z_new[others], z[others])
    # Absent concept c1 for this user: the edit goes along the catalogue
    # prototype, so the code turns negative there.
    z = st.user_state(st.items[[0, 1, 2]].mean(axis=0)).z
    assert z[[2, 3, 4]].sum() == 0
    z_new = st.edit_additive_from_cluster_values(z, {"c1": -0.5}, beta)
    np.testing.assert_allclose(z_new[[2, 3, 4]], -0.5 * beta * st.prototypes["c1"])
    assert np.all(z_new[[2, 3, 4]] < 0)


def test_additive_beta_is_the_same_for_every_user_unlike_latent_share():
    st = _steering()
    users = [st.user_state(st.items[rows].mean(axis=0)).z for rows in ([0, 1, 2], [1, 4, 7])]
    masses = [float(z.sum()) for z in users]
    assert abs(masses[0] - masses[1]) > 1.0
    beta, alpha_max = 3.7, 0.2
    for z in users:  # c2 = neuron 5, a single unit neither user has
        z_new = st.edit_additive_from_cluster_values(z, {"c2": -1.0}, beta)
        assert np.array_equal(z_new, z + beta * -1.0 * _unit(5))
    share = [st.edit_from_cluster_values(z, {"c2": -1.0}, alpha_max) - z for z in users]
    # latent-share's step is a fraction of each user's own mass.
    for delta, m in zip(share, masses):
        np.testing.assert_allclose(delta, -alpha_max * m * _unit(5), rtol=0, atol=1e-12)
    assert share[1][5] / share[0][5] == pytest.approx(masses[1] / masses[0])


def test_additive_with_beta_alpha_max_times_mass_matches_latent_share_steps_away():
    st = _steering()
    z = st.user_state(st.items[[1, 4, 7]].mean(axis=0)).z
    m, alpha_max = float(z.sum()), 0.2

    def both(values, a=alpha_max):
        share = st.edit_from_cluster_values(z, values, a)
        return share, st.edit_additive_from_cluster_values(z, values, a * m)

    # Steps away (owned and absent concept; total 0.26 below the cap of 1): equal.
    share, additive = both({"c1": -0.8, "c4": -0.5})
    np.testing.assert_allclose(share, additive, rtol=0, atol=1e-12)
    # A step towards: latent-share also shrinks the profile by (1 - A).
    share, additive = both({"c4": 1.0})
    np.testing.assert_allclose(share, additive - 0.2 * z, rtol=0, atol=1e-12)
    share, additive = both({"c4": 0.5, "c1": -0.8})
    np.testing.assert_allclose(share, additive - 0.1 * z, rtol=0, atol=1e-12)
    # Past latent-share's cap on the steps away (total 1.4 > 1), they part.
    away = {c: -1.0 for c in ("c0", "c1", "c2", "c3", "c4", "c5", "c6")}
    share, additive = both(away)
    assert not np.allclose(share, additive)


def test_runtime_rank_with_the_additive_operator():
    from server.plugins.steering.recommendation.latent_runtime import LatentRuntime

    runtime = LatentRuntime.__new__(LatentRuntime)
    runtime.slider_scale = 2.0
    runtime.steering = st = _steering()
    seed = st.items[[1, 4, 7]].mean(axis=0)
    state = st.user_state(seed)
    beta = 3.7
    # No slider value: exactly the ELSA scores, nothing moved.
    ranked = runtime.rank(seed, {}, 0.2, operator="latent-additive", beta=beta)
    assert np.array_equal(ranked["scores"], ranked["base_scores"])
    assert np.array_equal(ranked["base_scores"], st.items @ seed)
    assert ranked["moved_share"] == 0.0 and ranked["cluster_values"] == {}
    # c1 at +0.6 and c4 at -1 (the controller stores v * 2 on every neuron).
    adjustments = {"2": 1.2, "3": 1.2, "4": 1.2, "7": -2.0}
    ranked = runtime.rank(seed, adjustments, 0.2, operator="latent-additive", beta=beta)
    values = ranked["cluster_values"]
    assert values == {"c1": pytest.approx(0.6), "c4": pytest.approx(-1.0)}
    z_new = st.edit_additive_from_cluster_values(state.z, values, beta)
    assert np.array_equal(ranked["scores"], st.scores(state, z_new))
    # Disjoint concepts and p_c summing to 1: |z' - z|_1 = beta * sum |v_c|.
    assert ranked["moved_share"] == pytest.approx(0.5 * beta * 1.6 / state.z.sum())
    # The default operator is still latent-share, unchanged.
    share = runtime.rank(seed, adjustments, 0.2)
    z_share = st.edit_from_cluster_values(state.z, share["cluster_values"], 0.2)
    assert np.array_equal(share["scores"], st.scores(state, z_share))
    with pytest.raises(ValueError):
        runtime.rank(seed, adjustments, 0.2, operator="feature-conditioned")


def test_suggestions_preview_with_the_additive_operator():
    st = _steering()
    state = st.user_state(st.items[[0, 1, 2]].mean(axis=0))
    ids = list(st.cluster_map)
    concepts = ls.concept_matrix(st.item_codes, st.cluster_map)
    engine = ls.SuggestionEngine(st, ids, ls.concept_ease(concepts.T @ concepts), {c: c for c in ids}, concepts)
    share = engine.suggest(state, alpha_max=0.5, top_n=5)
    # The default call is latent-share; beta does not touch it.
    assert engine.suggest(state, 0.5, top_n=5, operator="latent-share", beta=123.0) == share
    # beta = 0 is no edit: no movie enters or leaves, so nothing is suggested.
    assert engine.suggest(state, 0.5, top_n=5, operator="latent-additive", beta=0.0) == []
    # With beta = alpha_max * m a step away is latent-share's step away, so the
    # trim chips agree; explore chips still need concept movies to enter.
    rows = engine.suggest(
        state, 0.5, top_n=5, operator="latent-additive", beta=0.5 * float(state.z.sum())
    )
    trims = [r for r in rows if r["kind"] == "trim"]
    assert trims and trims == [r for r in share if r["kind"] == "trim"]
    for row in rows:
        carriers = concepts[row["entering_item_indices"], ids.index(row["cluster_id"])] > 0
        if row["kind"] == "explore":
            assert carriers.sum() >= 2 and carriers[0]
    with pytest.raises(ValueError):
        engine.suggest(state, 0.5, operator="latent-additive")  # beta is required
    with pytest.raises(ValueError):
        engine.suggest(state, 0.5, operator="latent-perturbation", beta=1.0)


# -- the centroid step (latent-centroid, docs/equations.md §13) ---------------------


def test_centroids_are_activation_weighted_means_minus_the_catalogue_mean():
    st = _steering()
    concepts = ls.concept_matrix(st.item_codes, st.cluster_map)
    for j, c in enumerate(st.centroid_ids):
        w = concepts[:, j]
        if w.sum() <= 0:
            continue
        expected = (w @ st.items) / w.sum() - st.items.mean(axis=0)
        np.testing.assert_allclose(st.centroids[j], expected, rtol=0, atol=1e-12)
    assert st.centroid_ids == list(st.cluster_map)


def test_centroid_edit_decodes_exactly_to_the_step_in_elsa_space():
    st = _steering()
    state = st.user_state(st.items[[1, 4, 7]].mean(axis=0))
    values, beta = {"c1": 0.6, "c4": -1.0}, 2.15
    z_new = st.edit_centroid_from_cluster_values(state, values, beta)
    shift = st.centroid_shift(values, beta)
    j1, j4 = st.centroid_ids.index("c1"), st.centroid_ids.index("c4")
    np.testing.assert_allclose(shift, beta * (0.6 * st.centroids[j1] - st.centroids[j4]), atol=1e-12)
    # scores(state, z') = <e_i, h + delta_h>: the preimage through pinv(W_d) is exact (full row rank)
    np.testing.assert_allclose(st.scores(state, z_new), st.items @ (state.h + shift), rtol=0, atol=1e-10)
    # the same through the generic dispatch, which needs the state
    same = st.edit_with_operator(state.z, values, "latent-centroid", beta=beta, state=state)
    np.testing.assert_allclose(same, z_new, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        st.edit_with_operator(state.z, values, "latent-centroid", beta=beta)
    with pytest.raises(ValueError):
        st.edit_with_operator(state.z, values, "latent-centroid", state=state)
    # no values, or values below the threshold: no edit
    np.testing.assert_array_equal(st.edit_centroid_from_cluster_values(state, {}, beta), state.z)
    np.testing.assert_array_equal(st.edit_centroid_from_cluster_values(state, {"c1": 1e-9}, beta), state.z)
    # values are clipped to [-1, 1]
    big = st.edit_centroid_from_cluster_values(state, {"c1": 5.0}, beta)
    one = st.edit_centroid_from_cluster_values(state, {"c1": 1.0}, beta)
    np.testing.assert_allclose(big, one, rtol=0, atol=1e-12)


def test_centroid_step_is_linear_in_the_values():
    st = _steering()
    state = st.user_state(st.items[[0, 2]].mean(axis=0))
    a = st.centroid_shift({"c1": 0.5}, 1.0)
    b = st.centroid_shift({"c3": -0.25}, 1.0)
    both = st.centroid_shift({"c1": 0.5, "c3": -0.25}, 1.0)
    np.testing.assert_allclose(both, a + b, atol=1e-12)
    np.testing.assert_allclose(st.centroid_shift({"c1": 0.5}, 3.0), 3.0 * a, atol=1e-12)
    assert state is not None


def test_runtime_rank_with_the_centroid_operator():
    from server.plugins.steering.recommendation.latent_runtime import LatentRuntime

    runtime = LatentRuntime.__new__(LatentRuntime)
    runtime.slider_scale = 2.0
    runtime.steering = st = _steering()
    seed = st.items[[1, 4, 7]].mean(axis=0)
    state = st.user_state(seed)
    beta = 2.15
    ranked = runtime.rank(seed, {}, 0.2, operator="latent-centroid", beta=beta)
    assert np.array_equal(ranked["scores"], ranked["base_scores"])
    assert ranked["moved_share"] == 0.0 and ranked["cluster_values"] == {}
    adjustments = {"2": 1.2, "3": 1.2, "4": 1.2, "7": -2.0}
    ranked = runtime.rank(seed, adjustments, 0.2, operator="latent-centroid", beta=beta)
    values = ranked["cluster_values"]
    assert values == {"c1": pytest.approx(0.6), "c4": pytest.approx(-1.0)}
    shift = st.centroid_shift(values, beta)
    np.testing.assert_allclose(ranked["scores"], st.items @ (seed + shift), rtol=0, atol=1e-10)
    assert ranked["moved_share"] == pytest.approx(np.linalg.norm(shift) / np.linalg.norm(seed))


def test_suggestions_preview_with_the_centroid_operator():
    st = _steering()
    state = st.user_state(st.items[[0, 1, 2]].mean(axis=0))
    ids = list(st.cluster_map)
    concepts = ls.concept_matrix(st.item_codes, st.cluster_map)
    engine = ls.SuggestionEngine(st, ids, ls.concept_ease(concepts.T @ concepts), {c: c for c in ids}, concepts)
    assert engine.suggest(state, 0.5, top_n=5, operator="latent-centroid", beta=0.0) == []
    rows = engine.suggest(state, 0.5, top_n=5, operator="latent-centroid", beta=2.0)
    for row in rows:
        carriers = concepts[row["entering_item_indices"], ids.index(row["cluster_id"])] > 0
        if row["kind"] == "explore":
            assert carriers.sum() >= 2 and carriers[0]
    with pytest.raises(ValueError):
        engine.suggest(state, 0.5, operator="latent-centroid")  # beta is required


# -- the encoder step (latent-encoder, docs/equations.md §15) -----------------------


def test_encoder_directions_solve_the_prototype_and_are_centred():
    st = _steering()
    D = st.encoder_directions
    assert D.shape == (len(st.centroid_ids), st.items.shape[1])
    for j, c in enumerate(st.centroid_ids):
        units = st.cluster_map[c]
        w = st.cluster_direction(c, np.zeros(st.encoder_w.shape[1]))[units]
        assert w.min() >= 0 and w.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(st.encoder_w[:, units].T @ D[j], w, atol=1e-9)
        assert abs(D[j].sum()) < 1e-9
    assert st.encoder_directions is D  # built once


def test_encoder_step_equals_the_spike_formula():
    st = _steering()
    state = st.user_state(st.items[[1, 4, 7]].mean(axis=0))
    values, beta = {"c1": 0.6, "c4": -1.0, "c0": 5.0}, 12.0123  # c0 is clipped to 1
    # spike_encoder_step.py: h' = h + beta * sigma * v * pinv(W_e,M P) w_c, summed over concepts
    expected = np.zeros_like(state.h)
    for c, v in (("c1", 0.6), ("c4", -1.0), ("c0", 1.0)):
        units = list(st.cluster_map[c])
        we = st.encoder_w[:, units].T
        wp = we - we.mean(axis=1, keepdims=True)
        w = st.cluster_direction(c, np.zeros(st.encoder_w.shape[1]))[units]
        expected += v * (np.linalg.pinv(wp) @ w)
    expected = state.h + beta * state.sigma * expected
    shift = st.encoder_shift(values, beta, state.sigma)
    np.testing.assert_allclose(state.h + shift, expected, atol=1e-9)
    z_new = st.edit_with_operator(state.z, values, "latent-encoder", beta=beta, state=state)
    np.testing.assert_allclose(st.scores(state, z_new), st.items @ expected, rtol=0, atol=1e-8)
    assert st.step_shift(values, "latent-encoder", beta, state) is not None
    with pytest.raises(ValueError):
        st.edit_with_operator(state.z, values, "latent-encoder", beta=beta)
    with pytest.raises(ValueError):
        st.edit_with_operator(state.z, values, "latent-encoder", state=state)
    np.testing.assert_array_equal(st.edit_encoder_from_cluster_values(state, {}, beta), state.z)


def test_runtime_defaults_beta_per_operator():
    from server.plugins.steering.constants import default_latent_beta
    from server.plugins.steering.recommendation.latent_runtime import LatentRuntime

    runtime = LatentRuntime.__new__(LatentRuntime)
    runtime.slider_scale = 2.0
    runtime.steering = st = _steering()
    seed = st.items[[1, 4, 7]].mean(axis=0)
    state = st.user_state(seed)
    adjustments = {"2": 1.2, "3": 1.2, "4": 1.2, "7": -2.0}
    for op in ("latent-additive", "latent-centroid", "latent-encoder"):
        default = runtime.rank(seed, adjustments, 0.2, operator=op)
        explicit = runtime.rank(seed, adjustments, 0.2, operator=op, beta=default_latent_beta(op))
        np.testing.assert_array_equal(default["scores"], explicit["scores"])
        assert default["moved_share"] == explicit["moved_share"]
    ranked = runtime.rank(seed, adjustments, 0.2, operator="latent-encoder")
    shift = st.encoder_shift(ranked["cluster_values"], 12.0123, state.sigma)
    np.testing.assert_allclose(ranked["scores"], st.items @ (seed + shift), rtol=0, atol=1e-8)
    assert ranked["moved_share"] == pytest.approx(np.linalg.norm(shift) / np.linalg.norm(seed))


def test_suggestions_preview_with_the_encoder_operator():
    st = _steering()
    state = st.user_state(st.items[[0, 1, 2]].mean(axis=0))
    ids = list(st.cluster_map)
    concepts = ls.concept_matrix(st.item_codes, st.cluster_map)
    engine = ls.SuggestionEngine(st, ids, ls.concept_ease(concepts.T @ concepts), {c: c for c in ids}, concepts)
    assert engine.suggest(state, 0.5, top_n=5, operator="latent-encoder", beta=0.0) == []
    engine.suggest(state, 0.5, top_n=5, operator="latent-encoder", beta=12.0123)
    with pytest.raises(ValueError):
        engine.suggest(state, 0.5, operator="latent-encoder")  # beta is required


def test_latent_encoder_config_normalisation_and_beta_knob():
    from server.plugins.steering.constants import DEFAULT_LATENT_ENCODER_BETA
    from server.plugins.steering.study_config import get_reranking_settings, normalize_study_config

    assert DEFAULT_LATENT_ENCODER_BETA == 12.0123
    conf = normalize_study_config(
        {"reranking_strategy": " Latent-Encoder ", "latent_encoder_beta": 7.5,
         "models": [{"id": "a", "latent_encoder_beta": 9.0}, {"id": "b"}]}
    )
    assert conf["reranking_strategy"] == "latent-encoder"
    assert get_reranking_settings(conf, conf["models"][0])[1]["latent_encoder_beta"] == 9.0
    assert get_reranking_settings(conf, conf["models"][1])[1]["latent_encoder_beta"] == 7.5
    plain = normalize_study_config({"reranking_strategy": "latent-encoder"})
    assert get_reranking_settings(plain, plain["models"][0])[1]["latent_encoder_beta"] == 12.0123


def test_default_beta_per_operator_and_single_choice_of_beta():
    from server.plugins.steering.constants import default_latent_beta, latent_beta

    assert default_latent_beta("latent-share") is None
    assert default_latent_beta("latent-additive") == 3.7
    assert default_latent_beta("latent-centroid") == 2.15
    assert default_latent_beta("latent-encoder") == 12.0123
    assert latent_beta("latent-share", {"latent_additive_beta": 1.0}) is None
    assert latent_beta("latent-encoder", {"latent_encoder_beta": 4, "latent_centroid_beta": 1}) == 4.0
    assert latent_beta("latent-centroid", None) == 2.15


def test_encoder_prefixes():
    qwen = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
    assert ls.encoder_prefixes("Qwen/Qwen3-Embedding-0.6B") == (qwen, "")
    assert ls.encoder_prefixes("BAAI/bge-small-en-v1.5") == (
        "Represent this sentence for searching relevant passages: ",
        "",
    )
    assert ls.encoder_prefixes("intfloat/e5-small-v2") == ("query: ", "passage: ")
    assert ls.encoder_prefixes("sentence-transformers/all-MiniLM-L6-v2") == ("", "")


def _bare(parsed):
    """(text without cue words, sign) per clause: the text that is embedded."""
    cues = ls._NEGATIVE_CUES | ls._POSITIVE_CUES
    return [(" ".join(w for w in p.split() if w.lower() not in cues), s) for p, s in parsed]


@pytest.mark.parametrize(
    "text, expected",
    [
        # A line break is white space, never a clause boundary.
        ("slow, atmospheric science fiction without\naction", [("slow atmospheric science fiction", 1), ("action", -1)]),
        ("slow, atmospheric science fiction without\r\n  action", [("slow atmospheric science fiction", 1), ("action", -1)]),
        ("slow, atmospheric science fiction without action", [("slow atmospheric science fiction", 1), ("action", -1)]),
        ("less violence, more feel-good comedy", [("violence", -1), ("feel-good comedy", 1)]),
        # The sign stays until the next cue word or the end of the sentence (study author, 2026-12-25): a list
        # after "less" is lowered as a whole; a new sentence and "but" start again with "more".
        ("less violence, romance", [("violence", -1), ("romance", -1)]),
        ("less romance, violence and gore", [("romance", -1), ("violence", -1), ("gore", -1)]),
        ("no horror, gore or violence", [("horror", -1), ("gore or violence", -1)]),
        ("less romance, and violence", [("romance", -1), ("and violence", -1)]),
        ("less romance, more action, comedy", [("romance", -1), ("action", 1), ("comedy", 1)]),
        ("comedy without romance, thrillers", [("comedy", 1), ("romance", -1), ("thrillers", -1)]),
        ("less romance. violence", [("romance", -1), ("violence", 1)]),
        ("less romance but action", [("romance", -1), ("action", 1)]),
        # A part after a comma that opens with a quantity or degree word is a request of its own.
        ("no romance, a bit of comedy", [("romance", -1), ("a bit of comedy", 1)]),
        ("no horror, a lot of action", [("horror", -1), ("a lot of action", 1)]),
        ("less romance, very dark thrillers", [("romance", -1), ("very dark thrillers", 1)]),
        ("less romance, much less violence", [("romance", -1), ("much violence", -1)]),
        # A comma between plain words lists adjectives.
        ("dark, gritty crime thrillers", [("dark gritty crime thrillers", 1)]),
        ("comedy, romance, less horror", [("comedy romance", 1), ("horror", -1)]),
        ("comedy without romance", [("comedy", 1), ("romance", -1)]),
        ("less romance and violence", [("romance", -1), ("violence", -1)]),
        ("something funny but not stupid", [("something funny", 1), ("stupid", -1)]),
        # A cue with nothing after it never flips the phrase before it: dropped at the end,
        # carried to the next chunk otherwise.
        ("more sci-fi without", [("sci-fi", 1)]),
        ("more sci-fi without. action", [("sci-fi", 1), ("action", -1)]),
        ("more sci-fi without\n\naction", [("sci-fi", 1), ("action", -1)]),
    ],
)
def test_parse_request_line_breaks_commas_and_dangling_cues(text, expected):
    assert _bare(ls.parse_request(text)) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        # "love" is a cue only as a verb after a subject; the noun is content and stays in the phrase.
        ("a love story", [("a love story", 1)]),
        ("no love stories", [("no love stories", -1)]),
        ("war and love", [("war", 1), ("love", 1)]),
        ("I love dark thrillers", [("I love dark thrillers", 1)]),
        ("I don't love horror", [("I don't love horror", -1)]),
        # The verb sets the sign like "want": after "less ...," it starts a raised phrase.
        ("less romance, I love action", [("less romance", -1), ("I love action", 1)]),
    ],
)
def test_love_is_a_cue_only_as_a_verb(text, expected):
    assert ls.parse_request(text) == expected
    assert "love" not in ls._POSITIVE_CUES


@pytest.mark.parametrize(
    "text, signs",
    [
        # The verb "love" starts a new raised request without a comma and without a subject.
        ("no horror I love comedies", [-1, 1]),
        ("less romance I'd love action", [-1, 1]),
        ("hate horror, love comedies", [-1, 1]),
        ("love action movies", [1]),
        # A new statement or a quantity after the comma is a new request for more, not an item of the list.
        ("I don't like horror, I like comedies", [-1, 1]),
        ("I don't like horror, give me comedies", [-1, 1]),
        ("no romance, some comedy", [-1, 1]),
        ("no horror, something funny", [-1, 1]),
        ("not a comedy, a drama", [-1, 1]),
        # The lists that the rule was made for stay lowered.
        ("less romance, violence and gore", [-1, -1, -1]),
        ("no horror, gore or violence", [-1, -1]),
        # Known cost of the rule: a bare wish after the comma is read as an item of the list.
        ("not scary, funny", [-1, -1]),
        # The same holds after a second item of the list: a new request is not glued to the item before it.
        ("less romance, violence, some action", [-1, -1, 1]),
        ("less romance, violence, I like comedies", [-1, -1, 1]),
        ("no horror, dark, a comedy", [-1, -1, 1]),
    ],
)
def test_sign_after_a_comma_and_the_verb_love(text, signs):
    assert [sign for _phrase, sign in ls.parse_request(text)] == signs


@pytest.mark.parametrize(
    "text, phrases",
    [
        # After a comma has ended a clause, the later commas of the sentence separate items, as "and" does.
        ("less romance, violence, gore", [("romance", -1), ("violence", -1), ("gore", -1)]),
        ("I love comedies, dramas, thrillers", [("comedies", 1), ("dramas", 1), ("thrillers", 1)]),
        ("no horror, some comedy, drama", [("horror", -1), ("comedy", 1), ("drama", 1)]),
        # Without a cue word a comma still only lists adjectives.
        ("slow, atmospheric science fiction", [("slow atmospheric science fiction", 1)]),
        ("comedy, romance, less horror", [("comedy romance", 1), ("horror", -1)]),
    ],
)
def test_items_of_a_list_after_a_cue_word_are_separate_phrases(text, phrases):
    got = ls.parse_request(text)  # phrases as typed, cue words included
    assert [sign for _phrase, sign in got] == [sign for _phrase, sign in phrases]
    assert all(want in have for (have, _), (want, _) in zip(got, phrases))


def test_parse_request_title_survives_line_breaks():
    def is_title(s):
        return s.strip().lower() == "no country for old men"

    assert ls.parse_request("like No Country\nfor Old Men", is_title) == [("like No Country for Old Men", +1)]
