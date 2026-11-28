"""Participant-facing elicitation API endpoints."""

import traceback

from flask import jsonify, request, session

from server.platform.shared.common import get_tr

from ..plugin import bp, get_lang, languages
from ..service import audit


def _with_plots(rows):
    """Copies of elicitation rows with the movie's plot ("overview", shown on hover). Only the response carries it:
    the session and the event log keep the rows as they were."""
    try:
        from server.plugins.utils.data_loading import load_ml_dataset

        from ..recommendation.service import load_tmdb_overviews

        plots = load_tmdb_overviews()
        index_to_id = load_ml_dataset().movie_index_to_id
    except Exception as exc:  # the plot is a nicety: never break elicitation over it
        print(f"[elicitation] plots unavailable: {exc}")
        return rows
    out = []
    for row in rows:
        row = dict(row)
        try:
            row["overview"] = plots.get(int(index_to_id[int(row["movie_idx"])]), "")
        except (KeyError, TypeError, ValueError):
            row["overview"] = ""
        out.append(row)
    return out


@bp.route("/get-initial-data", methods=["GET"])
def get_initial_data():
    try:
        if "elicitation_movies" not in session:
            session["elicitation_movies"] = []
        el_movies = session["elicitation_movies"]

        from server.plugins.utils.preference_elicitation import load_data_2

        rows = load_data_2(el_movies)
        tr = get_tr(languages, get_lang())
        for row in rows:
            if "genres" in row:
                row["movie"] = (
                    row["movie"]
                    + " "
                    + "|".join([tr(f"genre_{genre.lower()}") for genre in row["genres"]])
                )
        el_movies.extend(rows)
        session["elicitation_movies"] = el_movies
        # the page behind the consent button loads its movies: consent given (logged once; 2026-11-28)
        participation_id = session.get("participation_id")
        if participation_id and session.get("consent_logged") != participation_id:
            audit.record_consent_given(participation_id=participation_id)
            session["consent_logged"] = participation_id
        return jsonify(_with_plots(el_movies))
    except Exception as exc:
        print(f"Error in get_initial_data: {exc}")
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@bp.route("/item-search", methods=["GET"])
def item_search():
    pattern = request.args.get("pattern")
    if not pattern:
        return jsonify([])
    try:
        from server.plugins.utils.preference_elicitation import search_for_movie

        lang = get_lang()
        tr = get_tr(languages, lang) if lang != "en" else None
        results = search_for_movie("movie", pattern, tr)
        participation_id = session.get("participation_id")
        if participation_id:
            audit.record_event(
                "elicitation-search",
                participation_id=participation_id,
                allow_no_approach=True,
                source="search",
                search_query=pattern,
                raw_payload={
                    "query": pattern,
                    "result_count": len(results),
                    "results": results[:10],
                },
                approach_order=session.get("approach_order"),
            )
        return jsonify(_with_plots(results))
    except Exception as exc:
        print(f"Error in item_search: {exc}")
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500
