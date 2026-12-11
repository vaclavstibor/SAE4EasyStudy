"""Condition C: the marks of the block's earlier requests, for the collapsed history (2026-12-11).

The history lists each earlier mark (movie title, more or less) and, with the study option ``click_history_editable``
(default on), lets the participant take one out. Taking a mark out is the existing state operation on the block's marks
(``example_marks.remove`` stores the request's marks again without it); the next "Update recommendations" computes the
one step from the marks that remain, exactly as for sliders and text. Nothing here touches the step mathematics.
Keep free of heavy imports.
"""

from __future__ import annotations

from typing import List

from . import audit, example_marks


def titles(conf: dict, movie_ids) -> dict:
    """``{movie_id: title}`` from the dataset (a movie not found keeps its id as the title)."""
    ids = sorted({int(m) for m in movie_ids})
    if not ids:
        return {}
    try:
        from ..study_config import get_study_dataset_variant

        loader = audit.load_ml_dataset(ml_variant=get_study_dataset_variant(conf))
        index = loader.movies_df_indexed
        return {m: str(index.loc[m].title) if m in index.index else str(m) for m in ids}
    except Exception:  # the history must never break the page: the title falls back to the id
        return {m: str(m) for m in ids}


def entries(conf: dict) -> List[dict]:
    """``[{"round", "movie_id", "title", "direction"}]``, oldest first (what the page's history shows)."""
    marks = example_marks.history()
    names = titles(conf, [m["movie_id"] for m in marks])
    return [dict(m, title=names.get(m["movie_id"], str(m["movie_id"]))) for m in marks]
