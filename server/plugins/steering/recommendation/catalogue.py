"""Which concept catalogue a study steers with.

Three catalogues exist for an SAE:
  merged              the historical concepts: SAE features grouped by their baseline name (ids "cluster_<n>";
                      data/semantic_merged_<sae>.json; 668 concepts for TopKSAE-1024, of which the pool
                      "not_mixed" offers 224). Kept for stored studies and reproducibility.
  intervention_aware  one control per SAE feature, named from the effect of its steering step (ids "feature_<n>";
                      slider_pools/intervention_aware_<sae>.json; 456 features). Features are never merged by name.
  intervention_aware_all  experimental, custom configurations only: every named SAE feature, one control each (ids
                      "feature_<n>"; the 456 of the catalogue above plus the 567 others of the same file, which carry
                      limited naming evidence). The study uses intervention_aware.

A study's catalogue follows from its option ``slider_pool`` and from nothing else, so a stored study never changes
catalogue. Code that holds the study configuration passes the catalogue on; code deep in a request (the registry, the
latent runtime) asks ``current_catalogue()``, which is the catalogue of the study configuration the request has
normalised (``study_config.normalize_study_config`` records it) or, failing that, of the study in the session.
Outside a request it is the merged catalogue.
"""

from ..constants import (
    CATALOGUE_INTERVENTION_AWARE,
    CATALOGUE_INTERVENTION_AWARE_ALL,
    CATALOGUE_MERGED,
    INTERVENTION_AWARE_ALL_POOL,
    INTERVENTION_AWARE_POOL,
)

CATALOGUES = (CATALOGUE_MERGED, CATALOGUE_INTERVENTION_AWARE, CATALOGUE_INTERVENTION_AWARE_ALL)
_G_KEY = "_steering_concept_catalogue"


def catalogue_of_pool(pool) -> str:
    """The catalogue a ``slider_pool`` value belongs to."""
    pool = str(pool or "").strip().lower()
    if pool == INTERVENTION_AWARE_POOL:
        return CATALOGUE_INTERVENTION_AWARE
    if pool == INTERVENTION_AWARE_ALL_POOL:
        return CATALOGUE_INTERVENTION_AWARE_ALL
    return CATALOGUE_MERGED


def catalogue_of_config(conf) -> str:
    return catalogue_of_pool((conf or {}).get("slider_pool"))


def normalize_catalogue(catalogue) -> str:
    catalogue = str(catalogue or "").strip().lower()
    if catalogue and catalogue not in CATALOGUES:
        raise ValueError(f"unknown concept catalogue: {catalogue!r} ({', '.join(CATALOGUES)})")
    return catalogue or current_catalogue()


def remember_catalogue(conf) -> None:
    """Record the catalogue of a study configuration for the rest of the request (no-op outside a request)."""
    if not isinstance(conf, dict) or not conf:
        return
    try:
        from flask import g, has_request_context
    except Exception:  # pragma: no cover - flask is always there in the server
        return
    if has_request_context():
        setattr(g, _G_KEY, catalogue_of_config(conf))


def current_catalogue() -> str:
    try:
        from flask import g, has_request_context, session
    except Exception:  # pragma: no cover
        return CATALOGUE_MERGED
    if not has_request_context():
        return CATALOGUE_MERGED
    known = getattr(g, _G_KEY, None)
    if known:
        return known
    catalogue = CATALOGUE_MERGED
    study_id = session.get("user_study_id")
    if study_id is not None:
        try:
            from server.platform.shared.common import load_user_study_config

            catalogue = catalogue_of_config(load_user_study_config(study_id))
        except Exception:
            # no study to read: the merged catalogue. A study of the other catalogue then fails loudly on its
            # first concept id ("feature_<n>" is not a merged concept), so nothing is steered by a wrong name.
            catalogue = CATALOGUE_MERGED
    setattr(g, _G_KEY, catalogue)
    return catalogue
