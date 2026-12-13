"""Study setup and administration endpoints.

Who may use them (server/platform/auth/access.py): the create form and its helpers need a login; a study's monitor,
its participations' marks and its initialization are for its creator and administrators.
"""

import re
import traceback

from flask import jsonify, redirect, render_template, request

from server.platform.auth.access import (
    JSON,
    PAGE,
    by_guid_arg,
    by_guid_query,
    by_participation_arg,
    login_required_for,
    safe_continuation,
    study_required,
)
from server.platform.shared.common import get_tr

from ..constants import CATALOGUE_MERGED, DEFAULT_TOPK_SAE_MODEL_ID, PLUGIN_NAME, Modalities
from ..plugin import bp, get_lang, languages
from ..recommendation.semantic_registry import load_semantic_clusters
from ..service.initialization import long_initialization


@bp.route("/create")
@login_required_for(PAGE)
def create():
    tr = get_tr(languages, get_lang())
    params = {
        "title": tr("sae_create_title"),
        "select_dataset": tr("sae_create_select_dataset"),
        "select_base_model": tr("sae_create_select_base_model"),
        "select_sae_model": tr("sae_create_select_sae_model"),
        "select_steering_mode": tr("sae_create_select_steering_mode"),
        "num_features_display": tr("sae_create_num_features_display"),
        "num_recommendations": tr("sae_create_num_recommendations"),
        "num_iterations": tr("sae_create_num_iterations"),
        "create": tr("create"),
        "cancel": tr("cancel"),
    }
    from ..study_presets import load_study_presets

    # the one-click designs (the shipped config files, in the form's order); the page builds its custom design
    # from the first one (the three-way study), so an untouched custom design equals that file
    params["presets"] = load_study_presets()
    # how many concepts each slider pool offers (the option's labels say it; read from the data, not typed in)
    sizes = {}
    try:
        sizes["all"] = len(load_semantic_clusters(DEFAULT_TOPK_SAE_MODEL_ID, CATALOGUE_MERGED)["clusters"])
    except Exception:  # pragma: no cover - the label then names no number
        pass
    try:
        from ..recommendation.semantic_registry import load_slider_pool

        sizes["not_mixed"] = len(load_slider_pool("not_mixed"))
    except Exception:  # pragma: no cover
        pass
    try:
        sizes["intervention_aware"] = len(load_slider_pool("intervention_aware"))
    except Exception:  # pragma: no cover
        pass
    try:
        sizes["intervention_aware_all"] = len(load_slider_pool("intervention_aware_all"))
    except Exception:  # pragma: no cover
        pass
    params["slider_pool_sizes"] = sizes
    # the experimental pool's label (custom settings only): all named features, of which those outside the study
    # catalogue carry limited naming evidence
    every, selected = sizes.get("intervention_aware_all"), sizes.get("intervention_aware")
    params["experimental_pool_label"] = (
        "Experimental: all {:,} named features ({:,} with limited naming evidence)".format(every, every - selected)
        if every and selected else "Experimental: all named features (some with limited naming evidence)")
    params["questionnaire_info"] = questionnaire_info()
    return render_template("sae_steering_create.html", **params)


#: the shipped questionnaires the create form offers after an approach or at the end
SHIPPED_QUESTIONNAIRES = (
    "sae_interface_study_block_questionnaire.html",
    "sae_implicit_feedback_approach_questionnaire.html",
    "sae_explicit_feedback_approach_questionnaire.html",
    "sae_interface_study_final_questionnaire_ranks.html",
    "sae_interface_study_final_questionnaire.html",
    "sae_final_questionnaire.html",
)
_RADIO = re.compile(r"<input\b[^>]*>", re.I)


def statement_count(html: str) -> int:
    """How many statements a questionnaire asks: one per group of radio buttons (the create form counts a pasted or
    uploaded questionnaire the same way, statementCount in sae_steering_create.html)."""
    names = set()
    for tag in _RADIO.findall(html or ""):
        if re.search(r"type\s*=\s*[\"']?radio", tag, re.I):
            m = re.search(r"name\s*=\s*[\"']([^\"']+)[\"']", tag, re.I)
            if m:
                names.add(m.group(1))
    return len(names)


def questionnaire_info() -> dict:
    """{files: {file: statements}, rankings: n} for the create form's facts and choices (read from the files)."""
    from server.platform.shared.common import get_abs_project_root_path

    from ..service import ranking

    folder = get_abs_project_root_path() / "static" / "questionnairs"
    files = {}
    for name in SHIPPED_QUESTIONNAIRES:
        try:
            files[name] = statement_count((folder / name).read_text(encoding="utf-8"))
        except OSError:  # pragma: no cover - a missing file is simply not described
            pass
    return {"files": files, "rankings": len(ranking.CRITERIA)}


@bp.route("/study-presets")
@login_required_for(JSON)
def study_presets():
    """The frozen study configs the create form offers as one click (study_presets.py)."""
    from ..study_presets import load_study_presets

    return jsonify(load_study_presets())


@bp.route("/study-monitor/<guid>")
@study_required(JSON, by_guid_arg(PLUGIN_NAME))
def study_monitor_view(guid):
    """Counts without test / withdrawn participations, slot fill by order and channel, incomplete
    participations, preview links (service/study_monitor.py)."""
    from ..service.study_monitor import study_monitor

    try:
        return jsonify(study_monitor(guid))
    except LookupError:
        return jsonify({"error": "Study not found"}), 404


@bp.route("/participation/<int:participation_id>/flag", methods=["POST"])
@study_required(JSON, by_participation_arg("participation_id", PLUGIN_NAME), "Participation not found")
def flag_participation(participation_id):
    """Mark a participation as a test or as withdrawn (or clear the mark); it then leaves every export and count."""
    from server.platform.persistence.base_models import Participation
    from server.platform.persistence.db import db

    from ..service.study_monitor import FLAGS, set_flag

    data = request.get_json(force=True, silent=True) or {}
    flag = str(data.get("flag") or "")
    if flag not in FLAGS:
        return jsonify({"error": "flag must be one of %s" % ", ".join(FLAGS)}), 400
    participation = db.session.get(Participation, participation_id)
    if participation is None:
        return jsonify({"error": "Participation not found"}), 404
    extra = set_flag(participation, flag, bool(data.get("value", True)))
    return jsonify({"status": "ok", "participation_id": participation_id, "flag": flag, "value": bool(extra.get(flag))})


@bp.route("/available-datasets")
@login_required_for(JSON)  # the create form's helper
def available_datasets():
    return jsonify(
        [
            {
                "name": "MovieLens 32M Filtered",
                "id": "ml-32m-filtered",
                "description": "Curated MovieLens dataset (8328 movies)",
            }
        ]
    )


@bp.route("/available-sae-models")
@login_required_for(JSON)  # the create form's helper
def available_sae_models():
    from ..recommendation.sae_recommender import get_available_models

    return jsonify(get_available_models())


@bp.route("/available-steering-modes")
@login_required_for(JSON)  # the create form's helper
def available_steering_modes():
    return jsonify(
        [
            {
                "name": "No Steering (movie selection only)",
                "id": Modalities.NONE,
                "description": "No explicit steering controls, only movie feedback",
            },
            {
                "name": "Feature Sliders",
                "id": Modalities.SLIDERS,
                "description": "Continuous adjustment of feature strengths",
            },
            {
                "name": "Feature Toggles",
                "id": Modalities.TOGGLES,
                "description": "Binary on/off for features",
            },
            {
                "name": "Natural Language (Text)",
                "id": Modalities.TEXT,
                "description": (
                    "Describe preferences in natural language and map them to feature adjustments"
                ),
            },
            {
                "name": "Hybrid (Sliders + Text)",
                "id": Modalities.HYBRID,
                "description": "Combine direct feature controls with natural-language steering",
            },
        ]
    )


@bp.route("/available-feature-selection-algorithms")
@login_required_for(JSON)  # the create form's helper
def available_feature_selection_algorithms():
    return jsonify(
        [
            {
                "id": "personalized_grouped_topk",
                "name": "Personalized grouped Top-K",
                "description": (
                    "Personalize sliders from elicitation picks and deduplicate similar concepts."
                ),
            },
            {
                "id": "global_label_topk",
                "name": "Global label-diverse Top-K",
                "description": (
                    "Show globally strong, label-diverse features independent of elicitation."
                ),
            },
        ]
    )


@bp.route("/available-neurons")
@login_required_for(JSON)  # the create form's helper
def available_neurons():
    model_id = request.args.get("model_id") or DEFAULT_TOPK_SAE_MODEL_ID
    if not model_id or str(model_id).strip().lower() == "none":
        model_id = DEFAULT_TOPK_SAE_MODEL_ID
    try:
        semantic_clusters = load_semantic_clusters(model_id, CATALOGUE_MERGED)  # the form's helper for legacy designs
        clusters = []
        for cluster in semantic_clusters["clusters"]:
            clusters.append(
                {
                    "id": cluster["cluster_id"],
                    "label": cluster["label"],
                    "category": "latent",
                    "description": cluster.get("description", ""),
                    "score": cluster["support"],
                }
            )
        clusters.sort(key=lambda row: (-row["score"], row["label"].lower()))
        return jsonify(clusters)
    except Exception as exc:
        print(f"[available_neurons] Error: {exc}")
        traceback.print_exc()
        return jsonify([])


@bp.route("/text-evidence-stats")
@login_required_for(JSON)  # the create form's helper
def text_evidence_stats():
    """What a text map kind (``text_evidence``) grounds phrases on, for the
    create page: the sources and, for t0 / t1 / t2, the artifact's stats."""
    from ..recommendation.latent_runtime import text_evidence_info
    from ..study_config import normalize_dataset_variant

    model_id = request.args.get("model_id") or DEFAULT_TOPK_SAE_MODEL_ID
    if str(model_id).strip().lower() == "none":
        model_id = DEFAULT_TOPK_SAE_MODEL_ID
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", model_id):  # it names a file
        return jsonify({"available": False, "message": "invalid model_id"}), 400
    try:
        info = text_evidence_info(
            request.args.get("kind"),
            model_id=model_id,
            dataset_variant=normalize_dataset_variant(request.args.get("dataset")),
        )
    except ValueError as exc:
        return jsonify({"available": False, "message": str(exc)}), 400
    return jsonify(info)


@bp.route("/initialize", methods=["GET"])
@study_required(PAGE, by_guid_query(PLUGIN_NAME))
def initialize():
    """Set the study up and open it (create-user-study redirects its creator here)."""
    guid = request.args.get("guid")
    long_initialization(guid)
    return redirect(safe_continuation(request.args.get("continuation_url")))
