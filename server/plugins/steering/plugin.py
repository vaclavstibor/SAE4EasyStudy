"""Explicit plugin contract for the SAE steering study plugin."""

import os

from flask import Blueprint, session

from server.platform.runtime import PluginMetadata, StudyPluginContract
from server.platform.shared.common import load_languages

from .constants import (
    PLUGIN_DESCRIPTION,
    PLUGIN_NAME,
    PLUGIN_VERSION,
)

bp = Blueprint(
    PLUGIN_NAME,
    __name__,
    url_prefix=f"/{PLUGIN_NAME}",
    template_folder="templates",
    static_folder="static",
)

languages = load_languages(os.path.dirname(__file__))


def get_lang():
    default_lang = "en"
    if "lang" in session and session["lang"] and session["lang"] in languages:
        return session["lang"]
    return default_lang


@bp.context_processor
def plugin_name():
    return {"plugin_name": PLUGIN_NAME}


from .routes import admin, api, study  # noqa: E402,F401
from .routes.results import journey, views  # noqa: E402,F401
from .routes.steering import actions, views as steering_views  # noqa: E402,F401

PLUGIN = StudyPluginContract(
    metadata=PluginMetadata(
        name=PLUGIN_NAME,
        version=PLUGIN_VERSION,
        description=PLUGIN_DESCRIPTION,
    ),
    blueprint=bp,
    modalities={
        "sliders": "server.plugins.steering.modalities.sliders",
        "toggles": "server.plugins.steering.modalities.toggles",
        "text": "server.plugins.steering.modalities.text",
        "examples": "server.plugins.steering.modalities.examples",
    },
    persistence_hooks={
        "models_module": "server.plugins.steering.persistence.models",
        "audit_module": "server.plugins.steering.service",
    },
    results_hooks={
        "analytics": "server.plugins.steering.results",
    },
)

# Browser events (POST /eventlog/ingest) are completed with the participant's current
# approach, condition, iteration and slot from the server-side session.
from server.platform.eventlog.routes import (  # noqa: E402
    register_completeness_provider,
    register_context_resolver,
)
from .service.completeness import check_study  # noqa: E402
from .service import export_spec  # noqa: E402,F401  (registers the export tables)
from .service.event_context import resolve_event_context  # noqa: E402

register_context_resolver(PLUGIN_NAME, resolve_event_context)
register_completeness_provider(PLUGIN_NAME, check_study)

# a questionnaire page whose link names no address inside the app posts to the participant's next step (2026-11-29)
from server.platform.participant_flow.routes import register_questionnaire_continuation  # noqa: E402

from .routes.study import questionnaire_continuation  # noqa: E402

register_questionnaire_continuation(PLUGIN_NAME, questionnaire_continuation)

# every pick and un-pick of the movie-picking page into the event log (2026-11-28)
from .service import elicitation_hooks  # noqa: E402

elicitation_hooks.install()


def get_plugin():
    return PLUGIN
