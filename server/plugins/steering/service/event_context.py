"""Server-side context (approach, condition, iteration, slot) for browser events."""

import json

from server.plugins.steering.persistence.models import SaeApproachRun


def resolve_event_context(participation, flask_session):
    """Defaults for a browser event: where in the study the participant is now."""
    ctx = {}
    try:
        extra = json.loads(participation.extra_data) if participation.extra_data else {}
        if isinstance(extra, dict) and isinstance(extra.get("assignment_slot"), int):
            ctx["order_slot"] = extra["assignment_slot"]
    except ValueError:
        pass
    phase = flask_session.get("current_phase")
    if isinstance(phase, int):
        ctx["approach_index"] = phase
        run = SaeApproachRun.query.filter(
            SaeApproachRun.participation_id == participation.id,
            SaeApproachRun.approach_index == phase,
        ).first()
        if run is not None:
            ctx["approach_id"] = run.approach_id
            ctx["condition"] = run.steering_mode
    iteration = flask_session.get("iteration")
    if isinstance(iteration, int):
        ctx["iteration"] = iteration
    return ctx
