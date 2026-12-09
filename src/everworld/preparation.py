"""Validate complete preparation before finalizing or submitting a new request."""
from .store import read_json, atomic_json
from .types import World, Reference, RoutePlan
from . import video_backend


def validate_preparation(cfg, store, attempt, expected=None):
    from .provenance import validate_rgb_references
    from .reference_policy import validate_selection
    from .route_geometry import validate_route_review
    from .voices import validate_voice_references
    payload = read_json(attempt/'prepared.json')
    if expected is not None and payload != expected:
        raise ValueError('Prepared payload differs from the completed tool result')
    base = World.model_validate(read_json(attempt/'base_world.json'))
    refs = [Reference.model_validate(r) for r in read_json(attempt/'references.json')]
    provenance = validate_rgb_references(store, base, refs)
    route = RoutePlan.model_validate(read_json(attempt/'route.json')) if (attempt/'route.json').exists() else None
    path = attempt/'reference_selection.json'
    selection = read_json(path).get('selection') if path.exists() else None
    validate_voice_references(store, refs, payload['parameters'].get('audio', False),
                              (selection or {}).get('speaking_characters', []))
    audit = validate_selection(store, base, refs, route, selection,
                               video_backend.settings(cfg)['reference_budget'], provenance)
    validate_route_review(cfg, attempt, refs, world=base, provenance=provenance)
    atomic_json(path, audit)
    atomic_json(attempt/'reference_provenance.json', provenance)
    return payload
