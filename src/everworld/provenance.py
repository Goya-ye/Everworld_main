"""RGB scene references must derive from observed frames, never planned views."""
from .store import read_json


def observed_source(store, world, artifact_id, *, allow_pending=False):
    # Follow only the EDIT TARGET. Supporting images and projection parents do
    # not establish that the depicted camera view/place was ever observed.
    originals = {
        f.artifact_id: f for f in world.frames.values()
        if (allow_pending or f.cut_id in world.accepted_cut_ids)
        and (f.pose is None or f.pose.provenance != 'planned')
    }
    current = artifact_id
    lineage = []
    while current not in lineage:
        path = store.asset(current)
        lineage.append(current)
        if current in originals:
            f = originals[current]
            return {'frame_id': f.id, 'artifact_id': f.artifact_id,
                    'cut_id': f.cut_id, 'frame_index': f.index, 'timestamp': f.timestamp,
                    'scene_id': f.scene_id, 'view_id': f.view_id, 'lineage': lineage}
        manifest = read_json(path.with_suffix(path.suffix + '.json'))
        if manifest['kind'] not in ('edited_environment', 'edited_anchor'):
            break
        parents = manifest.get('parents', [])
        if not parents:
            break
        # Older immutable manifests recorded the target as the FIRST parent.
        target = manifest.get('metadata', {}).get('target_artifact_id', parents[0])
        if target != parents[0]:
            break
        current = target
    raise ValueError(
        f'RGB reference {artifact_id} must originate from an observed frame '
        'of an approved clip (or an edit of that same view). Planned projections '
        'are support only; do not create an unseen destination reference. '
        'For A -> unseen B, use observed A/entrance views and let Wan first generate B.'
    )


def validate_rgb_references(store, world, references):
    provenance = []
    for ref in references:
        if ref.kind in ('environment', 'destination', 'transition'):
            source = observed_source(store, world, ref.artifact_id)
        elif ref.kind == 'cutout':
            path = store.asset(ref.artifact_id)
            manifest = read_json(path.with_suffix(path.suffix + '.json'))
            if manifest['kind'] != 'cutout' or not manifest.get('parents'):
                raise ValueError('Cutout reference must be an evidenced object crop, not a scene image')
            source = observed_source(store, world, manifest['parents'][0])
        elif ref.kind == 'object_appearance':
            path = store.asset(ref.artifact_id)
            manifest = read_json(path.with_suffix(path.suffix + '.json'))
            parents = manifest.get('parents', [])
            metadata = manifest.get('metadata', {})
            if (ref.media_type != 'reference_image' or manifest['kind'] != 'edited_object_appearance'
                or not parents or metadata.get('purpose') != 'appearance_only'
                or metadata.get('geometry_evidence') is not False
                or metadata.get('occlusion_completion') != 'inferred_not_observed'
                or len(metadata.get('object_ids', [])) != 1):
                raise ValueError('Object appearance reference must be an evidenced editor illustration with inferred completion recorded')
            for parent in parents:
                original = observed_source(store, world, parent)
                if original['artifact_id'] != parent:
                    raise ValueError('Object appearance sources must be accepted ORIGINAL RGB')
            source = observed_source(store, world, parents[0])
        else:
            continue  # Character sheet, continuation and projection have separate rules.
        provenance.append({'reference_artifact_id': ref.artifact_id,
                           'kind': ref.kind, 'observed_source': source})
    return provenance
