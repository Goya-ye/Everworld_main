"""Motion-based segmentation planning and bounded ingestion recovery."""
import json
from pathlib import Path

import cv2
import numpy as np

from .media import contact_sheet
from .sampling import map_sam_prompts, segmentation_directory
from .store import atomic_json, digest, read_json

POLICY_VERSION = 2
MOTION_POLICY = '''Select people, animals, and physical objects or parts that actually move,
rotate, articulate, or deform relative to the surrounding scene in the observed footage.
Camera motion is not object motion. Being mentioned, touched, sat on, or used as a support
is not sufficient: preserve stationary sofas, cushions, tables, cabinets and architecture.
A stationary television is not a dynamic SAM target merely because its displayed content
changes. Likewise, screen imagery, reflections, illumination and magical glow alone are
not physical-motion targets. Do not select depicted people/objects inside a stationary
screen as though they occupied the surrounding room. Do not add a separate screen or
reflection exclusion policy. After entry into a depicted world, its observed stationary
walls, floor and furnishings are the current environment and must remain unmasked.
Mask only the moving part where possible (a swinging door leaf, not its frame or wall).
Use short visual class names such as person, not character proper names. Judge actual
video evidence rather than assuming the requested action succeeded. If a target appears,
ceases moving, disappears, or changes identity across a scene boundary, provide its
inclusive start_frame/end_frame scope; never carry an earlier target into unrelated space.
'''

ALIGNMENT_ERRORS = (
    'Static overlap alignment failed',
    'Insufficient static overlap; cannot merge scene',
    'Alignment residual too high',
    'Degenerate alignment',
)


def normalize_prompts(value, rows, defaults):
    """Validate all queries before starting SAM; scopes use original frame indices."""
    if not isinstance(value, list):
        raise ValueError('prompts must be a list')
    indices = [r['index'] for r in rows]
    allowed = {'text', 'frame_index', 'points', 'point_labels', 'obj_id',
               'bounding_boxes', 'bounding_box_labels', 'start_frame', 'end_frame'}
    aliases = dict.fromkeys(('boy', 'girl', 'man', 'woman', 'child', 'children',
                             'people', 'human'), 'person')
    result = []
    for item in value:
        if not isinstance(item, dict) or set(item) - allowed:
            raise ValueError('Unknown SAM prompt fields; use only the supplied contract')
        p = dict(item)
        for field in ('frame_index', 'start_frame', 'end_frame'):
            if field in p and (type(p[field]) is not int or p[field] not in indices):
                raise ValueError(f'{field} must be a supplied original sampled frame index')
        p.setdefault('frame_index', indices[0])
        start, end = p.get('start_frame', indices[0]), p.get('end_frame', indices[-1])
        if not start <= p['frame_index'] <= end:
            raise ValueError('SAM anchor must lie inside start_frame/end_frame')
        if 'points' in p and ('text' in p or 'bounding_boxes' in p):
            raise ValueError('SAM point prompts cannot be combined with text or boxes; use points with point_labels/obj_id only, or a separate text/box query')
        if 'text' in p:
            if not isinstance(p['text'], str) or not p['text'].strip():
                raise ValueError('SAM text must be a nonempty visual class')
            p['text'] = aliases.get(p['text'].lower(), p['text'].strip())
        if not any(p.get(k) for k in ('text', 'points', 'bounding_boxes')):
            raise ValueError('SAM prompt needs text, points, or one box')
        for field, labels, size in (('points', 'point_labels', 2),
                                    ('bounding_boxes', 'bounding_box_labels', 4)):
            if field not in p:
                continue
            coords = p[field]
            if not isinstance(coords, list) or not coords:
                raise ValueError(f'{field} must be a nonempty list')
            if field == 'bounding_boxes' and len(coords) != 1:
                raise ValueError('SAM accepts one initial box per query; split multiple boxes into separate queries')
            for xy in coords:
                if not isinstance(xy, list) or len(xy) != size or any(
                        type(x) not in (int, float) or not 0 <= x <= 1 for x in xy):
                    raise ValueError(f'{field} must use normalized coordinates')
                if size == 4 and (xy[2] <= 0 or xy[3] <= 0 or xy[0]+xy[2] > 1.000001 or xy[1]+xy[3] > 1.000001):
                    raise ValueError('Box must fit inside the image as x,y,width,height')
            if not isinstance(p.get(labels), list) or len(p[labels]) != len(coords) or any(type(x) is not int or x not in (0, 1) for x in p[labels]):
                raise ValueError(f'{labels} must match {field} with binary labels')
        if 'points' in p and (type(p.get('obj_id')) is not int or p['obj_id'] < 0):
            raise ValueError('Point prompts require a nonnegative integer obj_id')
        if p not in result:
            result.append(p)
    for concept in defaults:
        if not any(p.get('text') == concept for p in result):
            result.append({'text': concept, 'frame_index': indices[0]})
    return result


def diagnostics(rows, masks, directory):
    """Return original-index overlays and per-track coverage, not guessed corrections."""
    directory.mkdir(parents=True, exist_ok=True)
    stats, visuals = [], []
    for row in rows:
        name = f'{row["index"]:08d}.png'
        mask = cv2.imread(str(masks/name), 0)
        if mask is None:
            continue
        active = mask > 0
        tracks = []
        for path in masks.glob('prompt*_object*/'+name):
            track = cv2.imread(str(path), 0)
            if track is not None:
                tracks.append({'track': path.parent.name, 'fraction': float((track > 0).mean())})
        stats.append({'frame_index': row['index'], 'dynamic_fraction': float(active.mean()),
                      'largest_tracks': sorted(tracks, key=lambda x: -x['fraction'])[:3]})
        rgb = cv2.imread(row['path'])
        rgb[active] = (rgb[active]*.4 + np.array([0, 0, 255])*.6).astype('uint8')
        path = directory/f'{row["index"]:08d}.jpg'
        cv2.imwrite(str(path), rgb)
        visuals.append({'path': str(path), 'id': str(row['index']), 'index': row['index']})
    sheets = []
    for offset in range(0, len(visuals), 16):
        path = directory/f'masks_{offset//16:03d}.jpg'
        contact_sheet(visuals[offset:offset+16], path)
        sheets.append(path)
    atomic_json(directory/'coverage.json', stats)
    return stats, sheets


def ingest(harness, rows, sample_root, attempt, world, instruction, sheets, *,
           codex, worker, session_type, reconstruct):
    """Retry mask decisions only for evidenced alignment/format failures; retain gates."""
    cfg, store = harness.cfg, harness.store
    path = sample_root/'segmentation_recovery.json'
    identity = {'policy_version': POLICY_VERSION, 'samples': digest(sample_root/'manifest.json')}
    state = read_json(path) if path.exists() else {'identity': identity, 'used': 0, 'prompts': None, 'failures': []}
    if state['identity'] != identity:
        raise ValueError('Segmentation recovery belongs to different samples or policy')
    if state.get('cannot_repair'):
        raise RuntimeError('Brain cannot repair segmentation: '+state['cannot_repair'])
    budget = cfg['sam3'].get('max_recovery_rounds', 2)
    if type(budget) is not int or budget < 0:
        raise ValueError('sam3.max_recovery_rounds must be a nonnegative integer')
    previous = [f.id for f in world.frames.values() if f.cut_id in world.accepted_cut_ids and f.rgbd_path][-3:]
    while True:
        if state['used'] > budget:
            raise RuntimeError('Segmentation recovery budget exhausted; inspect '+str(path))
        revision = state['used']
        review_dir = sample_root/f'brain_segment_v{POLICY_VERSION}_{revision:03d}'
        try:
            if state['prompts'] is None:
                feedback = state['failures'][-1] if state['failures'] else None
                images = sheets + [Path(p) for p in (feedback or {}).get('images', [])]
                request = (MOTION_POLICY + '\nReturn JSON {"prompts":[{"text":"person","frame_index":0}],"rationale":"..."}. '
                    'Use only original sampled indices. Optional start_frame/end_frame limit each query to its observed active interval. '
                    'Use EITHER text (optionally with ONE normalized bounding_boxes:[[x,y,width,height]], bounding_box_labels:[1]), OR normalized points:[[x,y]], point_labels:[1], obj_id:0 WITHOUT text or boxes. '
                    'No other prompt fields. Empty prompts are allowed when no qualifying objects are observed. '
                    'Do not change geometry thresholds, video, story, or approval. If feedback shows masks were already correct, '
                    'return {"cannot_repair":"reason"} rather than inventing a mask change.\nSamples: '+json.dumps([r['index'] for r in rows])+
                    '\nUser action (not observed truth): '+instruction+'\nCorrection feedback: '+json.dumps(feedback))
                with codex(cfg) as brain:
                    text, _ = brain.ask(request, images, review_dir)
                if text.startswith('```'):
                    text = text.split('\n', 1)[1].rsplit('```', 1)[0]
                answer = json.loads(text)
                if not isinstance(answer, dict):
                    raise ValueError('Segmentation decision must be a JSON object')
                if answer.get('cannot_repair'):
                    state['cannot_repair'] = str(answer['cannot_repair'])
                    atomic_json(path, state)
                    raise RuntimeError('Brain cannot repair segmentation: '+state['cannot_repair'])
                prompts = normalize_prompts(answer.get('prompts'), rows, cfg['sam3']['default_concepts'])
                if feedback and prompts == feedback.get('prompts'):
                    raise ValueError('Unchanged segmentation plan cannot repair the preceding failure')
                state['prompts'] = prompts
                atomic_json(path, state)
            prompts = normalize_prompts(state['prompts'], rows, cfg['sam3']['default_concepts'])
        except ValueError as exc:
            state['failures'].append({'error': str(exc), 'kind': 'decision_format', 'prompts': state.get('prompts')})
            state.update(used=revision+1, prompts=None)
            atomic_json(path, state)
            continue
        sam_prompts = map_sam_prompts(prompts, rows)
        segmentation = segmentation_directory(attempt, cfg, rows, sam_prompts)
        masks = segmentation/'masks'
        reconstruction = attempt/'reconstruction'/('segmentation_'+segmentation.name)
        # A failed pass must not leak its partially assigned poses into another pass.
        for row in rows:
            frame = world.frames[row['id']]
            frame.pose = None
            frame.rgbd_path = None
        try:
            with session_type(cfg, reconstruction) as session:
                if not (masks/'manifest.json').exists():
                    session.prewarm()
                    if masks.exists():
                        n = len(list(segmentation.glob('interrupted_masks_*')))
                        masks.rename(segmentation/f'interrupted_masks_{n:03d}')
                    worker(cfg, 'sam3', {'frames_dir': str(sample_root/'frames'),
                           'prompts': sam_prompts, 'output': str(masks)}, segmentation)
                for row in rows:
                    frame = world.frames[row['id']]
                    frame.mask_artifact_id = store.put(masks/f'{row["index"]:08d}.png', 'dynamic_mask', [frame.artifact_id])
                reconstruct(cfg, store, world, [r['id'] for r in rows], masks, reconstruction, previous, session=session)
        except ValueError as exc:
            if str(exc) not in ALIGNMENT_ERRORS:
                raise
            stats, overlays = diagnostics(rows, masks, sample_root/f'segmentation_failure_{revision:03d}')
            failure = {'kind': 'alignment', 'error': str(exc), 'prompts': prompts,
                       'masks': str(masks), 'coverage': stats, 'images': [str(p) for p in overlays],
                       'instruction': 'Inspect original RGB and per-track masks. Correct only actual motion exclusions or their temporal scope. Alignment failure alone does not prove a mask error.'}
            state['failures'].append(failure)
            state.update(used=revision+1, prompts=None)
            atomic_json(path, state)
            store.event('segmentation_recovery', {'round': revision+1, 'error': str(exc), 'evidence': str(path)})
            continue
        instances = []
        for p in sorted(masks.glob('prompt*_object*/*.png')):
            row = next(r for r in rows if r['index'] == int(p.stem))
            source = world.frames[row['id']].artifact_id
            sha = store.put(p, 'instance_mask', [source], {'track': p.parent.name})
            instances.append({'artifact_id': sha, 'object': p.parent.name, 'frame_index': int(p.stem)})
        state['completed'] = True
        atomic_json(path, state)
        return prompts, masks, instances
