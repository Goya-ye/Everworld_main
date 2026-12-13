"""Brain-reviewed, visibility-scoped completion of missing mutable-asset masks."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .media import contact_sheet
from .sampling import map_sam_prompts
from .store import atomic_json, digest, read_json


def mask_hashes(directory):
    return {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob('*.png'))}


def read_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError('Unreadable segmentation mask: '+str(path))
    return mask > 0


def asset_tracks(masks, binding):
    return sorted(p for i in binding['prompt_indices'] for p in masks.glob(f'prompt{i}_object*') if p.is_dir())


def evidence(rows, masks, bindings, directory):
    """Provide native-size RGB/union pairs plus actual per-asset track coverage."""
    directory.mkdir(parents=True, exist_ok=True)
    panels, coverage = {}, []
    tracks = {key: asset_tracks(masks, value) for key, value in bindings.items()}
    for row in rows:
        index = row['index']; name = f'{index:08d}.png'
        rgb = cv2.imread(row['path']); active = read_mask(masks/name)
        overlay = rgb.copy()
        overlay[active] = (overlay[active]*.4 + np.array([0, 0, 255])*.6).astype('uint8')
        panel = directory/f'{index:08d}.jpg'
        cv2.imwrite(str(panel), np.concatenate([rgb, overlay], axis=1))
        panels[index] = panel
        counts = {}
        for key, paths in tracks.items():
            target = np.zeros(active.shape, bool)
            for path in paths:
                if (path/name).exists(): target |= read_mask(path/name)
            counts[key] = int(target.sum())
        coverage.append({'frame_index': index, 'asset_pixels': counts})
    visuals = [{'index': i, 'path': str(p)} for i, p in panels.items()]
    sheets = [contact_sheet(visuals[n:n+8], directory/f'sheet_{n//8:03d}.jpg',
                            columns=2, cell=(1000, 330)) for n in range(0, len(visuals), 8)]
    atomic_json(directory/'coverage.json', coverage)
    return panels, sheets, coverage


def frame_list(value, indices):
    if not isinstance(value, list) or any(type(i) is not int or i not in indices for i in value):
        raise ValueError('Frame indices must be original sampled indices')
    return value


def validate_repairs(repairs, rows, prompts, bindings, masks):
    if not isinstance(repairs, list) or not repairs or len(repairs) > len(rows)*len(bindings):
        raise ValueError('Provide a bounded, nonempty repairs list')
    indices = [r['index'] for r in rows]; required = set(); used = set()
    for item in repairs:
        key, pi = item.get('asset_id'), item.get('query_index')
        if key not in bindings or type(pi) is not int or pi not in bindings[key]['prompt_indices']:
            raise ValueError('Repair query must belong to the confirmed asset')
        lo, hi = item.get('start_frame'), item.get('end_frame')
        frame_list([lo, hi], indices)
        anchor = prompts[pi]['frame_index']
        if not lo <= anchor <= hi:
            raise ValueError('Repair interval must contain its existing localization anchor')
        absent = frame_list(item.get('not_visible_frames'), indices)
        if any(not lo <= i <= hi for i in absent) or anchor in absent:
            raise ValueError('Invisible samples must be inside the interval and exclude its anchor')
        if not any(read_mask(p).any() for p in masks.glob(f'prompt{pi}_object*/{anchor:08d}.png')):
            raise ValueError('Repair anchor must have an existing nonempty target track')
        visible = {(key, i) for i in indices if lo <= i <= hi and i not in absent}
        if used & visible:
            raise ValueError('Repair intervals for the same asset must not overlap')
        used.update(visible)
        # The harness supplies evidence, never chooses the visibility boundary.
        for i in [lo, hi, *absent]:
            pos = indices.index(i)
            required.update(indices[max(0, pos-1):pos+2])
        required.add(anchor)
    return required


def decide(cfg, rows, masks, bindings, prompts, directory, *, codex, review=False, feedback=None):
    panels, overview, coverage = evidence(rows, masks, bindings, directory/'evidence')
    images = list(overview)
    failed_images = [Path(p) for p in (feedback or {}).get('images', [])]
    indices = list(panels); seen = set(); history = []
    request = (
        'Review actual SAM coverage of the confirmed mutable assets in these observed frames. '
        'Each panel shows original RGB on the left and the union mask in red on the right. '
        'People and other original dynamic masks are expected. A nonzero area or a declared '
        'interval does not prove target coverage. Check the same physical asset before, during '
        'and after interaction, including small, distant, partly occluded and edge-only views. '
        'Do not confuse a clear anchor with first visibility or track into unrelated lookalikes. '
        'Request native-size image pairs when details are too small; this does not upscale images. '
        'Review missing target coverage. Overmasking is explicitly ignored: do not request details, '
        'repair, retry or block ingestion solely because an unrelated object or static surface is masked. '
        'You may record already apparent overmasking in wrong_target_frames; it is nonblocking. '
        'missing_frames and uncertain_frames refer only to missing or uncertain TARGET COVERAGE, '
        'not uncertainty about extra masked pixels. Continue checking missing coverage even if '
        'overmasking is also present. '
        'This coverage review is advisory and must not block ingestion. For tiny particles or '
        'small omissions with negligible scene-geometry impact, return status="skip" with '
        'missing_frames, wrong_target_frames, uncertain_frames and brief_evidence explaining '
        'the small impact. Judge significance from the images, not object names alone. '
        'Otherwise at most ONE scoped completion pass is available. If it cannot repair the '
        'omission, report cannot_repair; the existing masks will still be used. After the one '
        'completion, report remaining issues honestly; no further completion will be attempted. '
        'The union mask deliberately includes the configured dilation margin around SAM silhouettes. '
        'A narrow margin within union_dilation_pixels is expected protection against residual dynamic '
        'points. Keep the dilation setting unchanged. '
        'Give concise observable evidence only. No story, video or geometry changes.\n'
        'Return JSON {"status":"need_details","frame_indices":[int],"brief_evidence":"..."}, or '
        '{"status":"pass","missing_frames":[],"wrong_target_frames":[],"uncertain_frames":[],"brief_evidence":"..."}. '
    )
    if review:
        request += ('This is a fresh review of a proposed completion. Check missed target pixels '
                    'and visibility boundaries. Extra masked pixels do not fail this review. '
                    'If coverage is incomplete, return status="fail" with missing_frames, wrong_target_frames, '
                    'uncertain_frames and brief_evidence. Do not assume the proposal is correct. ')
    else:
        request += (
            'To complete missing tracks, return {"status":"repair","repairs":[{"asset_id":"...",'
            '"query_index":0,"start_frame":0,"end_frame":0,"not_visible_frames":[],"boundary_evidence":"..."}],'
            '"brief_evidence":"..."}. Use original sampled indices and existing query anchors only. '
            'Inspect neighboring samples outside both boundaries; include every identifiable portion. '
            'List fully occluded samples in not_visible_frames; never mask their occluders. '
            'Choose separate nonoverlapping intervals on reappearance, each with a clear existing anchor. '
            'Tracking will run ONLY within these intervals and add masks ONLY where all original '
            'queries for that asset are empty. It cannot replace an existing wrong or partial mask. '
            'If this operation cannot resolve missing target coverage, return '
            '{"status":"cannot_repair","missing_frames":[int],"wrong_target_frames":[], '
            '"uncertain_frames":[],"brief_evidence":"..."}. Never use cannot_repair for overmasking alone. '
        )
    request += '\nContext: '+json.dumps({'samples': indices, 'assets': bindings, 'prompts': prompts,
                                        'coverage': coverage, 'feedback': feedback,
                                        'union_dilation_pixels': cfg['sam3'].get('dilation_pixels', 0)})
    with codex(cfg) as brain:
        for turn in range(6):
            saved = directory/f'decision_{turn:02d}.json'
            if saved.exists():
                answer = read_json(saved)
            else:
                attachments = list(dict.fromkeys([*overview, *failed_images, *images, *[panels[i] for i in sorted(seen)]]))
                text, _ = brain.ask(request+'\nEvidence history: '+json.dumps(history)+
                                    '\nAttached: '+json.dumps([str(p) for p in attachments]),
                                    attachments, directory/f'brain_{turn:02d}')
                if text.startswith('```'): text = text.split('\n', 1)[1].rsplit('```', 1)[0]
                try:
                    answer = json.loads(text)
                except ValueError:
                    answer = {'status': 'invalid_json'}
                atomic_json(saved, answer)
            try:
                if not isinstance(answer, dict): raise ValueError('Decision must be a JSON object')
                status = answer.get('status')
                if status == 'need_details':
                    wanted = frame_list(answer.get('frame_indices'), indices)
                    if not wanted: raise ValueError('Detail request must not be empty')
                elif status == 'repair' and not review:
                    required = validate_repairs(answer.get('repairs'), rows, prompts, bindings, masks)
                    wanted = sorted(required-seen)
                    if not wanted: return answer
                    history.append({'boundary_confirmation_required': wanted, 'proposal': answer})
                elif status in ('pass', 'fail', 'cannot_repair', 'skip'):
                    issues = [frame_list(answer.get(k), indices) for k in
                              ('missing_frames', 'wrong_target_frames', 'uncertain_frames')]
                    if issues[1] and not issues[0] and not issues[2]:
                        return {**answer, 'status': 'accepted_overmask', 'reported_status': status}
                    if status == 'pass' and (issues[0] or issues[2]):
                        raise ValueError('Pass cannot contain unresolved target coverage issues')
                    return answer
                else:
                    raise ValueError('Unsupported mask coverage decision')
                images = [panels[i] for i in wanted]; seen.update(wanted)
                history.append(answer)
            except ValueError as exc:
                history.append({'decision': answer, 'error': str(exc)})
        return {'status': 'cannot_repair', 'brief_evidence':
                'Coverage review exhausted its evidence rounds; retain available masks and continue.',
                'evidence_directory': str(directory)}


def build_candidate(cfg, rows, prompts, bindings, base, repairs, directory, *, worker):
    """Track bounded RGB subsets and preserve every original mask pixel/instance."""
    candidate = directory/'masks'
    if (candidate/'manifest.json').exists(): return candidate
    if candidate.exists():
        candidate.rename(directory/f'interrupted_masks_{len(list(directory.glob("interrupted_masks_*"))):03d}')
    shutil.copytree(base, candidate, ignore=shutil.ignore_patterns('manifest.json', 'timings.json'))
    manifest = read_json(base/'manifest.json'); manifest['objects'] = dict(manifest.get('objects', {}))
    audit = []
    for number, repair in enumerate(repairs):
        pi = repair['query_index']; binding = bindings[repair['asset_id']]
        subset = [r for r in rows if repair['start_frame'] <= r['index'] <= repair['end_frame']]
        local = directory/f'track_{number:03d}'; frames = local/'frames'; frames.mkdir(parents=True, exist_ok=True)
        for row in subset:
            shutil.copyfile(row['path'], frames/Path(row['path']).name)
        query = {k: v for k, v in prompts[pi].items() if k not in ('start_frame', 'end_frame')}
        output = local/'masks'
        if not (output/'manifest.json').exists():
            if output.exists(): output.rename(local/f'interrupted_masks_{len(list(local.glob("interrupted_masks_*"))):03d}')
            worker(cfg, 'sam3', {'frames_dir': str(frames), 'prompts': map_sam_prompts([query], subset),
                   'output': str(output), 'force_tracker_propagation': True}, local)
        tracks = asset_tracks(base, binding)
        remapped = {}
        for track in sorted(output.glob('prompt0_object*')):
            oid = 0
            while f'prompt{pi}_object{oid}' in manifest['objects']: oid += 1
            name = f'prompt{pi}_object{oid}'; remapped[track] = name; manifest['objects'][name] = []
        for row in subset:
            index = row['index']; name = f'{index:08d}.png'
            if index in repair['not_visible_frames'] or any((p/name).exists() and read_mask(p/name).any() for p in tracks):
                continue
            original = read_mask(candidate/name); extra = read_mask(output/name)
            added = extra & ~original
            if added.any(): cv2.imwrite(str(candidate/name), (original | extra).astype('uint8')*255)
            for source, target in remapped.items():
                if (source/name).exists():
                    (candidate/target).mkdir(exist_ok=True)
                    shutil.copyfile(source/name, candidate/target/name)
                    manifest['objects'][target].append(index)
            audit.append({'asset_id': repair['asset_id'], 'frame_index': index, 'added_pixels': int(added.sum())})
    manifest['objects'] = {k: v for k, v in manifest['objects'].items() if v}
    manifest['completion'] = {'base_manifest_sha256': digest(base/'manifest.json'), 'repairs': repairs,
                              'audit': audit, 'mask_hashes': mask_hashes(candidate)}
    atomic_json(candidate/'manifest.json', manifest)
    return candidate


def complete_masks(cfg, rows, prompts, bindings, masks, directory, *, codex, worker):
    """Review coverage, optionally complete once, then continue with recorded issues."""
    bindings = {key: value for key, value in bindings.items()
                if any(prompts[i].get('text') not in ('person', 'animal') for i in value['prompt_indices'])}
    if not bindings: return masks
    identity = {'version': 4, 'base_masks': mask_hashes(masks), 'manifest': digest(masks/'manifest.json'),
                'frames': [digest(r['path']) for r in rows], 'prompts': prompts, 'assets': bindings, 'sam3': cfg['sam3']}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    directory = directory/key; directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory/'identity.json', identity)
    result = directory/'result.json'
    if result.exists():
        saved = read_json(result)
        if saved['status'] not in ('pass', 'accepted_overmask', 'accepted_incomplete'):
            raise RuntimeError('Invalid completion checkpoint; inspect '+str(result))
        output = Path(saved['masks'])
        if mask_hashes(output) != saved['mask_hashes'] or digest(output/'manifest.json') != saved['manifest_sha256']:
            raise RuntimeError('Reviewed mask evidence changed; inspect '+str(result))
        return output
    folder = directory/'round_000'
    decision = decide(cfg, rows, masks, bindings, prompts, folder/'scope', codex=codex)
    output = masks
    if decision['status'] == 'repair':
        output = build_candidate(cfg, rows, prompts, bindings, masks, decision['repairs'], folder, worker=worker)
        decision = decide(cfg, rows, output, bindings, prompts, folder/'review', codex=codex, review=True,
                          feedback={'proposal': decision, 'completion': read_json(output/'manifest.json')['completion']})
    atomic_json(folder/'verdict.json', decision)
    status = decision['status'] if decision['status'] in ('pass', 'accepted_overmask') else 'accepted_incomplete'
    atomic_json(result, {'status': status, 'masks': str(output), 'mask_hashes': mask_hashes(output),
                         'manifest_sha256': digest(output/'manifest.json'), 'verdict': str(folder/'verdict.json')})
    return output
