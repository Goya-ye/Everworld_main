"""Bounded, tool-free visual review. Only the harness decodes or selects images."""
import hashlib
import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from .brain import Codex, reasoning_session
from .config import resource
from .media import contact_sheet, probe
from .store import atomic_json, read_json, digest
from .types import Record, World


class VisualIssue(Record):
    category: Literal['scene_cut', 'morph', 'physics', 'state', 'action', 'camera']
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    evidence_ids: list[str] = Field(min_length=1)
    observation: str = Field(min_length=1)
    expected: str = Field(min_length=1)
    correction: str = Field(min_length=1)

    @model_validator(mode='after')
    def interval(self):
        if self.end < self.start:
            raise ValueError('Issue interval must be ordered')
        return self


class VisualVerdict(Record):
    passed: bool
    summary: str = Field(min_length=1)
    issues: list[VisualIssue] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def consistent(self):
        if self.passed == bool(self.issues):
            raise ValueError('A failed review needs issues; a passed review cannot contain blocking issues')
        return self


class VerifierReply(Record):
    inspect_times: list[float] = Field(default_factory=list, max_length=4)
    verdict: VisualVerdict | None = None

    @model_validator(mode='after')
    def one_action(self):
        if bool(self.inspect_times) == (self.verdict is not None):
            raise ValueError('Request detail times OR return a verdict')
        if any(not np.isfinite(t) or t < 0 for t in self.inspect_times):
            raise ValueError('Detail timestamps must be finite and nonnegative')
        return self


def sample_frames(video, directory, fps, limit, *, start=0, end=None, prefix='g'):
    """Seek bounded samples, including both endpoints; preserve source resolution."""
    if fps <= 0 or limit < 2:
        raise ValueError('Review sampling needs positive fps and at least two frames')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    try:
        native = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if native <= 0 or count < 1:
            raise ValueError('Unreadable review video')
        last = (count-1)/native
        end = last if end is None else min(end, last)
        if not 0 <= start <= end:
            raise ValueError('Review interval lies outside video')
        times = np.linspace(start, end, min(limit, max(2, int(np.ceil((end-start)*fps))+1)))
        indices = sorted(set(round(float(t)*native) for t in times))
        rows = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode review frame {index}')
            path = directory/f'{prefix}_{index:08d}.jpg'
            if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError('Cannot write review frame')
            eid = f'{prefix}_{index:08d}'
            rows.append({'evidence_id': eid, 'id': f'{eid} {index/native:.3f}s',
                         'timestamp': index/native, 'path': str(path), 'index': index})
        return rows
    finally:
        cap.release()


def sheets(rows, directory, prefix):
    paths = []
    for i in range(0, len(rows), 12):
        path = Path(directory)/f'{prefix}_{i//12:03d}.jpg'
        contact_sheet(rows[i:i+12], path, columns=3, cell=(480, 300))
        paths.append(path)
    return paths


def review_video(harness, state):
    cfg, store = harness.cfg, harness.store
    settings = cfg['verifier']
    attempt = store.cut(state['cut_id'])/f'attempt_{state["attempt"]:03d}'
    directory = attempt/'verifier'
    directory.mkdir(exist_ok=True)
    video = attempt/'generated.mp4'
    from .retained import retained_interval, accepted_intervals, retained_frame
    interval = retained_interval(attempt)
    retained_start = interval['start_seconds']
    world = World.model_validate(read_json(attempt/'base_world.json'))
    historical_intervals = accepted_intervals(store, world)
    refs = read_json(attempt/'references.json')
    rules = resource('skills/verifier.txt').read_text()
    # Keep user story goals distinguishable from planner-authored staging.
    task = state.get('planner_task') or {}
    script_id = task.get('script_artifact_id')
    story_path = store.root/'_internal/story.json'
    if not script_id and story_path.is_file():
        script_id = read_json(story_path)['script_artifact_id']
    screenplay = store.asset(script_id).read_text(encoding='utf-8-sig') if script_id else None
    identity = {'video_sha256': digest(video), 'base_world': world.model_dump(),
                'retained_interval': interval, 'historical_intervals': historical_intervals,
                'references': refs, 'instruction': state['instruction'],
                'source_screenplay': screenplay,
                'planner_task': state.get('planner_task'), 'settings': settings, 'rules': rules,
                'schema': VerifierReply.model_json_schema()}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    report_path = attempt/'verifier_report.json'
    if report_path.exists():
        report = read_json(report_path)
        if report['fingerprint'] != fingerprint:
            raise ValueError('Review inputs changed; archive the stale review before reviewing again')
        VisualVerdict.model_validate(report['verdict'])
        return report
    metadata = probe(video)
    duration = metadata['duration']
    rows = sample_frames(video, directory/'frames', settings['sample_fps'], settings['max_frames'],start=retained_start)
    images = sheets(rows, directory, 'generated')
    labels = [f'Generated video contact sheet {i+1}; labels give evidence ID and seconds' for i in range(len(images))]
    evidence = list(rows)
    # Inspect the real join at higher density, without resampling the discarded prefix.
    if retained_start:
        join_rows=sample_frames(video,directory/'frames',settings['detail_fps'],24,
                               start=retained_start,end=min(rows[-1]['timestamp'],retained_start+.5),prefix='djoin')
        evidence+=join_rows
        extra=sheets(join_rows,directory,'join')
        images+=extra;labels+=['First retained half-second at the actual assembly boundary']*len(extra)
    def attach(path, eid, description):
        images.append(Path(path)); labels.append(f'{eid}: {description}')
        evidence.append({'evidence_id': eid, 'path': str(path), 'description': description})
    if world.current_frame_id:
        attach(store.asset(world.frames[world.current_frame_id].artifact_id), 'previous_tail',
               'Accepted previous LAST frame: compare to the FIRST RETAINED current frame, not original time zero')
    if world.accepted_cut_ids:
        previous_cut=store.cut(world.accepted_cut_ids[-1])
        if (previous_cut/'state.json').exists():
            ps=read_json(previous_cut/'state.json')
            previous_video=previous_cut/f"attempt_{ps['attempt']:03d}"/'generated.mp4'
            previous_end=probe(previous_video)['duration']
            boundary=sample_frames(previous_video,directory/'previous_boundary',settings['detail_fps'],24,
                                   start=max(historical_intervals[world.accepted_cut_ids[-1]]['start_seconds'],previous_end-.5),prefix='boundary')
            evidence+=boundary;extra=sheets(boundary,directory,'previous_boundary')
            images+=extra;labels+=['Previous retained ending; directly followed by current retained opening']*len(extra)
    for i, ref in enumerate(refs):
        path = store.asset(ref['artifact_id'])
        if ref['media_type'] == 'reference_image':
            attach(path, f'ref_{i+1}', f"Selected {ref['kind']} image; {ref['reason']}")
        elif ref['kind'] == 'continuation':
            prior = sample_frames(path, directory/'continuation', 4, 8, prefix='previous')
            evidence += prior
            extra = sheets(prior, directory, 'continuation')
            images += extra; labels += ['Historical continuation reference, NOT new story content; do not compare its first frame to previous_tail']*len(extra)
    # State evidence is observation, not an instruction to re-enact earlier events.
    frame_ids = list(dict.fromkeys(o.last_visible_frame_id for o in world.objects.values()))
    for i, fid in enumerate(frame_ids[-settings.get('max_state_frames', 8):]):
        if fid in world.frames and retained_frame(world.frames[fid], historical_intervals):
            attach(store.asset(world.frames[fid].artifact_id), f'state_{i+1}', f'Historical observed state: {fid}')
    context = {'instruction': state['instruction'], 'story_task': state.get('planner_task'),
               'source_screenplay': screenplay,
               'retained_interval': interval,
               'timeline_rule': 'All current-video timestamps remain ORIGINAL seconds. Only the retained interval is new content. Assess the join from previous_tail to the first retained frame; discarded prefix events cannot fail this cut.',
               'duration': duration, 'previous_objects': {k:v.model_dump() for k,v in world.objects.items()},
               'reference_roles': refs, 'evidence': evidence, 'attachments_in_order': labels}
    detail_requests = 0
    validation = []
    with reasoning_session(cfg,role='verifier',codex_factory=Codex) as verifier:
        for turn in range(settings['max_rounds']):
            atomic_json(directory/'evidence.json', evidence)
            prompt = (rules+'\nCONTEXT:\n'+json.dumps(context, ensure_ascii=False)+
                      '\nVALIDATION FEEDBACK:\n'+json.dumps(validation)+
                      '\nReturn JSON matching:\n'+json.dumps(VerifierReply.model_json_schema()))
            raw, _ = verifier.ask(prompt, images, directory/f'round_{turn:03d}')
            try:
                if raw.startswith('```'):
                    raw = raw.split('\n', 1)[1].rsplit('```', 1)[0]
                reply = VerifierReply.model_validate_json(raw)
                if reply.inspect_times:
                    if detail_requests+len(reply.inspect_times) > settings['max_detail_requests']:
                        raise ValueError('Detail request budget exhausted; return an evidence-grounded verdict')
                    if any(t < retained_start or t >= duration for t in reply.inspect_times):
                        raise ValueError('Detail timestamps must fall inside the retained generated-video interval')
                    for timestamp in reply.inspect_times:
                        detail_requests += 1
                        half = settings['detail_window_seconds']/2
                        end = min(rows[-1]['timestamp'], timestamp+half)
                        start = min(end, max(retained_start, timestamp-half))
                        detail = sample_frames(video, directory/'frames', settings['detail_fps'], 24,
                                               start=start, end=end, prefix=f'd{detail_requests}')
                        evidence += detail
                        extra = sheets(detail, directory, f'detail_{detail_requests}')
                        images += extra
                        labels += [f'Dense generated frames around {timestamp:.3f}s']*len(extra)
                    validation = []
                    continue
                known = {row['evidence_id'] for row in evidence}
                generated_ids = {row['evidence_id'] for row in evidence if row['evidence_id'].startswith(('g_', 'd'))}
                for issue in reply.verdict.issues:
                    if issue.start < retained_start or issue.end > duration or not set(issue.evidence_ids) <= known or not set(issue.evidence_ids) & generated_ids:
                        raise ValueError('Issue must cite attached evidence IDs and retained original-video timestamps')
            except (ValueError, KeyError) as exc:
                validation = [str(exc)]
                continue
            report = {'fingerprint': fingerprint, 'video_sha256': identity['video_sha256'],
                      'verdict': reply.verdict.model_dump(), 'detail_requests': detail_requests,
                      'sample_count': len(evidence), 'model': settings['model'],
                      'evidence_manifest': str(directory/'evidence.json')}
            atomic_json(report_path, report)
            store.event('automatic_visual_review', {'cut_id': state['cut_id'], 'attempt': state['attempt'], **report})
            return report
    raise RuntimeError('Verifier exhausted its bounded review rounds; no approval or regeneration was inferred')


def feedback_message(report):
    verdict = VisualVerdict.model_validate(report['verdict'])
    return json.dumps({'summary': verdict.summary, 'issues': [x.model_dump() for x in verdict.issues],
                       'limitations': verdict.limitations}, ensure_ascii=False)
