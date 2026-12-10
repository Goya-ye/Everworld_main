"""Brain-selected trailing edits, executed before review and world ingestion."""
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from typing import Literal

import cv2
from pydantic import BaseModel, ConfigDict, StrictInt

from .brain import reasoning_session
from .config import resource
from .media import contact_sheet, run
from .recovery import BrainPaused
from .stitch import _info
from .store import atomic_json, digest, read_json


class TailDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: Literal['keep', 'trim_tail']
    end_frame_exclusive: StrictInt
    interaction_complete_frame: StrictInt | None
    first_unwanted_frame: StrictInt | None
    observation: str
    limitation: str


def validate_decision(decision, frames, minimum):
    end = decision.end_frame_exclusive
    if not minimum <= end <= frames:
        raise ValueError('End frame is outside the allowed final-two-second interval')
    if decision.action == 'keep':
        if end != frames:
            raise ValueError('keep must retain all frames')
    elif (end == frames or decision.interaction_complete_frame is None
          or not 0 <= decision.interaction_complete_frame < end
          or decision.first_unwanted_frame is None
          or not end <= decision.first_unwanted_frame < frames):
        raise ValueError('Trim must preserve completed interaction and remove the unwanted onset')
    return end


def _copy(source, destination):
    temporary = destination.with_suffix(destination.suffix+'.tmp')
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def _frame_hashes(path, count):
    data = run(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:v:0',
                '-frames:v', str(count), '-fps_mode', 'passthrough', '-f', 'framemd5', '-'])
    return [line.rsplit(',', 1)[-1].strip() for line in data.splitlines()
            if line and not line.startswith('#')]


def trim_tail(source, output, end_frame_exclusive, *, minimum):
    """Execute a validated frame boundary without seeking to a codec keyframe."""
    source, output = Path(source), Path(output)
    info = _info(source)
    end = end_frame_exclusive
    if type(end) is not int or not max(1, minimum) <= end < info['frames']:
        raise ValueError('Invalid trailing trim boundary')
    if info['frames']-end > math.floor(2*info['fps']):
        raise ValueError('A trailing trim cannot remove more than two seconds')
    temporary = output.with_name(output.stem+'.partial.mp4')
    args = ['ffmpeg', '-y', '-v', 'error', '-i', source, '-map', '0:v:0',
            '-vf', f'trim=end_frame={end},setpts=PTS-STARTPTS',
            '-r', str(info['fps']), '-fps_mode', 'cfr', '-c:v', 'libx264',
            '-preset', 'fast', '-qp', '0', '-pix_fmt', info['pix_fmt']]
    if info['audio']:
        rate = int(info['audio']['sample_rate'])
        samples = round(end*rate/info['fps'])
        args += ['-map', '0:a:0', '-af', f'atrim=end_sample={samples},asetpts=PTS-STARTPTS',
                 '-c:a', 'alac']
    else:
        args += ['-an']
    run([*args, '-movflags', '+faststart', temporary])
    actual = _info(temporary)
    if (actual['frames'] != end or any(actual[k] != info[k]
            for k in ('fps', 'width', 'height', 'pix_fmt'))
            or bool(actual['audio']) != bool(info['audio'])):
        raise ValueError('Trim changed source FPS, dimensions, frame count or audio presence')
    original_hashes = _frame_hashes(source, end)
    if len(original_hashes) != end or original_hashes != _frame_hashes(temporary, end):
        raise ValueError('Trim changed retained pixels or dropped/duplicated frames')
    os.replace(temporary, output)
    return output


def _evidence(source, directory, info):
    """An overview plus every native frame in the last three seconds."""
    directory.mkdir(exist_ok=True)
    frames, fps = info['frames'], info['fps']
    overview_ids = {round(i*(frames-1)/15) for i in range(16)}
    start = max(0, frames-math.ceil(3*fps))
    overview, dense = [], []
    capture = cv2.VideoCapture(str(source))
    index = 0
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if index in overview_ids or index >= start:
                path = directory/f'frame_{index:08d}.jpg'
                cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 98])
                row = {'path': str(path), 'index': index, 'timestamp': float(index/fps),
                       'id': f'frame {index} | {float(index/fps):.4f}s'}
                if index in overview_ids:
                    overview.append(row)
                if index >= start:
                    dense.append(row)
            index += 1
    finally:
        capture.release()
    if index != frames:
        raise ValueError('Decoded frame count differs from source metadata')
    images = [contact_sheet(overview, directory/'overview.jpg', columns=4, cell=(320,205))]
    for offset in range(0, len(dense), 12):
        images.append(contact_sheet(dense[offset:offset+12], directory/f'tail_{offset//12:03d}.jpg',
                                    columns=3, cell=(426,265)))
    atomic_json(directory/'frames.json', {'overview': overview, 'dense_tail': dense})
    return images


def _publish(attempt, report):
    """Recover a crash before/after atomic replacement without trimming twice."""
    source = attempt/'generated_original.mp4'
    generated = attempt/'generated.mp4'
    if digest(source) != report['source_sha256']:
        raise ValueError('Archived provider video changed')
    current = digest(generated)
    if current not in (report['source_sha256'], report['retained_sha256']):
        raise ValueError('Generated video differs from both saved trim versions')
    if current != report['retained_sha256']:
        retained = attempt/'tail_trim'/'retained.mp4'
        if digest(retained) != report['retained_sha256']:
            raise ValueError('Saved trimmed video changed')
        _copy(retained, generated)
    report['status'] = 'complete'
    atomic_json(attempt/'tail_trim'/'report.json', report)
    return report


def provider_frame_count(video, info):
    """Validate a retained derivative against the unchanged provider timing contract."""
    video = Path(video)
    path = video.parent/'tail_trim/report.json'
    if not path.exists():
        return info['frames']
    report = read_json(path)
    original = video.parent/'generated_original.mp4'
    if (report.get('version') != 1 or report.get('status') != 'complete'
            or report.get('retained_sha256') != digest(video)
            or not original.exists() or report.get('source_sha256') != digest(original)):
        raise ValueError('Invalid or stale tail trim provenance')
    source = _info(original)
    end = validate_decision(TailDecision.model_validate(report['decision']), source['frames'],
                            max(1, source['frames']-math.floor(2*source['fps'])))
    if (end != info['frames'] or end != report['end_frame_exclusive']
            or report['source_frames'] != source['frames'] or report['fps'] != str(source['fps'])
            or any(info[k] != source[k] for k in ('fps','width','height','pix_fmt'))):
        raise ValueError('Tail trim metadata differs from retained media')
    return source['frames']


def process_tail_trim(harness, state):
    attempt = harness.store.cut(state['cut_id'])/f'attempt_{state["attempt"]:03d}'
    directory = attempt/'tail_trim'
    directory.mkdir(exist_ok=True)
    report_path = directory/'report.json'
    if report_path.exists():
        return _publish(attempt, read_json(report_path))
    source = attempt/'generated_original.mp4'
    if not source.exists():
        _copy(attempt/'generated.mp4', source)
    if digest(source) != digest(attempt/'generated.mp4'):
        raise ValueError('Unrecorded change to generated video before tail selection')
    info = _info(source)
    timing = attempt/'continuation_timing.json'
    overlap = read_json(timing).get('overlap_seconds', 0) if timing.exists() else 0
    # Keep at least one second of new action and enough media for continuation.
    minimum = min(info['frames'], max(info['frames']-math.floor(2*info['fps']),
                  math.ceil(max(overlap+1, harness.cfg['wan']['continuation_seconds'])*info['fps'])))
    rules = resource('skills/tail_trim.txt').read_text()
    context = {'instruction': state['instruction'], 'planner_task': state.get('planner_task'),
               'fps': str(info['fps']), 'frame_count': info['frames'],
               'minimum_end_frame_exclusive': minimum, 'audio_present': bool(info['audio']),
               'source_sha256': digest(source)}
    feedback_path = attempt/'tail_trim_feedback.json'
    if feedback_path.exists():
        context['trim_feedback'] = read_json(feedback_path)
        context['instruction'] = context['trim_feedback']['original_instruction']
    prepared = attempt/'prepared.json'
    if prepared.exists():
        context['video_prompt'] = read_json(prepared)['input']['prompt']
    identity = hashlib.sha256(json.dumps({'context': context, 'rules': rules}, sort_keys=True).encode()).hexdigest()
    checkpoint = directory/'selection.json'
    saved = read_json(checkpoint) if checkpoint.exists() else {'identity': identity, 'round': 0}
    if saved['identity'] != identity:
        raise ValueError('Tail selection inputs changed; preserve the existing decision for inspection')
    if 'decision' not in saved:
        images = _evidence(source, directory/'evidence', info)
        feedback = saved.get('feedback', '')
        try:
            with reasoning_session(harness.cfg, role='brain') as brain:
                for turn in range(saved['round'], 3):
                    prompt = (rules+'\nCONTEXT:\n'+json.dumps(context, ensure_ascii=False)
                              +'\nVALIDATION FEEDBACK:\n'+feedback+'\nReturn JSON matching:\n'
                              +json.dumps(TailDecision.model_json_schema()))
                    raw, _ = brain.ask(prompt, images, directory/f'brain_{turn:03d}')
                    try:
                        if raw.startswith('```'):
                            raw = raw.split('\n', 1)[1].rsplit('```', 1)[0]
                        decision = TailDecision.model_validate_json(raw)
                        validate_decision(decision, info['frames'], minimum)
                    except ValueError as error:
                        feedback = str(error)
                        saved.update(round=turn+1, feedback=feedback)
                        atomic_json(checkpoint, saved)
                        continue
                    saved.update(round=turn+1, decision=decision.model_dump())
                    atomic_json(checkpoint, saved)
                    break
        except TimeoutError as error:
            raise BrainPaused('Tail selection timed out; resume this stage without regenerating video') from error
        if 'decision' not in saved:
            raise BrainPaused('Tail selection exhausted three validation rounds; original video is preserved')
    decision = TailDecision.model_validate(saved['decision'])
    end = validate_decision(decision, info['frames'], minimum)
    retained = source
    if decision.action == 'trim_tail':
        retained = trim_tail(source, directory/'retained.mp4', end, minimum=minimum)
    report = {'version': 1, 'status': 'prepared', 'source_sha256': digest(source),
              'retained_sha256': digest(retained), 'source_frames': info['frames'],
              'fps': str(info['fps']), 'end_frame_exclusive': end,
              'removed_frames': info['frames']-end,
              'removed_seconds': float((info['frames']-end)/info['fps']),
              'decision': decision.model_dump(), 'identity': identity}
    # Persist the output hash before replacing the authoritative downstream file.
    atomic_json(report_path, report)
    return _publish(attempt, report)
