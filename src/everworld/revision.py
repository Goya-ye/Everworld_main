"""Coherent prompt repair without changing references or generation parameters."""
import json
import os
import shutil
from pathlib import Path
from pydantic import Field
from .brain import Codex, reasoning_session
from .store import atomic_json, read_json, digest
from .types import Record, Reference
from .video_backend import instructions
from .wan import continuation_prompt, resolve_reference_tokens, NO_SUBTITLES_INSTRUCTION


ROUTE_REVIEW_FILES = (
    'route_geometry_current.json', 'route_review.json',
    'projection_timing.json', 'trajectory.npz',
)
PREPARATION_FILES = (
    'references.json', 'reference_selection.json', 'reference_provenance.json',
    'route.json', 'projection.mp4', 'continuation.mp4', 'reference_preview.json',
    'continuation_timing.json', 'prepared_world.json', *ROUTE_REVIEW_FILES,
)


def copy_preparation(old, new):
    """Keep the complete reviewed preparation when a revision reuses its inputs."""
    for name in PREPARATION_FILES:
        if (old/name).is_file():
            shutil.copyfile(old/name, new/name)


def recover_route_review(harness, directory):
    """Restore omitted review files for an unsubmitted, unchanged prompt revision."""
    directory = Path(directory)
    source_path = directory/'revision_source.json'
    if not source_path.exists() or any((directory/f'wan_{kind}.json').exists()
                                      for kind in ('request', 'job', 'response')):
        return
    source = read_json(source_path)
    old_number = source['attempt']
    if (type(old_number) is not int or old_number < 0
            or directory.name != f'attempt_{old_number+1:03d}'):
        raise ValueError('Revision recovery identity mismatch')
    old = directory.parent/f'attempt_{old_number:03d}'
    missing = [name for name in ROUTE_REVIEW_FILES
               if (old/name).is_file() and not (directory/name).exists()]
    if not missing or read_json(old/'repair.json')['restart_stage'] != 'generate':
        return
    for name in ('base_world.json', 'feedback.json', 'repair.json'):
        if digest(old/name) != source[name]:
            raise ValueError('Revision recovery inputs changed: '+name)
    # A missing audit must never authorize copying evidence for a different route.
    for name in ('base_world.json', *PREPARATION_FILES):
        if name in missing:
            continue
        before, after = old/name, directory/name
        if before.exists() != after.exists() or (before.exists() and digest(before) != digest(after)):
            raise ValueError('Revision preparation changed; reprepare before generation: '+name)
    original, revised = read_json(old/'prepared.json'), read_json(directory/'prepared.json')
    original['input'].pop('prompt', None)
    revised['input'].pop('prompt', None)
    if original != revised:
        raise ValueError('Revision generation inputs changed; reprepare before generation')
    from .types import World
    from .provenance import validate_rgb_references
    from .route_geometry import validate_route_review
    world = World.model_validate(read_json(directory/'base_world.json'))
    refs = [Reference.model_validate(r) for r in read_json(directory/'references.json')]
    provenance = validate_rgb_references(harness.store, world, refs)
    validate_route_review(harness.cfg, old, refs, world=world, provenance=provenance)
    for name in missing:
        temporary = directory/(name+'.recovery.tmp')
        shutil.copyfile(old/name, temporary)
        os.replace(temporary, directory/name)
    validate_route_review(harness.cfg, directory, refs, world=world, provenance=provenance)
    harness.store.event('revision_evidence_recovered', {
        'cut_id': directory.parent.name, 'attempt': old_number+1,
        'source_attempt': old_number, 'files': {name: digest(directory/name) for name in missing},
    })


class PromptRevision(Record):
    prompt: str = Field(min_length=1, max_length=20000)
    rationale: str = Field(min_length=1)


def rewrite_prompt(harness, old, new, prepared, feedback, repair):
    saved = new/'prompt_revision.json'
    if saved.exists():
        return PromptRevision.model_validate(read_json(saved)).prompt
    refs = [Reference.model_validate(r) for r in read_json(old/'references.json')]
    images = ([old/'overview.jpg'] if (old/'overview.jpg').exists() else [])
    images += sorted((old/'verifier').glob('detail_*.jpg'))
    images += [harness.store.asset(r.artifact_id) for r in refs if r.media_type=='reference_image']
    prompt = (instructions(harness.cfg, 'brain.txt')+'\n'+instructions(harness.cfg, 'prepare.txt')+
              '\nRewrite ONLY the final video prompt coherently in English using the feedback. '
              'Return JSON, no tool calls. Preserve the current action, duration, reference identities/order and parameters. '
              'Do not append contradictory old/new instructions or introduce additional actions. '
              'Reference labels in the original prompt refer to this immutable media order. '
              'Use the original resolved image/video/audio labels or [[full_sha256]] placeholders from these exact references.\n'+json.dumps({
                  'original_prompt':prepared['input']['prompt'], 'parameters':prepared['parameters'],
                  'references':[r.model_dump() for r in refs], 'feedback':feedback,'repair':repair},ensure_ascii=False)+
              '\nReturn JSON matching: '+json.dumps(PromptRevision.model_json_schema()))
    with reasoning_session(harness.cfg,codex_factory=Codex) as brain:
        raw,_ = brain.ask(prompt, images, new/'brain_prompt_revision')
    if raw.startswith('```'):
        raw = raw.split('\n',1)[1].rsplit('```',1)[0]
    result = PromptRevision.model_validate_json(raw)
    result.prompt,_ = resolve_reference_tokens(result.prompt, refs)
    timing_path=old/'continuation_timing.json'
    timing=read_json(timing_path) if timing_path.exists() else None
    result.prompt = continuation_prompt(result.prompt, refs,timing['new_content_seconds'] if timing else None)
    from .voices import audio_prompt
    result.prompt = audio_prompt(result.prompt, refs, prepared['parameters'].get('audio', False))
    if NO_SUBTITLES_INSTRUCTION not in result.prompt:
        result.prompt += '\n'+NO_SUBTITLES_INSTRUCTION
    result=PromptRevision.model_validate(result.model_dump())
    atomic_json(saved, result.model_dump())
    return result.prompt
