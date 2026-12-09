"""Coherent prompt repair without changing references or generation parameters."""
import json
from pydantic import Field
from .brain import Codex, reasoning_session
from .store import atomic_json, read_json
from .types import Record, Reference
from .video_backend import instructions
from .wan import continuation_prompt, resolve_reference_tokens, NO_SUBTITLES_INSTRUCTION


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
