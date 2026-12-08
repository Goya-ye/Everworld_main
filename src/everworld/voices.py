"""Optional, character-bound voice samples stored with the case inputs."""
import json
import math
import tempfile
from pathlib import Path

import yaml
from pydantic import Field

from .media import run
from .store import atomic_json, digest, read_json
from .types import Record


class VoiceInput(Record):
    character: str = Field(min_length=1)
    source: str = Field(min_length=1)


class VoiceInputs(Record):
    voices: list[VoiceInput]


def audio_info(path):
    data=json.loads(run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',path]))
    stream=next((s for s in data['streams'] if s['codec_type']=='audio'),None)
    if stream is None:
        raise ValueError(f'Voice sample has no audio track: {path}')
    duration=float(stream.get('duration') or data['format'].get('duration',0))
    if not math.isfinite(duration) or not 1<=duration<=15.05:
        raise ValueError(f'Voice sample must contain 1-15 seconds of audio: {path}')
    return {'duration':duration, 'format':data['format']['format_name']}


def discover_voices(source):
    source=Path(source).resolve()
    directory=source if source.is_dir() else source.parent
    manifest=directory/'voices.yaml'
    if not manifest.exists():
        return []
    inputs=VoiceInputs.model_validate(yaml.safe_load(manifest.read_text(encoding='utf-8-sig')))
    rows=[];names=set()
    for item in inputs.voices:
        name=item.character.strip()
        if not name or name in names:
            raise ValueError('Voice character names must be nonempty and unique')
        names.add(name)
        path=(directory/item.source).resolve()
        if not path.is_file():
            raise ValueError(f'Voice file for {name} does not exist: {path}')
        if path.suffix.lower() not in ('.mp4','.mov','.wav','.mp3'):
            raise ValueError('Voice sources must be MP4, MOV, WAV or MP3')
        info=audio_info(path)
        rows.append({'character':name,'source':str(path),'sha256':digest(path),
                     'duration':info['duration']})
    return rows


def voice_identity(rows):
    return [{'character':r['character'],'sha256':r['sha256']} for r in rows]


def attach_voices(store, rows):
    if not rows:
        return
    path=store.root/'_internal/voices.json'
    identity=voice_identity(rows)
    if path.exists():
        if read_json(path)['inputs']!=identity:
            raise ValueError('Voice inputs changed; use a new case')
        return
    catalog=[]
    # Keep extraction files outside the input directory and publish only a
    # complete catalog, so interrupted initialization can safely resume.
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent,prefix='voice_extract_') as temporary:
        for i,row in enumerate(rows):
            source=Path(row['source'])
            if digest(source)!=row['sha256']:
                raise ValueError('Voice source changed during initialization')
            original=store.put(source,'voice_source',metadata={'character':row['character']})
            audio=Path(temporary)/f'{i}.wav'
            run(['ffmpeg','-y','-v','error','-i',source,'-map','0:a:0','-vn',
                 '-t','15','-ar','24000','-ac','1','-c:a','pcm_s16le',audio])
            info=audio_info(audio)
            artifact=store.put(audio,'voice_audio',[original],{'character':row['character']})
            catalog.append({'character':row['character'],'artifact_id':artifact,
                            'duration':info['duration']})
    atomic_json(path,{'inputs':identity,'voices':catalog})


def available_voices(store, enabled):
    path=store.root/'_internal/voices.json'
    return read_json(path)['voices'] if enabled and path.exists() else []


def validate_voice_references(store, refs, enabled, speaking_characters=None):
    catalog={r['character']:r for r in available_voices(store,enabled)}
    used=set()
    for ref in refs:
        if ref.kind!='voice':
            continue
        if not enabled:
            raise ValueError('Voice references require wan.audio: true')
        row=catalog.get(ref.voice_character)
        if row is None or row['artifact_id']!=ref.artifact_id:
            raise ValueError('Voice reference must match its configured character and audio artifact')
        if ref.voice_character in used:
            raise ValueError('Only one voice reference per speaking character is allowed')
        used.add(ref.voice_character)
        if abs(row['duration']-ref.duration)>.05:
            raise ValueError('Voice duration metadata differs from the stored sample')

    if enabled and speaking_characters is not None:
        required=set(speaking_characters)&set(catalog)
        if required!=used:
            raise ValueError(f'Voice selection must match configured speakers: missing={sorted(required-used)}, unused={sorted(used-required)}')


def audio_prompt(prompt, refs, enabled):
    """Apply shared audio policy to fresh preparation and prompt-only repairs."""
    from .wan import AUDIO_FADE_INSTRUCTION, resolve_reference_tokens
    prompt=prompt.replace(AUDIO_FADE_INSTRUCTION,'').rstrip()
    if not enabled:
        return prompt
    sentences=[]
    continuation=next((r for r in refs if r.kind=='continuation'),None)
    if continuation:
        sentences.append(
            f'Continue the sound from [[{continuation.artifact_id}]] after its final moment, '
            'maintaining audible ambience, music and speaker identity where applicable; '
            'let sound evolve naturally with the action and space, without restarting it or fading at segment boundaries.')
        if any(r.kind=='projection' for r in refs):
            sentences.append('Projection video supplies spatial guidance only, not sound.')
    else:
        sentences.append('Generate sound appropriate to the action and space; do not add automatic fades at segment boundaries.')
    for ref in refs:
        if ref.kind=='voice':
            name=json.dumps(ref.voice_character,ensure_ascii=False)
            sentences.append(f'For character {name}, use [[{ref.artifact_id}]] only as the voice/timbre reference '
                             'for this segment\'s dialogue with synchronized lip motion; do not repeat the sample recording\'s words. '
                             'This assigned voice takes precedence over an incidental voice in the continuation.')
    sentences.append('Speak only the dialogue specified for this segment; otherwise use no dialogue.')
    for sentence in sentences:
        sentence,_=resolve_reference_tokens(sentence,refs)
        if sentence not in prompt:
            prompt+='\n'+sentence
    return prompt
