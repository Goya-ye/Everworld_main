"""Wan generation boundary and packaged instruction access."""
from pathlib import Path
from .config import resource
from .store import atomic_json, read_json


def provider(cfg):
    name = cfg.get('video', {}).get('provider', 'wan')
    if name != 'wan':
        raise ValueError('This distribution supports only Wan')
    return name


def settings(cfg):
    provider(cfg)
    return cfg['wan']


def attempt_provider(directory):
    directory = Path(directory)
    for filename in ('video_backend.json', 'prepared.json'):
        if (directory/filename).exists():
            return read_json(directory/filename).get('provider', 'wan')
    return 'wan'


def pin_attempt(cfg, directory, *, new=False):
    provider(cfg)
    directory = Path(directory)
    if attempt_provider(directory) != 'wan':
        raise ValueError('Cannot resume an attempt from another video backend')
    marker = directory/'video_backend.json'
    if marker.exists():
        saved=read_json(marker)
        if saved.get('audio', False)!=settings(cfg)['audio']:
            raise ValueError('Audio setting differs from the saved attempt; resume with its original wan.audio value')
    if new and not marker.exists():
        atomic_json(marker, {'provider': 'wan', 'audio': settings(cfg)['audio']})


def client(cfg):
    from .wan import WanClient
    provider(cfg)
    return WanClient(cfg)


def validate_references(refs, cfg, duration, **kwargs):
    from .wan import validate_references as validate
    return validate(refs, settings(cfg), duration, **kwargs)


def resolve_tokens(prompt, refs, cfg):
    from .wan import resolve_reference_tokens
    provider(cfg)
    return resolve_reference_tokens(prompt, refs)


def instructions(cfg, filename):
    return resource('skills/'+filename).read_text(encoding='utf-8')


def continuation(cfg, source, output):
    from .media import tail
    return tail(source, output, settings(cfg)['continuation_seconds'], audio=settings(cfg)['audio'])


def check_setup(cfg):
    from .config import dashscope_key
    provider(cfg)
    dashscope_key(cfg)
    if not cfg['wan'].get('api_base'):
        raise ValueError('Configure wan.api_base or DASHSCOPE_API_BASE before generation')
    return {'provider': 'wan', 'api_key_present': True}
