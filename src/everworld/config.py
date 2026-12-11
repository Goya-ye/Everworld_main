"""Packaged read-only resources and an independently configurable work directory."""
from pathlib import Path
import os
import yaml

RESOURCES = Path(__file__).with_name('resources')
ROOT = Path(__file__).resolve().parents[2]


def resource(path):
    return RESOURCES/path


def _merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path=None):
    cfg = yaml.safe_load(resource('configs/default.yaml').read_text(encoding='utf-8'))
    base = Path.cwd()
    if path:
        path = Path(path).resolve()
        override = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
        if not isinstance(override, dict):
            raise ValueError('Configuration must be a YAML mapping')
        _merge(cfg, override)
        base = path.parent
    work = Path(os.environ.get('EVERWORLD_HOME', cfg['runtime'].get('work_root', '.'))).expanduser()
    cfg['_root'] = str((work if work.is_absolute() else base/work).resolve())
    cfg['wan']['api_base'] = os.environ.get('DASHSCOPE_API_BASE', cfg['wan'].get('api_base', '')).rstrip('/')
    validate_runtime(cfg)
    return cfg


def resolve(cfg, path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else Path(cfg['_root'])/p


def dashscope_key(cfg):
    key = os.environ.get('DASHSCOPE_API_KEY')
    if not key:
        p = resolve(cfg, cfg['wan']['api_key_file'])
        if not p.is_file():
            raise RuntimeError('Set DASHSCOPE_API_KEY or configure wan.api_key_file')
        key = p.read_text().strip()
    if not key or any(c.isspace() for c in key):
        raise RuntimeError('Invalid credential file format; correct wan.api_key_file or DASHSCOPE_API_KEY before continuing')
    return key


def openai_key(cfg):
    settings = cfg.get('openai', {})
    name = settings.get('api_key_env', 'OPENAI_API_KEY')
    key = os.environ.get(name)
    if not key and settings.get('api_key_file'):
        path = resolve(cfg, settings['api_key_file'])
        if path.is_file():key = path.read_text().strip()
    if not key:
        raise RuntimeError(f'Set {name} or configure openai.api_key_file')
    if any(c.isspace() for c in key):
        raise RuntimeError('Invalid OpenAI credential format')
    return key


def worker_config(cfg):
    """Keep runtime paths stable when a worker loads a config saved beside an attempt."""
    return {**{k:v for k,v in cfg.items() if not k.startswith('_')},
            'runtime': {**cfg['runtime'], 'work_root': cfg['_root']}}


def validate_runtime(cfg):
    if type(cfg.get('tail_trim',{}).get('enabled',True)) is not bool:
        raise ValueError('tail_trim.enabled must be true or false')
    for key in ('max_tool_rounds','max_total_tool_rounds'):
        value=cfg['brain'].get(key,20)
        if type(value) is not int or value < 1:
            raise ValueError(f'brain.{key} must be a positive integer')
    if cfg['brain'].get('max_total_tool_rounds',20)<cfg['brain']['max_tool_rounds']:
        raise ValueError('brain.max_total_tool_rounds must cover max_tool_rounds')
    for role, allowed, default in (
        ('brain', ('codex_app_server','openai_responses'), 'codex_app_server'),
        ('verifier', ('codex_app_server','openai_responses'), 'codex_app_server'),
        ('image_editor', ('codex_imagegen','openai_images'), 'codex_imagegen')):
        settings=cfg[role]
        if settings.get('backend',default) not in allowed:
            raise ValueError(f'{role}.backend must be one of {allowed}')
        if not isinstance(settings.get('model'),str) or not settings['model'].strip():
            raise ValueError(f'{role}.model must be a nonempty model ID')
        if settings.get('backend','').startswith('openai'):
            timeout=settings['timeout_seconds']
            if isinstance(timeout,bool) or not isinstance(timeout,(int,float)) or not 0<timeout<float('inf'):
                raise ValueError(f'{role}.timeout_seconds must be finite and positive')
            if role!='image_editor' and settings.get('service_tier') not in (None,'auto','default','priority','fast','flex'):
                raise ValueError(f'{role}.service_tier is not supported by the OpenAI adapter')
    editor=cfg['image_editor']
    if editor.get('backend')=='openai_images':
        if editor.get('quality','high') not in ('auto','low','medium','high'):
            raise ValueError('image_editor.quality must be auto, low, medium or high')
        size=editor.get('size','auto')
        if not isinstance(size,str) or not size.strip():raise ValueError('image_editor.size must be a nonempty size string')
    key_env=cfg.get('openai',{}).get('api_key_env','OPENAI_API_KEY')
    if not isinstance(key_env,str) or not key_env.strip():raise ValueError('openai.api_key_env must name an environment variable')
    if type(cfg['wan']['audio']) is not bool:
        raise ValueError('wan.audio must be true or false')
    overlap=cfg['wan']['continuation_seconds']
    if isinstance(overlap,bool) or not isinstance(overlap,(int,float)) or not 1<=overlap<=15 or overlap!=int(overlap):
        raise ValueError('wan.continuation_seconds must be a whole number from 1 to 15')
    for key,low,high in [('search_seconds',0,.2),('subject_weight',0,1)]:
        value=cfg['stitch'][key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not low<=value<=high:
            raise ValueError(f'stitch.{key} must be between {low} and {high}')
    cache_mib=cfg['sam3'].get('image_feature_cache_mib',4096)
    if type(cache_mib) is not int or cache_mib<0:
        raise ValueError('sam3.image_feature_cache_mib must be a nonnegative integer')
    for group, key, minimum in (('brain','max_tool_rounds',1), ('brain','max_recovery_rounds',0),
                                ('geometry','projection_max_frames',1)):
        value=cfg[group][key]
        if type(value) is not int or value<minimum:
            raise ValueError(f'{group}.{key} must be an integer >= {minimum}')
    for key in ('projection_neighbor_seconds','sample_fps'):
        value=cfg['geometry'][key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not 0<value<float('inf'):
            raise ValueError(f'geometry.{key} must be finite and positive')
    multiplier=cfg['geometry'].get('max_speed_multiplier',1.0)
    if isinstance(multiplier,bool) or not isinstance(multiplier,(int,float)) or not 1<=multiplier<float('inf'):
        raise ValueError('geometry.max_speed_multiplier must be finite and >= 1')
    verifier = cfg['verifier']
    for key, maximum in (('max_frames', 240), ('max_state_frames', 24), ('max_rounds', 12), ('max_detail_requests', 12)):
        value = verifier[key]
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f'verifier.{key} must be an integer between 1 and {maximum}')
    if verifier['max_frames'] < 2:
        raise ValueError('verifier.max_frames must be at least two')
    for key in ('sample_fps', 'detail_fps', 'detail_window_seconds', 'timeout_seconds'):
        value = verifier[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float('inf'):
            raise ValueError(f'verifier.{key} must be finite and positive')
    if type(verifier['max_revisions']) is not int or verifier['max_revisions'] < 0:
        raise ValueError('verifier.max_revisions must be a nonnegative integer')
    workflow = cfg['workflow']
    if workflow['mode'] not in ('normal', 'debug'):
        raise ValueError('workflow.mode must be normal or debug')
    if type(workflow['max_cuts']) is not int or workflow['max_cuts'] < 1:
        raise ValueError('workflow.max_cuts must be a positive integer')
