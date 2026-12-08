"""Optional small local review copies; never used as generation or world evidence."""
from pathlib import Path
from .config import resolve
from .store import atomic_json,read_json,digest
from .media import run,probe


def publish_compressed_preview(cfg,store,state):
    runtime=cfg.get('runtime',{})
    directory=runtime.get('preview_directory')
    if not directory or state['cut_id']<runtime.get('preview_from_cut',''):
        return None
    attempt=store.cut(state['cut_id'])/f'attempt_{state["attempt"]:03d}'
    source=attempt/'generated.mp4'
    if not source.exists():return None
    target=resolve(cfg,directory)/store.root.name/f'{state["cut_id"]}_attempt_{state["attempt"]:03d}.mp4'
    if target.resolve()==source.resolve():raise ValueError('Preview cannot replace its source')
    manifest=target.with_suffix('.json');source_hash=digest(source)
    if target.exists() and manifest.exists():
        saved=read_json(manifest)
        if saved.get('source_sha256')==source_hash and saved.get('preview_sha256')==digest(target):return target
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix('.tmp.mp4')
    try:
        run(['ffmpeg','-y','-v','error','-i',source,'-map','0:v:0','-map','0:a?',
             '-vf',"scale=trunc(min(640\\,iw)/2)*2:-2",'-c:v','libx264','-crf','30','-preset','medium',
             '-pix_fmt','yuv420p','-c:a','aac','-b:a','64k','-movflags','+faststart',temporary])
        original=probe(source);preview=probe(temporary)
        if abs(preview['duration']-original['duration'])>.15 or preview['audio']!=original['audio']:
            raise ValueError('Preview changed duration or dropped audio')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    atomic_json(manifest,{'source':str(source),'source_sha256':source_hash,'preview_sha256':digest(target),
                         'source_bytes':source.stat().st_size,'preview_bytes':target.stat().st_size,
                         'media':preview,'purpose':'Compressed review only; original video remains authoritative.'})
    atomic_json(attempt/'compressed_preview.json',{'path':str(target),'manifest':str(manifest)})
    return target
