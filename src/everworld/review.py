"""Publish preparation/review media as it becomes available; keep state private."""
import os
import re
import shutil
from pathlib import Path
from .store import read_json,atomic_json
from .media import extract_frames,contact_sheet


def make_overview(attempt):
    attempt=Path(attempt)
    if (attempt/'overview.jpg').exists():return
    rows=extract_frames(attempt/'generated.mp4',attempt/'review_frames',fps=.5)
    if len(rows)>16:
        import numpy as np
        rows=[rows[i] for i in np.linspace(0,len(rows)-1,16).astype(int)]
    for row in rows:row['id']=f'{row["timestamp"]:.2f}s'
    contact_sheet(rows,attempt/'overview.jpg')


def _world(store,attempt):
    for name in ('candidate_world.json','prepared_world.json','brain_prepare_checkpoint.json','base_world.json'):
        path=attempt/name
        if path.exists():
            data=read_json(path)
            return data['world'] if name=='brain_prepare_checkpoint.json' else data
    path=store.root/'world.json'
    return read_json(path) if path.exists() else {}


def _record_preview(store,preview,world,name,args,result):
    """Only completed domain results enter the public preparation preview."""
    if 'error' in result:return
    sha=result.get('artifact_id')
    if not sha:return
    if name=='plan_route':preview['route_projection']=sha
    elif name=='project_view':
        fid=args['frame_id'];frame=world.get('frames',{}).get(fid)
        if frame:
            row=preview['views'].setdefault(fid,{'original':frame['artifact_id']})
            row['projection']=sha
    elif name=='edit_frame':
        if args['purpose']=='character':preview['character']=sha;return
        if args['purpose']=='object_appearance':
            preview.setdefault('object_appearances',{})[sha]=sha;return
        source=result.get('observed_source')
        if not source:return
        fid=source['frame_id'];row=preview['views'].setdefault(fid,{})
        row.update(original=args['target_artifact_id'],edited=sha)
        # Show the actual single-view support used by this edit, when recorded.
        for aid in args.get('supporting_artifact_ids',[]):
            path=store.asset(aid);manifest=read_json(path.with_suffix(path.suffix+'.json'))
            if manifest.get('metadata',{}).get('target_frame')==fid:row['projection']=aid


def _preview(store,attempt,world):
    preview={'views':{}}
    checkpoint=attempt/'brain_prepare_checkpoint.json'
    if checkpoint.exists():
        for row in read_json(checkpoint).get('history',[]):
            call=row['call']
            _record_preview(store,preview,world,call['name'],call['arguments'],row['result'])
    live=attempt/'reference_preview.json'
    if live.exists():
        latest=read_json(live)
        for fid,row in latest.get('views',{}).items():preview['views'].setdefault(fid,{}).update(row)
        for key in ('route_projection','character'):
            if key in latest:preview[key]=latest[key]
        preview.setdefault('object_appearances',{}).update(latest.get('object_appearances',{}))
    return preview


def publish_preparation(store,state,tools,name,args,result):
    if name not in ('edit_frame','project_view','plan_route','prepare_wan'):return
    # Editor workers and the local renderer may finish in either order. Publish
    # immutable completed artifacts under one lock, never a half-written video.
    with store._thread_lock:
        attempt=tools.directory;world=tools.world.model_dump()
        preview=_preview(store,attempt,world)
        _record_preview(store,preview,world,name,args,result)
        atomic_json(attempt/'reference_preview.json',preview)
        publish_review(store,state)


def _scene_reference(store,world,ref,provenance,preview):
    sha=ref['artifact_id'];source=store.asset(sha)
    manifest=read_json(source.with_suffix(source.suffix+'.json'))
    origin=provenance.get(sha)
    if origin is None and world.get('frames'):
        from .provenance import observed_source
        from .types import World
        origin=observed_source(store,World.model_validate(world),sha,allow_pending=True)
    fid=origin['frame_id'] if origin else sha[:12]
    prepared=preview['views'].get(fid,{})
    row={'original':sha}
    if manifest.get('kind') in ('edited_environment','edited_anchor'):
        row.update(original=manifest.get('metadata',{}).get('target_artifact_id',manifest['parents'][0]),edited=sha)
    elif prepared.get('edited')==sha:
        row.update(original=prepared['original'],edited=sha)
    if 'projection' in prepared:row['projection']=prepared['projection']
    for aid in manifest.get('metadata',{}).get('supporting_artifact_ids',[]):
        path=store.asset(aid);support=read_json(path.with_suffix(path.suffix+'.json'))
        if support.get('metadata',{}).get('target_frame')==fid:row['projection']=aid
    return fid,row


def publish_review(store,state):
    with store._thread_lock:return _publish_review(store,state)


def _publish_review(store,state):
    cut=store.cut(state['cut_id']);attempt=cut/f'attempt_{state["attempt"]:03d}'
    public=store.review_cut(state['cut_id']);manifest=cut/'review_exports.json';outputs=[]
    def copy(source,name):
        source=Path(source)
        if not source.is_file():return
        target=public/name;target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_name(target.name+'.tmp');shutil.copyfile(source,tmp);os.replace(tmp,target)
        outputs.append(name)
    def asset(sha,stem):
        source=store.asset(sha);copy(source,stem+source.suffix)
    def write(name,text):
        target=public/name;target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_name(target.name+'.tmp');tmp.write_text(text);os.replace(tmp,target);outputs.append(name)
    for name in ['generated.mp4','stitched.mp4','overview.jpg']:
        copy(attempt/name,name)
    write('instruction.txt',state.get('instruction','')+'\n')
    world=_world(store,attempt);preview=_preview(store,attempt,world)
    refs_path=attempt/'references.json';final=refs_path.exists()
    refs=read_json(refs_path) if final else []
    notes=['This directory contains the final selected references.' if final else 'Preparation in progress: completed candidates are shown; final selection is pending.',
           'Per-view directories: original is the edit input; edited is the result, and projection is the matching point-cloud view, where available.',
           'See character in the parent directory for identity and projection.mp4 for the complete route.',
           'Matching-view projections support editing; they are not additional images submitted to Wan.','']
    provenance_path=attempt/'reference_provenance.json'
    provenance={r['reference_artifact_id']:r['observed_source'] for r in read_json(provenance_path)} if provenance_path.exists() else {}
    views=[]
    if final:
        for i,ref in enumerate(refs):
            sha=ref['artifact_id'];kind=ref['kind']
            if kind in ('environment','destination','transition'):
                fid,row=_scene_reference(store,world,ref,provenance,preview);views.append((fid,row))
                notes.append(f'Reference {i+1}: {kind}, frame {fid}.')
            else:
                stem=('character' if kind=='character' else 'projection' if kind=='projection' else
                      'references/continuation' if kind=='continuation' else f'references/{i+1:02d}_{kind}')
                asset(sha,stem)
                notes.append(f'Reference {i+1}: {kind}.')
    else:
        character=preview.get('character') or world.get('character_artifact_id')
        if character:asset(character,'character')
        for sha in preview.get('object_appearances',{}):asset(sha,f'references/object_appearance_{sha[:12]}')
        copy(attempt/'continuation.mp4','references/continuation.mp4')
        if preview.get('route_projection'):asset(preview['route_projection'],'projection')
        # Legacy completed/stopped outputs can be published without rebuilding.
        elif state['status'] in ('awaiting_review','accepted','rejected','stopped'):
            copy(attempt/'projection.mp4','projection.mp4')
        views=list(preview['views'].items())
    used=set()
    for fid,row in views:
        folder=re.sub(r'[^A-Za-z0-9_-]','_',fid)[:120] or 'view'
        if folder in used:folder+='_'+row.get('edited',row['original'])[:12]
        used.add(folder)
        for label in ('original','edited','projection'):
            if row.get(label):asset(row[label],f'references/{folder}/{label}')
        notes.append(f'{folder}/: '+('Before/after edit comparison' if row.get('edited') else 'Original view; no edit yet')+
                     ('; matching-view projection included.' if row.get('projection') else '; no matching-view projection recorded.'))
    write('references/README.txt','\n'.join(notes)+'\n')
    if (attempt/'prepared.json').exists():
        write('prompt.txt',read_json(attempt/'prepared.json')['input']['prompt']+'\n')
    if state['status']=='accepted':
        character=world.get('character_artifact_id')
        if character:asset(character,'character')
        copy(attempt/'world/world.html','world.html')
        for source in (attempt/'world').glob('*.html'):
            if source.name!='world.html':copy(source,'scenes/'+source.name)
        for name in ['mask_contact.jpg','depth_contact.jpg']:copy(attempt/name,name)
    labels={'awaiting_review':'Awaiting video review before analysis and world ingestion.',
            'processing':'Video authorized for analysis; world ingestion follows successful analysis.',
            'accepted':'Video ingested into world state. See review records for the visual verdict.',
            'rejected':'Video rejected; awaiting revision based on feedback.',
            'stopped':'Task stopped.','running':{'prepare':'Preparing references; completed candidates appear as they become available.',
                'generate':'Generating video; selected references are available in references.',
                'trim_tail':'Inspecting the ending for optional frame-accurate trimming.',
                'stitch':'Assembling videos.'}.get(state.get('stage'),'Preparing or generating video.')}
    write('status.txt',labels.get(state['status'],state['status'])+'\n'+f'Current version: attempt_{state["attempt"]:03d}\n')
    old=read_json(manifest) if manifest.exists() else []
    for name in set(old)-set(outputs):
        path=public/name
        if path.is_file() or path.is_symlink():path.unlink()
    for name in ['references','scenes']:
        directory=public/name
        if directory.is_dir():
            for nested in sorted(directory.rglob('*'),key=lambda p:len(p.parts),reverse=True):
                if nested.is_dir() and not nested.is_symlink() and not any(nested.iterdir()):nested.rmdir()
            if not any(directory.iterdir()):directory.rmdir()
    atomic_json(manifest,outputs)
    return public
