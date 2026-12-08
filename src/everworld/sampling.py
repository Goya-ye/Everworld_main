"""One shared frame selection for segmentation, reconstruction and visual memory."""
import hashlib
import json
from pathlib import Path
from .media import extract_frames,probe
from .store import atomic_json,read_json,digest


def sample_video(video,attempt,sample_fps):
    if sample_fps<=0:raise ValueError('sample_fps must be positive')
    identity={'version':2,'video_sha256':digest(video),'sample_fps':float(sample_fps)}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    directory=Path(attempt)/'sampling'/key;frame_dir=directory/'frames';manifest=directory/'manifest.json'
    if manifest.exists():
        data=read_json(manifest)
        rows=[{'path':str(frame_dir/r['filename']),'index':r['index'],'timestamp':r['timestamp']} for r in data['frames']]
        if rows and all(Path(r['path']).is_file() for r in rows):return directory,rows,data
    rows=extract_frames(video,frame_dir,fps=sample_fps)
    if not rows:raise ValueError('Video contains no sampled frames')
    info=probe(video)
    data={**identity,'source_fps':info['fps'],'sample_count':len(rows),'includes_tail':True,
          'frames':[{'sam_index':i,'index':r['index'],'timestamp':r['timestamp'],'filename':Path(r['path']).name} for i,r in enumerate(rows)]}
    atomic_json(manifest,data)
    return directory,rows,data


def map_sam_prompts(prompts,rows):
    """Brain uses original frame numbers; SAM3 uses positions in its sampled sequence."""
    positions={row['index']:i for i,row in enumerate(rows)};mapped=[]
    for prompt in prompts:
        original=prompt.get('frame_index',rows[0]['index'])
        if original not in positions:raise ValueError(f'Prompt frame {original} is not in the reconstruction sample set')
        item={**prompt,'frame_index':positions[original],'source_frame_index':original}
        for field in ('start_frame','end_frame'):
            if field in prompt:
                if prompt[field] not in positions:raise ValueError(f'{field} is not a sampled original index')
                item[field+'_index']=positions[prompt[field]]
        mapped.append(item)
    return mapped


def segmentation_directory(attempt,cfg,rows,prompts):
    # Pure-image reuse changes execution cost, not mask identity. Preserve
    # existing masks when switching the bounded feature cache on or off.
    sam={k:v for k,v in cfg['sam3'].items() if k!='image_feature_cache_mib'}
    identity={'version':2,'frames':[{'index':r['index'],'sha256':digest(r['path'])} for r in rows],
              'prompts':prompts,'sam3':sam}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    directory=Path(attempt)/'segmentation'/key;directory.mkdir(parents=True,exist_ok=True)
    atomic_json(directory/'signature.json',identity)
    return directory
