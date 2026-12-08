"""Remove reproducible working copies, never assets or execution evidence."""
from pathlib import Path
import re
import shutil

from .store import atomic_json, digest, read_json


def cleanup_window_inputs(store, directory):
    """Only completed/cached windows with retained sources are eligible.

    Keep RGB-D, aligned cache, jobs, manifests and logs. The deleted files are
    re-encoded input images and worker-mask copies, recreated on a cache miss.
    Hashes of these exact working inputs are saved before deletion.
    """
    directory=Path(directory)
    cache=directory/'aligned_cache.json';job_path=directory/'vggt_job.json'
    if directory.is_symlink() or not cache.is_file() or not job_path.is_file():return 0
    cached=read_json(cache);job=read_json(job_path)
    if not cached.get('records') or not all(Path(r['rgbd']).is_file() for r in cached['records']):return 0
    signature=cached['signature'];frames=signature['frames']
    if len(job['paths'])!=len(frames):return 0
    # Verify immutable inputs remain available before removing any copies.
    sources=[]
    for i,frame in enumerate(frames):
        try:
            sources.append(str(store.asset(frame['artifact_id'])))
            if frame.get('mask_artifact_id'):
                sources.append(str(store.asset(frame['mask_artifact_id'])))
            elif i<len(signature.get('prior_rgbd',[])):
                path=Path(signature['prior_rgbd'][i])
                sources.append(str(store.asset(digest(path))))
            else:return 0
        except (KeyError,ValueError,FileNotFoundError):return 0
    root=directory.resolve();files=[]
    for index,source in enumerate(job['paths']):
        image=directory/'input'/f'{index:08d}.jpg'
        mask=directory/'masks'/f'{index:08d}.png'
        if Path(source).resolve()!=image.resolve() or Path(job['mask_dir']).resolve()!=(root/'masks'):return 0
        for path in (image,mask):
            if path.parent.is_symlink() or path.is_symlink():return 0
            if path.is_file():files.append({'path':str(path.relative_to(directory)),
                                          'sha256':digest(path),'bytes':path.stat().st_size})
    if not files:return 0
    report={'reason':'Completed reconstruction; retained immutable sources and RGB-D cache',
            'sources':sorted(set(sources)),'signature':signature,'files':files}
    # Do not overwrite the evidence for an earlier input/configuration version.
    import hashlib,json
    key=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()
    record=directory/'input_cleanup'/f'{key}.json'
    if not record.exists():atomic_json(record,report)
    freed=0
    for item in files:
        path=directory/item['path']
        path.unlink();freed+=item['bytes']
    for name in ('input','masks'):
        path=directory/name
        if path.is_dir() and not any(path.iterdir()):path.rmdir()
    store.event('temporary_cleanup',{'directory':str(directory),'bytes':freed,'manifest':str(record)})
    return freed


def cleanup_normalized_uploads(store):
    """Transport images have already been copied into immutable assets."""
    root=store.root/'uploads'/'normalized'
    if root.is_symlink() or not root.is_dir():return 0
    freed=0
    for path in root.glob('*.png'):
        if path.is_symlink() or not re.fullmatch(r'[a-f0-9]{64}',path.stem):continue
        try:store.asset(digest(path))
        except (KeyError,ValueError):continue
        size=path.stat().st_size;path.unlink();freed+=size
    if freed:store.event('temporary_cleanup',{'directory':str(root),'bytes':freed})
    return freed


def prune_projection_cache(store, budget_bytes):
    """Bound disposable dense-cloud caches; keep the most recently used one.

    Called only at a completed stage, with no renderer/cache worker running.
    Accepted RGB-D and rendered evidence remain intact; evicted clouds rebuild.
    """
    root=store.root/'_internal'/'projection_clouds'
    if budget_bytes<=0 or root.is_symlink() or not root.is_dir():return 0
    entries=[]
    for path in root.iterdir():
        if path.is_symlink() or not path.is_dir() or not re.fullmatch(r'[a-f0-9]{64}',path.name):continue
        files=list(path.iterdir())
        if {p.name for p in files}!={'sources.json','points.npy','colors.npy'}:continue
        if any(p.is_symlink() or not p.is_file() for p in files):continue
        entries.append((path.stat().st_mtime_ns,path,sum(p.stat().st_size for p in files)))
    entries.sort(key=lambda row:(row[0],row[1].name))
    total=sum(size for _,_,size in entries);freed=0;removed=[]
    for _,path,size in entries[:-1]:
        if total<=budget_bytes:break
        shutil.rmtree(path);total-=size;freed+=size;removed.append(path.name)
    if removed:store.event('projection_cache_cleanup',{'keys':removed,'bytes':freed,'remaining_bytes':total,
                                                     'budget_bytes':budget_bytes})
    return freed


def cleanup_completed_attempt(cfg,store,attempt):
    if not cfg.get('runtime',{}).get('cleanup_temporary_files',True):return 0
    freed=0
    reconstruction=Path(attempt)/'reconstruction'
    windows=list(reconstruction.glob('window_*'))
    for group in reconstruction.glob('segmentation_*'):
        if group.is_dir() and not group.is_symlink():
            windows+=list(group.glob('window_*'))
    for window in sorted(windows):
        freed+=cleanup_window_inputs(store,window)
    freed+=cleanup_normalized_uploads(store)
    budget=cfg.get('runtime',{}).get('projection_cache_max_mib',2048)
    freed+=prune_projection_cache(store,int(budget*1024**2))
    return freed
