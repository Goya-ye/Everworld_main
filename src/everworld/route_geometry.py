"""Case-cached joint RGB-D with attempt-local routes; accepted evidence is immutable."""
from pathlib import Path
import hashlib
import json
import shutil
import fcntl
from functools import lru_cache
import numpy as np
from .store import atomic_json, read_json, digest
from .config import resolve
from .geometry import transform_pose,validate_route_timeline,route_has_unknown_destination
from .array_io import save_rgbd
from .types import Pose, RouteReview, RoutePlan
from .reconstruction import VGGTSession


def enabled(cfg):
    return cfg.get('geometry', {}).get('joint_route_reconstruction', False)


def select_sources(world, plan, cfg):
    """Keep cores and complementary views; expand both with bounded same-cut/scene neighbors."""
    if not plan.projection_sources:
        raise ValueError('plan_route requires projection_sources: observed anchors, target-identifying RGB and necessary connections, with region/state reasons')
    cores=[s.frame_id for s in plan.projection_sources]
    if len(cores)!=len(set(cores)):
        raise ValueError('projection_sources contains duplicate frames')
    supplements=[s.frame_id for s in plan.geometry_sources]
    if len(supplements)!=len(set(supplements)) or set(supplements)&set(cores):
        raise ValueError('geometry_sources must contain unique frames distinct from projection_sources')
    if not set(plan.anchor_frame_ids)<=set(cores):
        raise ValueError('projection_sources must include EVERY route anchor, starting with the current tail')
    start=world.current_frame_id
    if start not in cores or not world.frames[start].pose or not world.frames[start].rgbd_path:
        raise ValueError('Joint route geometry requires the localized actual current tail')
    cores=[start]+[f for f in cores if f!=start]
    seeds=cores+supplements
    scope=set(plan.scene_ids)
    transition_frames=set()
    for tid in plan.transition_ids:
        transition_frames.update(world.transitions[tid].frame_ids)
    for fid in seeds:
        if fid not in world.frames:
            raise ValueError('Unknown projection source frame: '+fid)
        f=world.frames[fid]
        if f.cut_id not in world.accepted_cut_ids:
            raise ValueError('Projection sources must be accepted observations: '+fid)
        if f.scene_id not in scope and fid not in transition_frames and fid!=start:
            raise ValueError('Projection source is outside the planned scenes/transitions: '+fid)
        if not f.mask_artifact_id:
            raise ValueError('Projection source needs an existing dynamic mask: '+fid)
    limit=cfg['geometry'].get('projection_max_frames',72)
    if len(cores)>limit:
        raise ValueError(f'{len(cores)} essential projection sources exceed joint reconstruction budget {limit}; choose nonredundant sources without dropping required anchors/connections')
    if len(seeds)>limit:
        raise ValueError(f'{len(seeds)} core and geometry sources exceed joint reconstruction budget {limit}; reduce redundant geometry_sources while retaining required cores')
    radius=cfg['geometry'].get('projection_neighbor_seconds',3.0)
    cut_order={cut:i for i,cut in enumerate(world.accepted_cut_ids)}
    def chronological(fid):
        f=world.frames[fid]
        return (cut_order[f.cut_id],f.timestamp,f.index,fid)
    candidates={}
    for fid in seeds:
        center=world.frames[fid]
        rows=[f.id for f in world.frames.values() if f.id not in seeds and f.cut_id==center.cut_id
              and f.scene_id==center.scene_id and f.mask_artifact_id
              and abs(f.timestamp-center.timestamp)<=radius]
        candidates[fid]=sorted(rows,key=chronological)
    # Keep every eligible observation unless the combined budget is exceeded.
    # Thin the deduplicated chronological union, never allocate by core order.
    union=sorted({fid for rows in candidates.values() for fid in rows},key=chronological)
    budget=limit-len(seeds)
    if len(union)<=budget:
        retained=union
    elif budget==0:
        retained=[]
    elif budget==1:
        retained=[union[len(union)//2]]
    else:
        retained=[union[i] for i in np.linspace(0,len(union)-1,budget,dtype=int)]
    kept=set(retained)
    selected=seeds+retained
    # A shared neighbor can appear under multiple cores, but reconstructs once.
    neighbors={fid:[other for other in rows if other in kept] for fid,rows in candidates.items()}
    return selected, {'core_sources':[s.model_dump() for s in plan.projection_sources],
        'geometry_sources':[s.model_dump() for s in plan.geometry_sources],
        'neighbors':neighbors,'neighbor_candidates':candidates,'selected_frame_ids':selected,
        'source_budget':limit,'neighbor_radius_seconds':radius,
        'selection_policy':'cores_and_geometry_views_v2',
        'candidate_neighbor_count':len(union),
        'dropped_neighbor_ids':[fid for fid in union if fid not in kept],
        'note':'Original observed RGB and saved dynamic masks only. Older region eligibility is an authored state decision, not inferred from recency alone.'}


@lru_cache(maxsize=8)
def _checkpoint_hash(path, size, mtime_ns, ctime_ns, inode):
    # Avoid rereading multi-GB weights on every route revision. File identity and
    # change timestamps invalidate this process-local digest cache.
    return digest(path)


def joint_geometry(cfg,store,world,plan,directory):
    ids,selection=select_sources(world,plan,cfg)
    start=world.frames[world.current_frame_id]
    checkpoint=resolve(cfg,cfg['vggt']['checkpoint'])
    weight_hash=None
    if checkpoint.is_file():
        stat=checkpoint.stat()
        weight_hash=_checkpoint_hash(str(checkpoint),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_ino)
    spec={'version':2,'weights_sha256':weight_hash,'world_version':world.version,
          'minimum_alignment_points':cfg['geometry']['minimum_alignment_points'],'frames':[{'id':fid,'rgb':world.frames[fid].artifact_id,
          'mask':world.frames[fid].mask_artifact_id} for fid in ids],
          'start_rgbd_sha256':digest(start.rgbd_path),'vggt':cfg['vggt']}
    # Verify original assets rather than edited versions. Content hashes key all derived work.
    for row in spec['frames']:
        for key in ('rgb','mask'):
            if digest(store.asset(row[key]))!=row[key]:raise ValueError('Projection source asset hash mismatch')
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    directory=Path(directory)
    cache=store.root/'_internal'/'route_geometry_cache';cache.mkdir(parents=True,exist_ok=True)
    # One immutable geometry build per content key, shared across attempts of
    # this case. Attempt-specific route/projection/review files stay separate.
    with (cache/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            return _joint_geometry(cfg,store,world,directory,ids,selection,start,spec,key,cache/key)
        finally:fcntl.flock(lock,fcntl.LOCK_UN)


def _joint_geometry(cfg,store,world,directory,ids,selection,start,spec,key,work):
    manifest_path=work/'manifest.json'
    manifest=read_json(manifest_path) if manifest_path.exists() else None
    if manifest:
        if manifest['spec']!=spec or set(manifest['frames'])!=set(ids) or any(not Path(r['rgbd']).exists() or digest(r['rgbd'])!=r['sha256'] for r in manifest['frames'].values()):
            raise ValueError('Joint route geometry cache is damaged; preserve evidence and repair before reuse')
    else:
        work.mkdir(parents=True,exist_ok=True)
        # A failed build never publishes a manifest; discard only its disposable
        # intermediates before retrying, preserving diagnostic logs.
        for name in ('input','masks','raw'):
            if (work/name).exists():shutil.rmtree(work/name)
        inp=work/'input';masks=work/'masks'
        inp.mkdir(exist_ok=True);masks.mkdir(exist_ok=True);paths=[]
        for i,fid in enumerate(ids):
            f=world.frames[fid];source=store.asset(f.artifact_id)
            dest=inp/(f'{i:04d}'+source.suffix);shutil.copyfile(source,dest);paths.append(str(dest))
            shutil.copyfile(store.asset(f.mask_artifact_id),masks/(dest.stem+'.png'))
        raw=work/'raw';job={'paths':paths,'mask_dir':str(masks),'output':str(raw),'route_reconstruction':True}
        with VGGTSession(cfg,work) as session:session.run(job,work)
        records=read_json(raw/'manifest.json')
        if len(records)!=len(ids):raise ValueError('Joint reconstruction returned incomplete sources')
        with np.load(records[0]['rgbd']) as a,np.load(start.rgbd_path) as b:
            if a['depth'].shape!=b['depth'].shape:raise ValueError('Starting camera preprocessing changed')
            valid=a['valid'].astype(bool)&b['valid'].astype(bool)&np.isfinite(a['depth'])&np.isfinite(b['depth'])&(a['depth']>0)&(b['depth']>0)
            if valid.sum()<cfg['geometry']['minimum_alignment_points']:raise ValueError('Too little shared static starting-frame depth for route geometry alignment')
            scale=float(np.median(b['depth'][valid]/a['depth'][valid]))
            if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid route geometry alignment scale')
            R=b['c2w'][:3,:3]@a['c2w'][:3,:3].T
            t=b['c2w'][:3,3]-scale*R@a['c2w'][:3,3]
            residual=np.abs(scale*a['depth'][valid]-b['depth'][valid])/b['depth'][valid]
            alignment={'method':'Exact current camera gauge plus median shared-static depth scale; one similarity for the whole joint reconstruction.',
                'scale':scale,'rotation':R.tolist(),'translation':t.tolist(),'shared_points':int(valid.sum()),
                'relative_depth_error_p50_p90':np.percentile(residual,[50,90]).tolist(),
                'limitation':'Single-camera gauge alignment is not proof of global geometry accuracy. Inspect recovered target positions before final route.'}
        frames={}
        for fid,record in zip(ids,records):
            with np.load(record['rgbd']) as d:arrays={k:d[k] for k in d.files}
            arrays['depth']=arrays['depth']*scale;arrays['c2w']=transform_pose(arrays['c2w'],scale,R,t)
            dest=work/'aligned'/(fid+'.npz');save_rgbd(dest,arrays,cfg.get('runtime',{}).get('rgbd_compression_level',1))
            frames[fid]={'rgbd':str(dest),'sha256':digest(dest),'pose':Pose(c2w=arrays['c2w'].tolist(),intrinsics=arrays['K'].tolist(),world_version=world.version).model_dump(),
                         'valid_fraction':float(arrays['valid'].mean()),'source_artifact_id':world.frames[fid].artifact_id}
        manifest={'key':key,'spec':spec,'frames':frames,'alignment':alignment,'world_version':world.version}
        atomic_json(manifest_path,manifest)
        # Only duplicate inputs/raw predictions are disposable; retain aligned evidence and job/timings.
        if (raw/'timings.json').exists():shutil.copyfile(raw/'timings.json',work/'timings.json')
        for path in (inp,masks,raw):shutil.rmtree(path)
    active=dict(manifest,selection=selection)
    atomic_json(directory/'route_geometry_current.json',active)
    return active


def local_frame(world,manifest,fid):
    f=world.frames[fid]
    if manifest and fid in manifest['frames']:
        row=manifest['frames'][fid]
        f=f.model_copy(update={'rgbd_path':row['rgbd'],'pose':Pose.model_validate(row['pose'])})
    return f


def route_camera_world(world, manifest, anchor_frame_ids):
    """Use same-frame joint extrinsics without rewriting accepted camera records.

    Keep the authored intrinsics, including the exact continuation lens. Only
    positions/orientations change, as in the isolated anchor-mismatch experiment.
    """
    frames=dict(world.frames)
    for fid in anchor_frame_ids:
        if fid not in manifest['frames']:
            raise ValueError('Route anchor missing from current joint reconstruction: '+fid)
        frame=frames[fid]
        if frame.pose is None:raise ValueError('Route anchor has no historical camera: '+fid)
        camera=manifest['frames'][fid]['pose']['c2w']
        if fid==world.current_frame_id and not np.allclose(camera,frame.pose.c2w,atol=1e-5,rtol=0):
            raise ValueError('Joint route starting camera does not match the actual continuation tail')
        frames[fid]=frame.model_copy(update={'pose':frame.pose.model_copy(update={'c2w':camera})})
    return world.model_copy(update={'frames':frames})


def validate_rgb_guided_passages(review,route,geometry,refs,world,provenance):
    """Check evidence bindings, not the semantic truth of the brain's RGB review."""
    if not review.rgb_guided_passages:return
    if world is None or provenance is None:
        raise ValueError('RGB-guided passages require accepted world and checked reference provenance')
    if route_has_unknown_destination(RoutePlan.model_validate(route)) and not route.get('explore_poses'):
        raise ValueError('RGB-guided passage requires a full planned continuation through uncertain space, not a diagnostic hold route')
    cores={s['frame_id'] for s in route.get('projection_sources',[])}
    selected={r.artifact_id for r in refs if r.kind in ('environment','transition','destination')
              and r.media_type=='reference_image'}
    sources={p['reference_artifact_id']:p['observed_source'] for p in provenance}
    seen=set()
    for passage in review.rgb_guided_passages:
        tid=passage.transition_id
        if tid in seen:raise ValueError('Duplicate RGB-guided transition decision: '+tid)
        seen.add(tid)
        if tid not in route['transition_ids'] or tid not in world.transitions:
            raise ValueError('RGB-guided passage must name an actual route transition: '+tid)
        originals=set()
        for fid in passage.frame_ids:
            f=world.frames.get(fid)
            if (f is None or f.cut_id not in world.accepted_cut_ids
                    or fid not in world.transitions[tid].frame_ids
                    or fid not in cores or fid not in geometry['frames']
                    or (f.pose is not None and f.pose.provenance=='planned')):
                raise ValueError('RGB-guided passage needs accepted original connection frames in current unified cores: '+fid)
            originals.add(f.artifact_id)
        for aid in passage.reference_artifact_ids:
            if aid not in selected or aid not in sources or sources[aid]['artifact_id'] not in originals:
                raise ValueError('RGB-guided passage needs selected scene RGB derived from its cited original connection views')
        if any(not value.strip() for value in (passage.visible_connection,passage.geometry_limitation,passage.planned_passage)):
            raise ValueError('RGB-guided passage must explain visible access, geometry uncertainty and planned continuation')


def validate_route_review(cfg,directory,refs,review=None,*,world=None,provenance=None):
    """Bind human-readable brain checks to exact latest geometry/projection, including fresh submissions."""
    directory=Path(directory);current=directory/'route_geometry_current.json'
    if not current.exists():
        if enabled(cfg) and any(r.kind=='projection' for r in refs):
            raise ValueError('Fresh projection preparation requires joint route geometry and route_review')
        return None
    geometry=read_json(current)
    route_path=directory/'route.json'
    if route_path.exists():
        route=read_json(route_path)
        planned=route.get('projection_sources',[])
        built=geometry['selection']['core_sources']
        if planned!=built:
            raise ValueError('Unified core evidence changed after reconstruction; replan and inspect the new projection before preparation')
        if route.get('geometry_sources',[])!=geometry['selection'].get('geometry_sources',[]):
            raise ValueError('Supplementary geometry sources changed after reconstruction; replan and inspect the new projection before preparation')
    if geometry['spec']['vggt']!=cfg['vggt']:raise ValueError('Route geometry configuration changed; replan before preparation')
    if review is None:
        p=directory/'route_review.json'
        if not p.exists():raise ValueError('Inspect full fresh projection/target geometry, revise route if needed, then supply route_review to prepare_wan')
        review=read_json(p)
    review=RouteReview.model_validate(review)
    if review.geometry_conflicts:
        raise ValueError('Unresolved route geometry conflicts must be repaired: '+'; '.join(review.geometry_conflicts))
    route=read_json(route_path) if route_path.exists() else {}
    validate_rgb_guided_passages(review,route,geometry,refs,world,provenance)
    refs=[r for r in refs if r.kind=='projection']
    if len(refs)!=1 or refs[0].artifact_id!=review.projection_artifact_id:
        raise ValueError('route_review must refer to the exact selected projection')
    timing=read_json(directory/'projection_timing.json')
    if review.rgb_guided_passages:
        validate_route_timeline(RoutePlan.model_validate(route),timing['output_duration'])
    if review.geometry_key!=geometry['key'] or timing['artifact_id']!=review.projection_artifact_id or timing.get('geometry_key')!=geometry['key']:
        raise ValueError('Stale route_review: inspect and review the current geometry and projection')
    if timing.get('anchor_pose_source')=='joint_frame_extrinsics_v1':
        if review.known_route_valid is not True:
            raise ValueError('Known route has not passed evidence review. Repair observed obstructions, conflicts with reliable geometry or missing required turns. Missing/low-confidence connection depth alone may use explicit rgb_guided_passages with selected observed RGB and planned exploration; do not certify missing depth as measured.')
        trajectory=directory/'trajectory.npz'
        if not trajectory.exists() or digest(trajectory)!=timing.get('trajectory_sha256'):
            raise ValueError('Reviewed joint route trajectory changed')
        route=read_json(route_path)
        if route['anchor_frame_ids']!=timing.get('anchor_frame_ids'):
            raise ValueError('Reviewed route anchors changed; replan and inspect again')
        with np.load(trajectory) as data:
            for i,fid in enumerate(route['anchor_frame_ids']):
                actual=data['c2w'][int(data['anchor_indices'][i])]
                if not np.allclose(actual,geometry['frames'][fid]['pose']['c2w'],atol=1e-5,rtol=0):
                    raise ValueError('Projection mixes historical cameras with current joint geometry: '+fid)
    if any(not Path(r['rgbd']).exists() or digest(r['rgbd'])!=r['sha256'] for r in geometry['frames'].values()):
        raise ValueError('Reviewed joint geometry changed')
    return review.model_dump()
