"""Canonical CV camera coordinates, robust Sim(3), exact-anchor interpolation."""
from pathlib import Path
import heapq
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .media import encode_frames

def unproject(depth,K,c2w):
    y,x=np.indices(depth.shape); xy=np.stack([x,y,np.ones_like(x)],axis=-1)
    camera=(xy@np.linalg.inv(K).T)*depth[...,None]
    return camera@c2w[:3,:3].T+c2w[:3,3]

def valid_depth(depth,conf,dynamic,percentile=10,edge_rtol=.03):
    base=np.isfinite(depth)&(depth>0)&np.isfinite(conf)&(~dynamic.astype(bool))
    hi=cv2.dilate(depth.astype('float32'),np.ones((3,3),np.uint8))
    lo=cv2.erode(depth.astype('float32'),np.ones((3,3),np.uint8))
    base &= ((hi-lo)/np.maximum(np.abs(depth),1e-6)<=edge_rtol)
    if not base.any(): return base
    threshold=np.percentile(conf[base],percentile)
    return base&(conf>=threshold)&(conf>1e-5)

def fit_similarity(source,target):
    x=np.asarray(source,dtype=float);y=np.asarray(target,dtype=float)
    if len(x)<3 or x.shape!=y.shape:raise ValueError('Need corresponding 3D points')
    xc=x-x.mean(0);yc=y-y.mean(0)
    if np.linalg.matrix_rank(xc)<2:raise ValueError('Degenerate alignment')
    u,s,vt=np.linalg.svd(yc.T@xc/len(x));d=np.ones(3);d[-1]=np.linalg.det(u@vt)
    R=u@np.diag(d)@vt; scale=(s*d).sum()/np.mean(np.sum(xc*xc,axis=1))
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid Sim3 scale')
    t=y.mean(0)-scale*R@x.mean(0)
    return scale,R,t

def robust_similarity(source,target,min_points=30,max_relative_rmse=.08,seed=42):
    x=np.asarray(source);y=np.asarray(target)
    finite=np.isfinite(x).all(1)&np.isfinite(y).all(1);x=x[finite];y=y[finite]
    if len(x)<min_points:raise ValueError('Insufficient static overlap; cannot merge scene')
    extent=max(float(np.linalg.norm(np.percentile(y,90,axis=0)-np.percentile(y,10,axis=0))),1e-6)
    threshold=extent*max_relative_rmse; rng=np.random.default_rng(seed);best=None
    for _ in range(100):
        ids=rng.choice(len(x),3,replace=False)
        try: s,R,t=fit_similarity(x[ids],y[ids])
        except ValueError:continue
        residual=np.linalg.norm(s*x@R.T+t-y,axis=1);inliers=residual<threshold
        if best is None or inliers.sum()>best.sum():best=inliers
    if best is None or best.sum()<min_points:raise ValueError('Static overlap alignment failed')
    s,R,t=fit_similarity(x[best],y[best]);rmse=float(np.sqrt(np.mean(np.sum((s*x[best]@R.T+t-y[best])**2,axis=1))))
    if rmse/extent>max_relative_rmse:raise ValueError('Alignment residual too high')
    return s,R,t,{'inliers':int(best.sum()),'points':len(x),'relative_rmse':rmse/extent,'scale':float(s)}

def transform_pose(c2w,scale,R,t):
    p=np.array(c2w,copy=True);p[:3,:3]=R@p[:3,:3];p[:3,3]=scale*R@p[:3,3]+t
    return p

def observed_transition_frames(world,edge):
    """An observed connection need not have been traversed already."""
    return [fid for fid in edge.frame_ids if fid in world.frames
            and world.frames[fid].cut_id in world.accepted_cut_ids] if edge.evidence else []

def route_has_unknown_destination(plan):
    # Exploring a first passage between two recorded scenes does not erase the
    # destination's observed RGB. A described new tail is still unknown.
    return bool(plan.target_scene_description or
                (plan.mode=='explore' and len(plan.scene_ids)<2))

def validate_route_connections(world,plan):
    for tid in plan.transition_ids:
        if tid not in world.transitions:raise ValueError('Unknown transition: '+tid)
        edge=world.transitions[tid]
        observed=observed_transition_frames(world,edge)
        if not observed:raise ValueError('Transition requires accepted observed connection frames: '+tid)
        if not set(observed)&set(plan.anchor_frame_ids):
            raise ValueError('Route must include a historical anchor covering transition '+tid)
        if not edge.traversed and plan.mode!='explore':
            raise ValueError('Observed but untraversed transition requires mode=explore; keep its transition ID and anchor: '+tid)
    for a,b in zip(plan.scene_ids,plan.scene_ids[1:]):
        if not any({world.transitions[t].from_scene,world.transitions[t].to_scene}=={a,b}
                   for t in plan.transition_ids):
            raise ValueError('Known scene sequence requires an observed connecting transition; '
                             'keep the real ID and use mode=explore for a first passage')

def validate_route_endpoint(world,plan,required=False):
    if required and not plan.endpoint_reason.strip():
        raise ValueError('Fresh route requires endpoint_reason: inspect historical destination cameras; '
                         'set endpoint_frame_id when applicable, otherwise explain why none applies')
    fid=plan.endpoint_frame_id
    if fid is None:return
    frame=world.frames.get(fid)
    if frame is None or frame.cut_id not in world.accepted_cut_ids:
        raise ValueError('Historical endpoint must be a frame from an accepted cut')
    if route_has_unknown_destination(plan):
        raise ValueError('Unknown destination cannot claim a historical endpoint camera')
    if not plan.anchor_frame_ids or plan.anchor_frame_ids[-1]!=fid:
        raise ValueError('Historical endpoint must be the final anchor, not merely core evidence')
    order=route_waypoint_order(plan,len(plan.anchor_frame_ids)+len(plan.explore_poses))
    if order[-1]!=len(plan.anchor_frame_ids)-1:
        raise ValueError('Historical endpoint must be the final visited pose; do not append planned cameras after it')

def graph_route(world,start_scene,target_scene):
    graph={}
    for edge in world.transitions.values():
        if edge.to_scene and observed_transition_frames(world,edge):
            graph.setdefault(edge.from_scene,[]).append((edge.to_scene,edge.id))
            graph.setdefault(edge.to_scene,[]).append((edge.from_scene,edge.id))
    queue=[(0,start_scene,[],[start_scene])];seen=set()
    while queue:
        n,node,edges,scenes=heapq.heappop(queue)
        if node==target_scene:return scenes,edges
        if node in seen:continue
        seen.add(node)
        for nxt,eid in graph.get(node,[]):heapq.heappush(queue,(n+1,nxt,edges+[eid],scenes+[nxt]))
    raise ValueError('No observed connection; explore through an evidenced entry')

def latest_local_frames(world,scene_ids,transition_ids):
    # Latest accepted visit per scene/transition, not the global fused point cloud.
    ids=[];cut_order={cut:i for i,cut in enumerate(world.accepted_cut_ids)}
    groups=[world.scenes[s].frame_ids for s in scene_ids]
    groups += [world.transitions[t].frame_ids for t in transition_ids]
    for group in groups:
        candidates=[world.frames[f] for f in group if f in world.frames and world.frames[f].rgbd_path]
        if not candidates:continue
        latest=max(cut_order.get(f.cut_id,-1) for f in candidates)
        ids.extend(f.id for f in candidates if cut_order.get(f.cut_id,-1)==latest)
    return list(dict.fromkeys(ids))

def validate_route_structure(world,plan):
    """Cheap constraints independent of freshly reconstructed coordinates."""
    if plan.mode=='retrace' and plan.explore_poses:
        raise ValueError('Retrace cannot replace historical anchor poses. Inspect historical target frames and select an observed endpoint; do not relabel a known return as exploration for a better composition.')
    if not plan.anchor_frame_ids:raise ValueError('Route has no localized anchors')
    for fid in plan.anchor_frame_ids:
        if fid not in world.frames:raise ValueError('Unknown route anchor: '+fid)
        if world.frames[fid].pose is None:raise ValueError(f'Frame {fid} needs localization before becoming an anchor')
    for pose in plan.explore_poses:
        if pose.provenance!='planned':raise ValueError('Unknown-space pose must be marked planned')
    route_waypoint_order(plan,len(plan.anchor_frame_ids)+len(plan.explore_poses))


def route_waypoints(world,plan):
    validate_route_structure(world,plan)
    poses=[];Ks=[]
    for fid in plan.anchor_frame_ids:
        frame=world.frames[fid]
        if frame.pose is None:raise ValueError(f'Frame {fid} needs localization before becoming an anchor')
        poses.append(np.array(frame.pose.c2w));Ks.append(np.array(frame.pose.intrinsics))
    for pose in plan.explore_poses:
        if pose.provenance!='planned':raise ValueError('Unknown-space pose must be marked planned')
        poses.append(np.array(pose.c2w));Ks.append(np.array(pose.intrinsics))
    return poses,Ks

def route_waypoint_order(plan,count):
    order=plan.waypoint_order or list(range(count))
    historical=len(plan.anchor_frame_ids)
    if (not order or order[0]!=0 or sorted(order)!=list(range(count))
            or [i for i in order if i<historical]!=list(range(historical))):
        raise ValueError('waypoint_order must visit EVERY pose exactly once from0 and preserve historical anchor order')
    return order

def validate_route_timeline(plan,output_duration):
    """Reject malformed timing before loading/reconstructing geometry."""
    if len(plan.timeline)<2:
        raise ValueError('plan_route requires timeline covering 0 through the full requested output duration; repeat pose_index for holds')
    t=np.array([k.time for k in plan.timeline],dtype=float)
    ids=[k.pose_index for k in plan.timeline]
    if not np.isfinite(output_duration) or output_duration<=0:
        raise ValueError('Full timeline needs positive output duration')
    if abs(t[0])>1e-6 or abs(t[-1]-output_duration)>1e-6 or np.any(np.diff(t)<=0):
        raise ValueError(f'timeline must start at0, end at{output_duration}s and have strictly increasing times; include all movement and holds')
    order=route_waypoint_order(plan,len(plan.anchor_frame_ids)+len(plan.explore_poses))
    visits=[idx for n,idx in enumerate(ids) if n==0 or idx!=ids[n-1]]
    if visits!=order:
        raise ValueError('timeline must visit EVERY anchor and explore pose in order; repeated indices are holds, not skipped route sections')
    return t,ids

def motion_time_bounds(distance,angle,cfg):
    """Default smoothstep pace and the hard minimum after bounded speedup."""
    nominal=max(1.5*distance/cfg['max_translation_speed'],
                1.5*angle/cfg['max_rotation_deg_per_second'])
    return nominal,nominal/cfg.get('max_speed_multiplier',1.0)

def timed_route_trajectory(world,plan,cfg,output_duration,projection_budget):
    """Sample the COMPLETE authored timeline, uniformly compressed to the input budget.

    Endpoints and every timed key pose are retained. Key times are rounded to the
    nearest encoded frame (<=half a reference-frame error); no route tail is cut.
    Bounded speedup applies to output time, not the compressed reference.
    """
    poses,Ks=route_waypoints(world,plan)
    timeline=plan.timeline
    t,ids=validate_route_timeline(plan,output_duration)
    if not np.isfinite(output_duration) or output_duration<=0 or not np.isfinite(projection_budget) or projection_budget<1:
        raise ValueError('Full timeline needs positive output duration and at least1 second of projection budget')
    violations=[];segments=[]
    for index,(left,right,dt) in enumerate(zip(ids[:-1],ids[1:],np.diff(t))):
        p0,p1=poses[left],poses[right]
        angle=np.rad2deg((Rotation.from_matrix(p0[:3,:3]).inv()*Rotation.from_matrix(p1[:3,:3])).magnitude())
        nominal,minimum=motion_time_bounds(np.linalg.norm(p1[:3,3]-p0[:3,3]),angle,cfg)
        segments.append({'timeline_index':index,'from_pose_index':left,'to_pose_index':right,
                         'allocated_seconds':float(dt),'minimum_motion_seconds':float(minimum),
                         'default_motion_seconds':float(nominal),
                         'required_speed_multiplier':float(nominal/dt),
                         'violates_speed':bool(dt+1e-6<minimum)})
        if dt+1e-6<minimum:
            violations.append(f'timeline segment {left}->{right} needs at least{minimum:.3f}s in OUTPUT time, got{dt:.3f}s')
    if violations:
        from .recovery import ToolRepairError
        minimum_total=sum(s['minimum_motion_seconds'] for s in segments)
        raise ToolRepairError(f'{len(violations)} timeline speed-limit violation(s):\n'+'\n'.join(violations)+
                         '\nRevise all listed segments together; redistribute movement/hold times without truncating the route. '
                         'The planner must author the revised timeline; no times have been changed automatically.',
                         {'code':'route_timing_speed','segments':segments,
                          'speed_multiplier_limit':cfg.get('max_speed_multiplier',1.0),
                          'default_motion_total_seconds':sum(s['default_motion_seconds'] for s in segments),
                          'output_duration':float(output_duration),'minimum_motion_total_seconds':float(minimum_total),
                          'motion_fits_duration':bool(minimum_total<=output_duration+1e-6),
                          'remaining_seconds_after_minimum_motion':float(output_duration-minimum_total),
                          'preferred_change':'timeline' if minimum_total<=output_duration+1e-6 else 'route_feasibility',
                          'instruction':'Minimum motion already includes the permitted bounded speedup; default motion is a pacing reference, not a hard minimum. '
                          'If motion fits, first redistribute timeline times while retaining enough time for story actions. '
                          'Keep valid anchors, endpoint, projection_sources and edits unless separate evidence requires a change. '
                          'If minimum motion alone exceeds duration, retiming cannot fix it: inspect unnecessary planned detours '
                          'without dropping required historical anchors, splitting the journey or changing requested duration. '
                          'Submit a complete corrected plan_route; unchanged joint sources reuse the reconstruction cache. '
                          'Do not repeat retrieval/localization/editing merely because timing failed. All validators still apply.'})
    fps=cfg['render_fps']
    count=int(np.floor(min(output_duration,projection_budget)*fps+1e-8))
    if count<2:raise ValueError('Projection timeline has too few frames')
    key_indices=np.rint(t/output_duration*(count-1)).astype(int)
    if np.any(np.diff(key_indices)<=0):
        raise ValueError('Timeline stages collapse to the same projection frame; merge redundant stages or allocate more time')
    frames=np.empty((count,4,4));intrinsics=np.empty((count,3,3));output_times=np.empty(count)
    for n,(left,right) in enumerate(zip(ids[:-1],ids[1:])):
        start,end=key_indices[n:n+2];u=np.linspace(0,1,end-start+1);smooth=u*u*(3-2*u)
        p0,p1=poses[left],poses[right]
        segment=np.repeat(np.eye(4)[None],len(u),axis=0)
        segment[:,:3,:3]=Slerp([0,1],Rotation.from_matrix(np.stack([p0[:3,:3],p1[:3,:3]])))(smooth).as_matrix()
        segment[:,:3,3]=(1-smooth[:,None])*p0[:3,3]+smooth[:,None]*p1[:3,3]
        segment[0]=p0;segment[-1]=p1
        frames[start:end+1]=segment
        intrinsics[start:end+1]=(1-smooth[:,None,None])*Ks[left]+smooth[:,None,None]*Ks[right]
        output_times[start:end+1]=t[n]+u*(t[n+1]-t[n])
    anchors=[int(key_indices[ids.index(i)]) for i in range(len(poses))]
    seconds=count/fps
    timing={'output_duration':float(output_duration),'projection_duration':seconds,'fps':fps,'frames':count,
            'speed_multiplier_limit':cfg.get('max_speed_multiplier',1.0),'motion_segments':segments,
            'output_seconds_per_projection_second':float(output_duration/seconds),
            'keyframe_output_times':t.tolist(),'keyframe_indices':key_indices.tolist(),
            'keyframe_projection_times':(key_indices/fps).tolist(),'keyframe_pose_indices':ids,
            'keyframe_reasons':[k.reason for k in timeline],
            'sampling':'Endpoint-inclusive; timed poses snap to nearest frame on the full compressed timeline; final pose occupies last frame.'}
    return frames,intrinsics,output_times,anchors,timing

def voxel_reduce(points,colors,size=.025):
    if len(points)==0:return points,colors
    if not np.isfinite(size) or size<=0:raise ValueError('Voxel size must be positive and finite')
    voxels=np.floor(points/size).astype(np.int64)
    low=voxels.min(axis=0);high=voxels.max(axis=0)
    spans=[int(hi)-int(lo)+1 for lo,hi in zip(low,high)]
    # Collision-free integer keys preserve np.unique(axis=0)'s lexicographic
    # order and first-input winner, without sorting millions of row records.
    if spans[0]*spans[1]*spans[2]<=np.iinfo(np.int64).max:
        shifted=voxels-low
        keys=(shifted[:,0]*spans[1]+shifted[:,1])*spans[2]+shifted[:,2]
        _,ids=np.unique(keys,return_index=True)
    else:
        _,ids=np.unique(voxels,axis=0,return_index=True)
    return points[ids],colors[ids]

def cloud_from_rgbd(files,voxel_size=.025):
    xyz=[];rgb=[]
    for file in files:
        with np.load(file) as d:
            pts=unproject(d['depth'],d['K'],d['c2w']);v=d['valid'].astype(bool)
            xyz.append(pts[v]);rgb.append(d['rgb'][v])
    if not xyz:return np.empty((0,3)),np.empty((0,3),np.uint8)
    points,colors=np.concatenate(xyz),np.concatenate(rgb)
    # Projection retains every quality-filtered sample. Voxel reduction is only
    # used by callers explicitly requesting a reduced world/display cloud.
    if voxel_size is None:return points,colors
    return voxel_reduce(points,colors,voxel_size)

def render(points,colors,c2w,K,width,height,radius=1):
    camera=(points-c2w[:3,3])@c2w[:3,:3];valid=np.isfinite(camera).all(1)&(camera[:,2]>1e-4)
    q=camera[valid];col=colors[valid];rgb=np.zeros((height,width,3),np.uint8);depth=np.zeros((height,width),np.float32)
    if not len(q):return rgb,depth
    uv=q@K.T;uv=np.rint(uv[:,:2]/uv[:,2:]).astype(int)
    ids=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
    uv=uv[ids];q=q[ids];col=col[ids]
    # Depth order is identical for every splat offset; sort it once per frame.
    order=np.argsort(q[:,2],kind='stable');uv=uv[order];q=q[order];col=col[order]
    # Draw far-to-near with explicit depth testing, preserving occlusion.
    zbuf=np.full((height,width),np.inf)
    for dx in range(-radius,radius+1):
        for dy in range(-radius,radius+1):
            x=uv[:,0]+dx;y=uv[:,1]+dy;inside=(x>=0)&(x<width)&(y>=0)&(y<height)
            x=x[inside];y=y[inside];z=q[inside,2];c=col[inside]
            flat=y*width+x
            _,sel=np.unique(flat,return_index=True)
            xx=x[sel];yy=y[sel];zz=z[sel];ok=zz<zbuf[yy,xx]
            rgb[yy[ok],xx[ok]]=c[sel][ok];zbuf[yy[ok],xx[ok]]=zz[ok]
    depth[np.isfinite(zbuf)]=zbuf[np.isfinite(zbuf)]
    return rgb,depth

def projection_settings(cfg, source_image_size):
    """Derive the video viewport from Wan's aspect ratio, including old configs."""
    g=cfg['geometry'].copy()
    height=int(g['render_height'])
    if height<2 or height%2:raise ValueError('Projection render_height must be a positive even size')
    from .video_backend import settings
    ratio=settings(cfg).get('ratio')
    if ratio in (None,'auto','adaptive'):
        rw,rh=source_image_size
    else:
        try:rw,rh=map(float,ratio.split(':'))
        except (ValueError,AttributeError):raise ValueError('Wan ratio must be W:H or adaptive') from None
    if not np.isfinite([rw,rh]).all() or rw<=0 or rh<=0:raise ValueError('Invalid projection aspect ratio')
    g['render_width']=max(2,2*int(round(height*rw/rh/2)))
    return g


def projection_intrinsics(K, source_shape, output_size, source_image_size=None):
    """Undo VGGT's crop/resize, then scale uniformly into the output viewport."""
    sh,sw=source_shape
    iw,ih=source_image_size or (sw,sh)
    ow,oh=output_size
    cw,ch=iw,ih
    # The official loader center-crops H/W to [0.5, 2] before patch rounding.
    if source_image_size is not None:
        if ih/iw<.5:cw=min(iw,max(1,round(ih/.5)))
        elif ih/iw>2:ch=min(ih,max(1,round(iw*2)))
    restore=np.array([[cw/sw,0,(iw-cw)//2],[0,ch/sh,(ih-ch)//2],[0,0,1.]])
    scale=min(ow/iw,oh/ih)
    viewport=np.array([[scale,0,(ow-scale*iw)/2],[0,scale,(oh-scale*ih)/2],[0,0,1.]])
    return viewport@restore@np.asarray(K)


def project_video(points,colors,poses,Ks,output,cfg,source_shape,renderer=None,source_image_size=None):
    from .rendering import PointRenderer
    from contextlib import nullcontext
    from .store import atomic_json
    import time
    width,height=cfg['render_width'],cfg['render_height']
    coverage=[];render_seconds=[];started=time.perf_counter()
    def frames():
        for pose,K in zip(poses,Ks):
            K=projection_intrinsics(K,source_shape,(width,height),source_image_size)
            tick=time.perf_counter()
            image,depth=active.render(pose,K,width,height,cfg['point_radius'])
            render_seconds.append(time.perf_counter()-tick)
            coverage.append(float((depth>0).mean()));yield image
    with (nullcontext(renderer) if renderer is not None else PointRenderer(points,colors,cfg.get('render_backend','auto'),cfg.get('render_cuda_min_points',20000))) as active:
        encode_frames(frames(),output,cfg['render_fps'])
        atomic_json(Path(output).with_suffix('.render.json'),{'backend':active.backend,'points':len(points),
            'width':width,'height':height,'source_shape':list(source_shape),
            'source_image_size':list(source_image_size) if source_image_size else None,
            'frames':len(coverage),'render_seconds':sum(render_seconds),'total_seconds':time.perf_counter()-started})
    return coverage

def viewer_html(points,colors,output,cameras=()):
    # Standalone WebGL point viewer; no CDN, server, or global-cloud projection dependency.
    import json
    if len(points)>150000:
        ids=np.linspace(0,len(points)-1,150000).astype(int);points=points[ids];colors=colors[ids]
    data=json.dumps({'points':np.round(points,4).tolist(),'colors':colors.tolist()})
    template=Path(__file__).with_name('viewer.html').read_text()
    Path(output).write_text(template.replace('__CLOUD_DATA__',data))
