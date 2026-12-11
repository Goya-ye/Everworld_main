"""Explicit domain tools available to the brain, with evidence and visual returns."""
import copy,json,re
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .types import Evidence,RoutePlan,EditRequest,Reference,FrameRecord,DynamicState,Scene,Transition
from .geometry import graph_route,latest_local_frames,timed_route_trajectory,validate_route_timeline,project_video,render,projection_settings,projection_intrinsics
from .geometry import validate_route_connections,validate_route_endpoint,validate_route_structure
from .wan import WanClient,validate_references,select_references,resolve_reference_tokens,continuation_timing
from . import video_backend
from .brain import ImageEditor
from .store import atomic_json,read_json,digest
from .tool_args import INPUT_ARGUMENTS, ARGUMENTS
from .tool_protocol import expand_arguments
from .provenance import observed_source,validate_rgb_references
from .local_cloud import LocalCloudCache
from .route_geometry import enabled as joint_enabled, joint_geometry, local_frame, route_camera_world, validate_route_review
from .reference_policy import crosses_scenes,validate_selection

def projection_timing_prompt(reference,timing,duration,offset=0):
    if abs(timing['output_duration']-duration)>1e-6 or abs(timing['projection_duration']-reference.duration)>1e-3:
        raise ValueError('Projection timing does not match the requested output/reference duration; replan the full timeline')
    return (f"\nRoute timing: the {reference.duration:g}s of [[{reference.artifact_id}]] covers the entire route and holds "
            f"over output seconds {offset:g}-{offset+duration:g}. Expand movement and holds by "
            f"{timing['output_seconds_per_projection_second']:.6g} times the reference duration.")


PHASE_TOOLS={
 'prepare':{'retrieve','inspect','read_context','localize_frames','connections','plan_route','project_view','locate_object','spatial_hints','edit_frame','prepare_wan'},
 'analyze':{'retrieve','inspect','read_context','localize_frames','project_view','locate_object','spatial_hints','edit_frame','register_frames','update_memory','set_character'},
}

CATALOG={
 'read_context':{'description':'Request a full context snapshot, or query the complete saved instance-mask index by track/object ID and/or original frame index. Paginated, no evidence discarded.','arguments':{}},
 'retrieve':{'description':'Search all registered frames, scene/transition descriptions and object evidence. Returns visual contact sheets plus existing camera, depth availability and direct-motion lower bounds; original RGB is also shown when edited views exist.','arguments':{'query':'string','scene_id':'optional string','limit':'integer <=24'}},
 'inspect':{'description':'Inspect full-resolution evidence images together with existing registered-frame spatial evidence; no separate localization is needed for an already localized frame.','arguments':{'artifact_ids':'list of SHA256'}},
 'localize_frames':{'description':'Localize an already registered reconstruction sample against nearby RGB-D if necessary; does not extract additional full-video frames.','arguments':{'frame_ids':'list of frame IDs'}},
 'connections':{'description':'Find observed scene connection path.','arguments':{'from_scene':'id','to_scene':'id'}},
 'plan_route':{'description':'Choose mandatory camera anchors separately from core evidence: projection_sources need not all be visited. Optionally add geometry_sources for complementary environment views used only in reconstruction. Jointly reconstruct both groups plus their temporal neighbors, then render the complete chosen route. Returns source poses/coverage for target and route review; reuse unchanged reconstruction inputs when simplifying camera detours.','arguments':RoutePlan.model_json_schema()},
 'project_view':{'description':'Render current route-local joint geometry at an observed source camera; before planning, latest-local preview is preliminary only.','arguments':{'frame_id':'id','scene_ids':'list','transition_ids':'list'}},
 'locate_object':{'description':'Backproject observed object pixels with cached RGB-D; returns estimated world endpoints and confidence, not ground truth.','arguments':{'frame_id':'id','pixels':'list of original-image XY coordinates'}},
 'spatial_hints':{'description':'Project an object center or endpoints into a target historical view for explicit edit instructions.','arguments':{'frame_id':'id','world_points':'list of XYZ'}},
 'edit_frame':{'description':'Edit an observed environment/anchor view or the character sheet; purpose=object_appearance instead illustrates one identified object on a clean background from accepted original RGB, with inferred occlusion completion. It is appearance-only and never replaces an environment or geometry frame. For hidden/drifted regions, cite clear historical RGB in evidence, attach relevant supports and map them into the target camera via spatial_constraints; separate static preservation from actual state changes. Projections are supports, holes are unknown; never synthesize unseen destinations. Returns a new immutable artifact with attachment/evidence mapping.','arguments':EditRequest.model_json_schema()},
 'cutout':{'description':'Crop evidenced object using a saved instance mask; flatten for Wan.','arguments':{'artifact_id':'SHA256','mask_artifact_id':'SHA256','box_xyxy':'pixel box','evidence':'list of Evidence'}},
 'prepare_wan':{'description':'Select references and validate duration/media budget; uploads but does not generate.','arguments':{'prompt':'string','references':'list of Reference','duration':'integer'}},
 'register_frames':{'description':'Set scene/view/roles/reason of observed decoded frames; retain existing geometry.','arguments':{'registrations':'list of {frame_id,scene_id,view_id,roles,reason,evidence}'}},
 'update_memory':{'description':'Stage observed scenes, transitions and object states. Does not commit.','arguments':{'scenes':'list of Scene','transitions':'list of Transition','objects':'list of DynamicState'}},
 'set_character':{'description':'Replace the single character sheet after evidenced edit.','arguments':{'artifact_id':'SHA256','evidence':'list of Evidence'}},
}
for _name,_model in INPUT_ARGUMENTS.items():
    CATALOG[_name]['arguments']=_model.model_json_schema()

class DomainTools:
    def __init__(self,cfg,store,world,cut_dir,phase):
        self.cfg=cfg;self.store=store;self.world=world;self.directory=Path(cut_dir);self.phase=phase
        self.visuals=[];self.route=None;self.prepared=None;self.edits={}
        self.requested_duration=None
        active=self.directory/'route_geometry_current.json'
        self.route_geometry=read_json(active) if phase=='prepare' and active.exists() else None
        self.local_clouds=LocalCloudCache(store.root/'_internal'/'projection_clouds')
        self._reserved_edit_directory=None
        self.progress_callback=None

    def reserve_edit_directory(self):
        self.directory.mkdir(parents=True,exist_ok=True)
        indices=[int(p.name[5:]) for p in self.directory.glob('edit_*') if p.name[5:].isdigit()]
        index=max(indices,default=-1)+1
        while True:
            directory=self.directory/f'edit_{index:03d}'
            try:directory.mkdir();return directory
            except FileExistsError:index+=1

    def parallel_copy(self,editing=False):
        # Only the scheduler's whitelisted operations use these snapshots.
        # The single local worker shares the dense-cloud cache; editors do not
        # use it. Neither worker may mutate the parent's candidate world.
        worker=copy.copy(self)
        worker.world=self.world.model_copy(deep=True)
        worker.edits=dict(self.edits);worker.visuals=[]
        worker._reserved_edit_directory=self.reserve_edit_directory() if editing else None
        return worker

    def merge_parallel(self,worker,call,result):
        if call.name=='edit_frame':
            target=call.arguments['target_artifact_id'];sha=result['artifact_id']
            if call.arguments['purpose']!='object_appearance':self.edits[target]=sha
            if call.arguments['purpose'] in ('environment','anchor'):
                for frame in self.world.frames.values():
                    if target in (frame.artifact_id,frame.edited_artifact_id):frame.edited_artifact_id=sha
        elif call.name=='plan_route':
            self.route=worker.route;self.route_geometry=worker.route_geometry
        self.visuals.extend(worker.visuals)

    def _projection_cloud(self,frame_ids):
        points,colors,report=self.local_clouds.get([self._geometry_frame(f).rgbd_path for f in frame_ids])
        report['source_frame_ids']=frame_ids
        self.store.event('projection_cloud',report)
        return points,colors
    def _geometry_frame(self,fid):
        if self.route_geometry and fid not in self.route_geometry['frames']:
            raise ValueError('Frame is outside current joint geometry; include its observed RGB in projection_sources, or geometry_sources for geometry-only coverage, and replan before spatial queries: '+fid)
        return local_frame(self.world,self.route_geometry,fid)

    def call(self,name,args,evidence):
        if name not in CATALOG:raise ValueError('Unknown tool: '+name)
        if name not in PHASE_TOOLS[self.phase]:raise ValueError('Tool not available in this phase')
        self.store.evidence(evidence)
        args=expand_arguments(name,args,self.world)
        result=getattr(self,name)(**args)
        self.store.event('tool',{'name':name,'arguments':args,'evidence':[e.model_dump() for e in evidence],'result':result})
        if self.progress_callback is not None:self.progress_callback(self,name,args,result)
        return result
    def _frame_evidence(self,frame_ids):
        from .frame_evidence import frame_evidence
        from .reference_policy import coverage_role_options
        result=frame_evidence(self.world,frame_ids,self.route_geometry,self.cfg['geometry'])
        for row in result['frames']:
            row['coverage_roles']=coverage_role_options(self.world,self.route,row['frame_id'])
        result['coverage_roles_route_pending']=self.route is None
        return result
    def reference_contract(self,continuation=None):
        from .reference_policy import selection_contract
        ids=([s.frame_id for s in self.route.projection_sources]+self.route.anchor_frame_ids) if self.route else []
        if self.world.current_frame_id:ids.append(self.world.current_frame_id)
        ids=list(dict.fromkeys(ids));refs=[];seen=set()
        if continuation:
            refs.append(Reference(artifact_id=continuation['artifact_id'],kind='continuation',
                                  media_type='reference_video',duration=continuation['duration'],reason='Available continuation'))
        for fid in ids:
            for aid in (self.world.frames[fid].artifact_id,self.world.frames[fid].edited_artifact_id):
                if aid and aid not in seen:
                    seen.add(aid);refs.append(Reference(artifact_id=aid,kind='environment',media_type='reference_image',
                                                       reason='Available core scene RGB; not automatically selected'))
        return selection_contract(self.world,self.route,ids,refs)
    def retrieve(self,query='',scene_id=None,limit=16):
        from .media import contact_sheet
        from .retrieval import FrameIndex
        index=FrameIndex(self.store.root/'retrieval.sqlite')
        index.sync(self.world)
        found=index.search(query,scene_id,limit);index.close()
        words=re.findall(r'\w+',query.lower());rank=[]
        for f in self.world.frames.values():
            if scene_id and f.scene_id!=scene_id:continue
            text=f.reason+' '+str(f.scene_id)+' '+str(f.view_id)
            if f.scene_id in self.world.scenes:text+=' '+self.world.scenes[f.scene_id].description
            score=(100-found.index(f.id) if f.id in found else 0)+sum(w in text.lower() for w in words)+.1*len(f.roles)
            rank.append((score,f))
        rank.sort(key=lambda x:x[0],reverse=True);frames=[f for _,f in rank[:min(limit,24)]]
        if frames:
            p=self.directory/f'retrieval_{len(list(self.directory.glob("retrieval*"))):03d}.jpg'
            contact_sheet([{'path':str(self.store.asset(f.edited_artifact_id or f.artifact_id)),'id':f.id} for f in frames],p)
            self.visuals.append(p)
            originals=[f for f in frames if f.edited_artifact_id and f.edited_artifact_id!=f.artifact_id]
            if originals:
                original_sheet=p.with_name(p.stem+'_original.jpg')
                contact_sheet([{'path':str(self.store.asset(f.artifact_id)),'id':f.id+' ORIGINAL'} for f in originals],original_sheet)
                self.visuals.append(original_sheet)
        return {'frames':[f.model_dump() for f in frames],
                'spatial_evidence':self._frame_evidence([f.id for f in frames])}
    def inspect(self,artifact_ids):
        if len(artifact_ids)>12:raise ValueError('Inspect at most 12 images per call')
        self.visuals.extend(self.store.asset(i) for i in artifact_ids)
        ids=[f.id for f in self.world.frames.values() if f.artifact_id in artifact_ids or f.edited_artifact_id in artifact_ids]
        return {'viewed':artifact_ids,'spatial_evidence':self._frame_evidence(ids)}
    def read_context(self,section='full',manifest_artifact_id=None,object_id=None,frame_index=None,offset=0,limit=100):
        if section=='full':return {'full_context_requested':True}
        if not manifest_artifact_id:raise ValueError('Provide instance_mask_manifest artifact ID from context')
        path=self.store.asset(manifest_artifact_id)
        if read_json(path.with_suffix(path.suffix+'.json')).get('kind')!='instance_mask_index':
            raise ValueError('Only saved instance-mask indices can be queried')
        rows=read_json(path)
        selected=[r for r in rows if (object_id is None or r['object']==object_id) and
                  (frame_index is None or r['frame_index']==frame_index)]
        end=offset+limit
        return {'total':len(selected),'rows':selected[offset:end],
                'next_offset':end if end<len(selected) else None,'manifest_artifact_id':manifest_artifact_id}

    def localize_frames(self,frame_ids):
        from .reconstruction import reconstruct_frames
        pending=[fid for fid in frame_ids if not self.world.frames[fid].pose]
        for fid in pending:
            f=self.world.frames[fid]
            candidates=[other for other in self.world.frames.values() if other.rgbd_path and other.cut_id==f.cut_id]
            if not candidates:raise ValueError('No localized frames in this cut')
            candidates.sort(key=lambda other:abs(other.index-f.index))
            out=self.directory/'localization'/fid
            reconstruct_frames(self.cfg,self.store,self.world,[fid],self.directory,out,[q.id for q in candidates[:3]])
        return {'frames':[self.world.frames[fid].model_dump() for fid in frame_ids],
                'spatial_evidence':self._frame_evidence(frame_ids)}
    def connections(self,from_scene,to_scene):
        scenes,edges=graph_route(self.world,from_scene,to_scene)
        first_passage=[tid for tid in edges if not self.world.transitions[tid].traversed]
        return {'scene_ids':scenes,'transition_ids':edges,
                'untraversed_transition_ids':first_passage,
                'recommended_mode':'explore' if first_passage else 'retrace'}
    def plan_route(self,**data):
        plan=RoutePlan.model_validate(data);self.store.evidence(plan.evidence)
        if plan.mode!='stay' and not plan.evidence:raise ValueError('Route requires visual evidence')
        if not plan.anchor_frame_ids:raise ValueError('Route needs a localized current-position anchor')
        if self.world.current_frame_id and plan.anchor_frame_ids[0]!=self.world.current_frame_id:
            raise ValueError('Route must begin at the actual current tail frame; localize it if necessary')
        validate_route_structure(self.world,plan)
        validate_route_connections(self.world,plan)
        budget=14.0
        if self.requested_duration is None:
            raise ValueError('Route planning requires the requested segment duration and a full timeline')
        validate_route_timeline(plan,self.requested_duration)
        continuation=video_backend.settings(self.cfg)['continuation_seconds'] if self.world.accepted_cut_ids else 0
        budget=min(budget,video_backend.settings(self.cfg)['max_input_video_seconds']-continuation,
                   video_backend.settings(self.cfg)['max_total_video_seconds']-self.requested_duration-2*continuation)
        if budget<1:raise ValueError('No video budget for a full-route projection after reserving the continuation prefix')
        validate_route_endpoint(self.world,plan,required=self.phase=='prepare')
        # Reconstruct first: speed checks and trajectory sampling must use the
        # cameras belonging to the very cloud we are about to render.
        route_world=self.world
        joint=self.phase=='prepare' and joint_enabled(self.cfg)
        if plan.geometry_sources and not joint:
            raise ValueError('geometry_sources requires joint route reconstruction during preparation')
        if joint:
            self.route_geometry=joint_geometry(self.cfg,self.store,self.world,plan,self.directory)
            frame_ids=list(self.route_geometry['frames'])
            route_world=route_camera_world(self.world,self.route_geometry,plan.anchor_frame_ids)
        else:frame_ids=latest_local_frames(self.world,plan.scene_ids,plan.transition_ids)
        poses,Ks,times,anchor_indices,timing=timed_route_trajectory(
            route_world,plan,self.cfg['geometry'],self.requested_duration,budget)
        points,colors=self._projection_cloud(frame_ids)
        # Entirely unseen space still renders an empty/partial projection along the planned path.
        first=self.world.frames[plan.anchor_frame_ids[0]]
        if not first.rgbd_path:raise ValueError('Initial anchor requires RGB-D')
        with np.load(first.rgbd_path) as d:shape=d['depth'].shape
        with Image.open(self.store.asset(first.artifact_id)) as im:source_image_size=im.size
        g=projection_settings(self.cfg,source_image_size)
        out=self.directory/'projection.mp4'
        fps=self.cfg['geometry']['render_fps']
        from .rendering import PointRenderer
        with PointRenderer(points,colors,self.cfg['geometry'].get('render_backend','auto'),self.cfg['geometry'].get('render_cuda_min_points',20000)) as renderer:
            coverage=project_video(points,colors,poses,Ks,out,g,shape,renderer=renderer,source_image_size=source_image_size)
            sha=self.store.put(out,'projection',[self.world.frames[f].artifact_id for f in frame_ids],{'plan':plan.model_dump(),'source_frame_ids':frame_ids,'timing':timing,'geometry_key':self.route_geometry['key'] if self.route_geometry else None})
            np.savez_compressed(self.directory/'trajectory.npz',c2w=poses,K=Ks,anchor_indices=anchor_indices,
                                output_times=times,projection_times=np.arange(len(poses))/fps)
            if joint:
                timing.update(anchor_pose_source='joint_frame_extrinsics_v1',anchor_frame_ids=plan.anchor_frame_ids,
                              trajectory_sha256=digest(self.directory/'trajectory.npz'))
            atomic_json(self.directory/'projection_timing.json',dict(timing,artifact_id=sha,geometry_key=self.route_geometry['key'] if self.route_geometry else None))
            self.route=plan
            atomic_json(self.directory/'route.json',plan.model_dump())
            previews=[]
            for k in sorted(set([0,len(poses)//2,len(poses)-1])):
                K=projection_intrinsics(Ks[k],shape,(g['render_width'],g['render_height']),source_image_size)
                im,_=renderer.render(poses[k],K,g['render_width'],g['render_height'],g['point_radius'])
                p=self.directory/f'projection_{k:04d}.png';Image.fromarray(im).save(p);aid=self.store.put(p,'projection_frame',[sha]);previews.append(aid);self.visuals.append(p)
            route_overview=None
            if self.route_geometry:
                from .media import contact_sheet
                indices=sorted(set(np.linspace(0,len(poses)-1,9,dtype=int).tolist()+list(anchor_indices)))
                rows=[]
                for k in indices:
                    K=projection_intrinsics(Ks[k],shape,(g['render_width'],g['render_height']),source_image_size)
                    rgb,_=renderer.render(poses[k],K,g['render_width'],g['render_height'],g['point_radius'])
                    path=self.directory/f'route_review_{k:04d}.png';Image.fromarray(rgb).save(path)
                    rows.append({'path':str(path),'id':f'output {times[k]:.2f}s'})
                sheet=contact_sheet(rows,self.directory/'route_overview.jpg')
                route_overview=self.store.put(sheet,'projection_overview',[sha],{'geometry_key':self.route_geometry['key']})
                self.visuals.append(sheet)
        from .media import probe
        return {'artifact_id':sha,'duration':probe(out)['duration'],'source_frame_ids':frame_ids,'coverage':coverage,
                'preview_artifact_ids':previews,'anchor_indices':anchor_indices,'timing':timing,
                'geometry_key':self.route_geometry['key'] if self.route_geometry else None,
                'reconstructed_sources':self.route_geometry['frames'] if self.route_geometry else {},
                'geometry_alignment':self.route_geometry['alignment'] if self.route_geometry else None,
                'requires_route_review':bool(self.route_geometry),'route_overview_artifact_id':route_overview}
    def project_view(self,frame_id,scene_ids,transition_ids=()):
        f=self._geometry_frame(frame_id)
        if not f.pose:
            self.localize_frames([frame_id]);f=self._geometry_frame(frame_id)
        ids=list(self.route_geometry['frames']) if self.route_geometry else latest_local_frames(self.world,scene_ids,transition_ids)
        points,colors=self._projection_cloud(ids)
        with np.load(f.rgbd_path) as d:shape=d['depth'].shape
        with Image.open(self.store.asset(f.artifact_id)) as im:width,height=im.size
        p=np.asarray(f.pose.c2w);K=projection_intrinsics(f.pose.intrinsics,shape,(width,height),(width,height))
        from .rendering import PointRenderer
        with PointRenderer(points,colors,self.cfg['geometry'].get('render_backend','auto'),self.cfg['geometry'].get('render_cuda_min_points',20000)) as renderer:
            rgb,depth=renderer.render(p,K,width,height,self.cfg['geometry']['point_radius'])
        path=self.directory/(frame_id+'_projection.png');Image.fromarray(rgb).save(path)
        sha=self.store.put(path,'projection_frame',[self.world.frames[i].artifact_id for i in ids],{'target_frame':frame_id})
        nearby=sorted(ids,key=lambda fid:np.linalg.norm(np.asarray(self._geometry_frame(fid).pose.c2w)[:3,3]-p[:3,3]))[:4]
        self.visuals.append(path)
        self.visuals.extend(self.store.asset(self.world.frames[i].artifact_id) for i in nearby)
        return {'artifact_id':sha,'coverage':float((depth>0).mean()),'neighbor_frame_ids':nearby,
                'neighbor_artifact_ids':[self.world.frames[i].artifact_id for i in nearby],
                'geometry_key':self.route_geometry['key'] if self.route_geometry else None,
                'preliminary_before_joint_route':self.phase=='prepare' and joint_enabled(self.cfg) and not self.route_geometry}
    def _pixel_transform(self,frame):
        im=Image.open(self.store.asset(frame.artifact_id));w,h=im.size;cw,ch=w,h
        if h/w<.5:cw=round(h/.5)
        elif h/w>2:ch=round(w*2)
        with np.load(frame.rgbd_path) as d:ph,pw=d['depth'].shape
        return np.array([cw/pw,ch/ph]),np.array([(w-cw)//2,(h-ch)//2])
    def locate_object(self,frame_id,pixels):
        f=self._geometry_frame(frame_id)
        if not f.pose:
            self.localize_frames([frame_id]);f=self._geometry_frame(frame_id)
        scale,offset=self._pixel_transform(f);uv=(np.asarray(pixels)-offset)/scale
        results=[]
        with np.load(f.rgbd_path) as d:
            for u,v in uv:
                x,y=int(round(u)),int(round(v));h,w=d['depth'].shape
                if not 0<=x<w or not 0<=y<h:raise ValueError('Point lies outside reconstructed crop')
                z=float(d['depth'][y,x]);confidence=float(d['confidence'][y,x])
                if not np.isfinite(z) or z<=0:raise ValueError('No depth at object point')
                cam=np.linalg.inv(d['K'])@np.array([u,v,1.])*z;world=d['c2w'][:3,:3]@cam+d['c2w'][:3,3]
                results.append({'world_point':world.tolist(),'depth_confidence':confidence,'source_artifact_id':f.artifact_id,'estimated':True,'valid_depth':bool(d['valid'][y,x]),'geometry_key':self.route_geometry['key'] if self.route_geometry else None})
        return {'points':results}
    def spatial_hints(self,frame_id,world_points):
        f=self._geometry_frame(frame_id)
        if not f.pose:raise ValueError('Frame has no localized pose')
        p=np.asarray(f.pose.c2w);K=np.asarray(f.pose.intrinsics);xyz=np.asarray(world_points)
        cam=(xyz-p[:3,3])@p[:3,:3];uv=cam@K.T
        if np.any(np.abs(uv[:,2])<1e-6):raise ValueError('Point lies on camera plane')
        uv=uv[:,:2]/uv[:,2:];scale,offset=self._pixel_transform(f)
        original=uv*scale+offset;im=Image.open(self.store.asset(f.artifact_id))
        return {'pixels':original.tolist(),'normalized_pixels':(original/np.array(im.size)).tolist(),
                'depth':cam[:,2].tolist(),'in_front':(cam[:,2]>0).tolist(),'coordinate_space':'original reference image pixels',
                'image_width':im.width,'image_height':im.height}
    def edit_frame(self,**data):
        request=EditRequest.model_validate(data)
        if request.object_ids and not request.spatial_constraints:raise ValueError('Object edits require explicit view-specific spatial constraints')
        source=None
        if request.purpose in ('environment','anchor'):
            source=observed_source(self.store,self.world,request.target_artifact_id,allow_pending=self.phase=='analyze')
        elif request.purpose=='object_appearance':
            if self.phase!='prepare':raise ValueError('Object appearance editing is only available during preparation')
            for aid in [request.target_artifact_id]+request.supporting_artifact_ids:
                original=observed_source(self.store,self.world,aid)
                if original['artifact_id']!=aid:raise ValueError('Object appearance inputs must be accepted ORIGINAL RGB')
            source=observed_source(self.store,self.world,request.target_artifact_id)
        elif request.target_artifact_id not in (self.world.character_artifact_id,self.edits.get(self.world.character_artifact_id)):
            raise ValueError('Character edits must target the single maintained character sheet')
        directory=self._reserved_edit_directory or self.reserve_edit_directory()
        sha=ImageEditor(self.cfg).edit(request,self.store,directory)
        if request.purpose!='object_appearance':self.edits[request.target_artifact_id]=sha
        if request.purpose in ('environment','anchor'):
            for frame in self.world.frames.values():
                if request.target_artifact_id in (frame.artifact_id,frame.edited_artifact_id):
                    frame.edited_artifact_id=sha
        self.visuals.append(self.store.asset(sha));return {'artifact_id':sha,'observed_source':source}
    def cutout(self,artifact_id,mask_artifact_id,box_xyxy,evidence):
        self.store.evidence(evidence);im=Image.open(self.store.asset(artifact_id)).convert('RGB');mask=Image.open(self.store.asset(mask_artifact_id)).convert('L')
        if mask.size!=im.size:mask=mask.resize(im.size,Image.Resampling.NEAREST)
        result=Image.composite(im,Image.new('RGB',im.size,'white'),mask).crop(tuple(box_xyxy));result.thumbnail((1024,1024))
        minimum=240
        canvas=Image.new('RGB',(max(minimum,result.width),max(minimum,result.height)),'white');canvas.paste(result,((canvas.width-result.width)//2,(canvas.height-result.height)//2))
        out=self.directory/f'cutout_{artifact_id[:10]}.png';canvas.save(out);sha=self.store.put(out,'cutout',[artifact_id,mask_artifact_id],{'evidence':evidence});self.visuals.append(out);return {'artifact_id':sha}
    def prepare_wan(self,prompt,references,duration=None,selection=None,route_review=None):
        if self.requested_duration is not None:
            if duration is not None and duration!=self.requested_duration:raise ValueError('Duration must equal the user-requested '+str(self.requested_duration)+' seconds')
            duration=self.requested_duration
        refs=[Reference.model_validate(r) for r in references];continuation=bool(self.world.accepted_cut_ids)
        cross=crosses_scenes(self.route)
        if len(refs)>video_backend.settings(self.cfg)['reference_budget']:
            raise ValueError('Select final references within budget and record omitted candidates in selection')
        refs=select_references(refs,video_backend.settings(self.cfg)['reference_budget'],continuation,cross)
        timing_contract=continuation_timing(duration or video_backend.settings(self.cfg)['duration'],refs)
        video_backend.validate_references(refs,self.cfg,timing_contract['output_seconds'],continuation=continuation,cross_scene=cross)
        provenance=validate_rgb_references(self.store,self.world,refs)
        selection_audit=validate_selection(self.store,self.world,refs,self.route,selection,video_backend.settings(self.cfg)['reference_budget'],provenance)
        from .voices import validate_voice_references
        validate_voice_references(self.store,refs,video_backend.settings(self.cfg)['audio'],
                                  selection_audit['selection']['speaking_characters'])
        if not prompt.startswith('Generate single shot.'):raise ValueError('Prompt must begin Generate single shot.')
        for r in refs:self.store.evidence(r.evidence)
        character=next(r for r in refs if r.kind=='character')
        permitted={self.world.character_artifact_id,self.edits.get(self.world.character_artifact_id)}
        if character.artifact_id not in permitted:raise ValueError('Character reference must be the single maintained character sheet')
        for ref in refs:
            if ref.kind!='projection':continue
            asset=self.store.asset(ref.artifact_id)
            timing=read_json(asset.with_suffix(asset.suffix+'.json')).get('metadata',{}).get('timing')
            local=self.directory/'projection_timing.json'
            if local.exists():
                recorded=read_json(local)
                if recorded.get('artifact_id')==ref.artifact_id:timing=recorded
            if timing:
                prompt+=projection_timing_prompt(ref,timing,duration or video_backend.settings(self.cfg)['duration'],timing_contract['overlap_seconds'])
        review=validate_route_review(self.cfg,self.directory,refs,route_review,world=self.world,provenance=provenance)
        prompt,reference_mapping=video_backend.resolve_tokens(prompt,refs,self.cfg)
        client=WanClient(self.cfg)
        payload=client.prepare(prompt,refs,self.store,duration)
        atomic_json(self.directory/'continuation_timing.json',timing_contract)
        if review:atomic_json(self.directory/'route_review.json',review)
        atomic_json(self.directory/'reference_provenance.json',provenance)
        atomic_json(self.directory/'reference_selection.json',selection_audit)
        atomic_json(self.directory/'prepared.json',payload);atomic_json(self.directory/'references.json',[r.model_dump() for r in refs]);self.prepared=payload
        return {'prepared':True,'timing':timing_contract,'reference_mapping':reference_mapping,'reference_order':[{'kind':r.kind,'artifact_id':r.artifact_id,'media_type':r.media_type} for r in refs]}
    def _check_observation(self,frame_ids=(),evidence=()):
        allowed=getattr(self,'observation_frame_ids',None)
        if allowed is None:return
        cut_id=self.observation_cut_id
        excluded={fid for fid,f in self.world.frames.items() if f.cut_id==cut_id and fid not in allowed}
        if set(frame_ids)&excluded:
            raise ValueError('Discarded continuation-prefix frames are reconstruction-only, not new story observations')
        allowed_hashes={self.world.frames[fid].artifact_id for fid in allowed}
        excluded_hashes={self.world.frames[fid].artifact_id for fid in excluded}-allowed_hashes
        for e in evidence:
            sha=e.artifact_id if hasattr(e,'artifact_id') else e['artifact_id']
            if sha in excluded_hashes:
                raise ValueError('Discarded continuation-prefix evidence cannot establish a new state')

    def register_frames(self,registrations):
        registrations=ARGUMENTS['register_frames'].model_validate({'registrations':registrations}).model_dump()['registrations']
        # Check the whole batch before assigning fields. A later invalid source
        # or interval must not leave the earlier registrations partly applied.
        for r in registrations:
            self._check_observation([r['frame_id']]+([r['end_frame_id']] if r.get('end_frame_id') else []),r['evidence'])
            f=self.world.frames[r['frame_id']];self.store.evidence(r['evidence'])
            if r.get('end_frame_id'):
                end=self.world.frames[r['end_frame_id']]
                if end.cut_id!=f.cut_id or end.index<f.index:raise ValueError('Invalid scene interval')
        for r in registrations:
            f=self.world.frames[r['frame_id']]
            for key in ['scene_id','view_id','roles','reason']:setattr(f,key,r[key])
            f.evidence=[Evidence.model_validate(e) for e in r['evidence']]
            if r.get('end_frame_id'):
                end=self.world.frames[r['end_frame_id']]
                for other in self.world.frames.values():
                    if other.cut_id==f.cut_id and f.index<=other.index<=end.index:other.scene_id=f.scene_id
        return {'registered':len(registrations)}
    def update_memory(self,scenes=(),transitions=(),objects=()):
        # Build a candidate batch first; invalid later records cannot increment
        # earlier object versions or overwrite already-staged scene descriptions.
        staged_scenes=dict(self.world.scenes);staged_transitions=dict(self.world.transitions);staged_objects=dict(self.world.objects)
        for raw in scenes:
            s=Scene.model_validate(raw).model_copy(deep=True)
            self._check_observation(s.frame_ids)
            for fid in s.frame_ids:
                if fid not in self.world.frames:raise ValueError('Unknown frame')
            previous=staged_scenes.get(s.id)
            if previous:
                s.frame_ids=list(dict.fromkeys(previous.frame_ids+s.frame_ids))
                s.visit_cut_ids=list(dict.fromkeys(previous.visit_cut_ids+s.visit_cut_ids))
            staged_scenes[s.id]=s
        for raw in transitions:
            t=Transition.model_validate(raw).model_copy(deep=True);self.store.evidence(t.evidence)
            self._check_observation(t.frame_ids,t.evidence)
            for fid in t.frame_ids:
                if fid not in self.world.frames:raise ValueError('Unknown transition frame')
            previous=staged_transitions.get(t.id)
            if previous:t.frame_ids=list(dict.fromkeys(previous.frame_ids+t.frame_ids))
            staged_transitions[t.id]=t
        for raw in objects:
            o=DynamicState.model_validate(raw).model_copy(deep=True);self.store.evidence(o.evidence)
            self._check_observation([o.last_visible_frame_id],o.evidence)
            if o.last_visible_frame_id not in self.world.frames:raise ValueError('Unknown last-visible frame')
            previous=staged_objects.get(o.object_id)
            if previous:o.state_version=previous.state_version+1
            staged_objects[o.object_id]=o
        self.world.scenes.update(staged_scenes);self.world.transitions.update(staged_transitions);self.world.objects.update(staged_objects)
        return {'scenes':len(scenes),'transitions':len(transitions),'objects':len(objects)}
    def set_character(self,artifact_id,evidence):
        self._check_observation(evidence=evidence)
        self.store.asset(artifact_id);self.store.evidence(evidence)
        if not evidence:raise ValueError('Character changes need evidence')
        self.world.character_artifact_id=artifact_id;self.world.character_evidence=[Evidence.model_validate(e) for e in evidence]
        return {'character_artifact_id':artifact_id}
