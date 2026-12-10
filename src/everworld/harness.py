"""One cut at a time: explicit stage state, bounded agent loop, review-gated commit."""
import json,sys,subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .config import resolve
from . import video_backend
from .store import Store,atomic_json,read_json,safe_id,digest
from .types import World,FrameRecord,Decision,Feedback,RepairPlan
from .brain import Codex, reasoning_session
from .tools import DomainTools,CATALOG,PHASE_TOOLS
from .media import extract_frames,contact_sheet,tail,probe
from .reconstruction import worker,reconstruct_frames,export_world,VGGTSession
from .wan import WanClient
from .stitch import stitch
from .review import make_overview,publish_review,publish_preparation
from .sampling import sample_video
from .scheduling import execute_calls
from .cleanup import cleanup_completed_attempt
from .tail_trim import process_tail_trim

STAGES=['retrieve','route','edit','prepare_wan','generate','trim_tail','stitch','analyze']

class Harness:
    def __init__(self,cfg,case):
        self.cfg=cfg;self.store=Store(resolve(cfg,cfg['runtime']['run_root'])/safe_id(case))
    def initialize(self,character,script=None,character_override=None):
        from .planner import discover_inputs,attach_script
        image,screenplay=discover_inputs(character,character_override,script)
        from .voices import discover_voices, attach_voices
        voices=discover_voices(character)
        world=self.store.initialize(image)
        attach_voices(self.store,voices)
        if screenplay:attach_script(self.store,screenplay)
        return world
    def plan_story(self):
        from .planner import plan_story
        return plan_story(self)
    def _await_review(self,cut,state):
        attempt=cut/f'attempt_{state["attempt"]:03d}'
        make_overview(attempt)
        state.update(stage='review',status='awaiting_review',workflow_version=2)
        atomic_json(cut/'state.json',state);publish_review(self.store,state)
        cleanup_completed_attempt(self.cfg,self.store,attempt)
        return state
    def organize(self):
        states=[]
        for path in self.store.cut_states():
            state=read_json(path);publish_review(self.store,state);states.append(state)
        return states
    def _approval(self,attempt,state):
        path=attempt/'video_approval.json'
        if not path.exists():raise ValueError('Video must be approved before analysis')
        approval=read_json(path)
        if not approval.get('accepted') or approval.get('attempt')!=state['attempt']:
            raise ValueError('Approval does not cover this attempt')
        for name,sha in approval['videos'].items():
            if not (attempt/name).is_file() or digest(attempt/name)!=sha:
                raise ValueError('Reviewed video changed; a new review is required')
        if 'generated.mp4' not in approval['videos']:raise ValueError('Approval lacks generated video')
        return approval
    def _brain_loop(self,tools,instruction,context,images):
        common=video_backend.instructions(self.cfg,'brain.txt')
        skill=video_backend.instructions(self.cfg,'prepare.txt' if tools.phase=='prepare' else 'analyze.txt')
        from contextlib import ExitStack
        from .recovery import BrainRecovery, RoundBudget, BrainPaused
        recovery=BrainRecovery(self.cfg['brain'].get('max_recovery_rounds',6))
        budget=RoundBudget(self.cfg['brain'])
        history=[];start_round=0
        checkpoint=tools.directory/f'brain_{tools.phase}_checkpoint.json'
        identity={'instruction':instruction,'world_version':context['world_version'],'duration':context.get('duration')}
        if 'retained_interval' in context:identity['retained_interval']=context['retained_interval']
        if checkpoint and checkpoint.exists():
            saved=read_json(checkpoint)
            if saved['identity']!=identity:raise ValueError('Preparation checkpoint belongs to different instructions/world')
            tools.world=World.model_validate(saved['world']);history=saved['history'];start_round=saved['next_round']
            tools.edits=saved['edits'];tools.prepared=saved['prepared']
            if saved['route']:
                from .types import RoutePlan
                tools.route=RoutePlan.model_validate(saved['route'])
            images=[Path(p) for p in saved['images']]
            recovery=BrainRecovery(recovery.budget,saved.get('recovery'))
            budget=RoundBudget(self.cfg['brain'],saved.get('round_budget'))
            if saved.get('done'):return saved['result']
        def checkpoint_state(next_round,done,result):
            if checkpoint:
                atomic_json(checkpoint,{'identity':identity,'world':tools.world.model_dump(),'history':history,
                    'next_round':next_round,'images':[str(p) for p in images],'edits':tools.edits,'prepared':tools.prepared,
                    'route':tools.route.model_dump() if tools.route else None,
                    'done':done,'result':result,'recovery':recovery.snapshot(),
                    'round_budget':budget.snapshot()})

        def finish_prepared(next_round):
            # Only a successful terminal domain operation can complete this phase.
            if tools.phase!='prepare' or tools.prepared is None or recovery.feedback or not history:
                return False
            last=history[-1]
            if last['call']['name']!='prepare_wan' or last['result'].get('prepared') is not True:
                return False
            from .preparation import validate_preparation
            validate_preparation(self.cfg,self.store,tools.directory,tools.prepared)
            checkpoint_state(next_round,True,{'prepared':True})
            return True

        if finish_prepared(start_round):return {'prepared':True}
        if recovery.used>recovery.budget:raise BrainPaused(recovery.exhausted_message())
        with ExitStack() as sessions:
            brain=sessions.enter_context(reasoning_session(self.cfg,codex_factory=Codex))
            i=start_round
            # Each failed reasoning/tool round can earn one bounded replacement
            # round. Durable counters prevent resume from resetting the budget.
            while budget.allow(i,min(recovery.used,recovery.budget)):
                checkpoint_state(i,False,{})
                if tools.phase=='prepare' and hasattr(tools,'reference_contract'):
                    context['reference_selection_contract']=tools.reference_contract(context.get('continuation'))
                prompt=common+'\n'+skill+'\nUSER INSTRUCTION:\n'+instruction+'\nCONTEXT:\n'+json.dumps(context,ensure_ascii=False)+\
                       '\nAVAILABLE TOOLS:\n'+json.dumps({k:{'description':v['description']} for k,v in CATALOG.items() if k in PHASE_TOOLS[tools.phase]},ensure_ascii=False)+'\nTOOL HISTORY:\n'+json.dumps(history,ensure_ascii=False)
                if recovery.feedback:prompt+='\nVALIDATION FEEDBACK:\n'+json.dumps(recovery.feedback,ensure_ascii=False)
                decision=None;failures=[]
                for retry in range(2):
                    try:
                        brain.allowed_tools=PHASE_TOOLS[tools.phase]
                        decision=brain.decision(prompt,images,tools.directory/f'brain_{tools.phase}_{i:03d}')
                        break
                    except ValueError as exc:
                        # Invalid decision JSON/schema is a reasoning failure,
                        # not a reason to rerun already completed domain tools.
                        failures=[{'kind':'decision_format','error':str(exc)}]
                        break
                    except TimeoutError:
                        self.store.event('brain_timeout',{'phase':tools.phase,'round':i,'retry':retry})
                        if retry:raise
                        sessions.close();brain=sessions.enter_context(reasoning_session(self.cfg,codex_factory=Codex))
                result={};round_calls=[]
                if decision is not None:
                    self.store.event('brain_decision',decision.model_dump())
                    if decision.calls:images=[]
                    for call,result in execute_calls(tools,decision.calls,self.cfg):
                        round_calls.append((call,result))
                        if 'error' in result:
                            failure={'kind':'tool','call':call.model_dump(),'error':result['error']}
                            if 'repair' in result:failure['repair']=result['repair']
                            failures.append(failure)
                        history.append({'call':call.model_dump(),'result':result})
                        if result.get('full_context_requested'):brain.force_full_context=True
                    if tools.visuals:images=tools.visuals[:12]
                    tools.visuals=[]
                    result=decision.result
                    if not failures:
                        if decision.done and tools.phase=='prepare' and tools.prepared is None:
                            failures=[{'kind':'incomplete','error':'Brain finished without prepared Wan request; call prepare_wan successfully before finishing.'}]
                        elif not decision.calls and not decision.done:
                            failures=[{'kind':'no_action','error':str(decision.result.get('required_action',decision.rationale))}]
                allowed=True
                if failures:
                    allowed=recovery.record(failures)
                    self.store.event('brain_recovery',{'phase':tools.phase,'round':i,**recovery.feedback})
                else:recovery.feedback=None
                if not failures:budget.observe(i,round_calls)
                done=decision is not None and decision.done and not failures
                checkpoint_state(i+1,done,result)
                if not allowed:raise BrainPaused(recovery.exhausted_message())
                if finish_prepared(i+1):return {'prepared':True}
                if done:return result
                i+=1
        raise BrainPaused(f'Brain {tools.phase} paused after {i} rounds: no recent new progress or '
                          f'total limit {budget.cap} reached. Checkpoint and completed tools are saved; '
                          'inspect the decision logs before continuing with a revised round budget.')
    def _context(self,world):
        # Keep long-horizon state compact. All frames remain retrievable by explicit tools.
        workflow=self.store.root/'_internal/workflow.json'
        review_mode=read_json(workflow)['mode'] if workflow.exists() else 'manual'
        return {'review_mode':review_mode,'world_version':world.version,'character_artifact_id':world.character_artifact_id,'current_frame_id':world.current_frame_id,
            'scenes':{k:v.model_dump() for k,v in world.scenes.items()},'transitions':{k:v.model_dump() for k,v in world.transitions.items()},
            'objects':{k:v.model_dump() for k,v in world.objects.items()},'accepted_cut_ids':world.accepted_cut_ids}
    def next_cut(self,instruction=None,cut_id=None,duration=None,*,planner_task=None):
        for path in self.store.cut_states():
            if read_json(path)['status']!='accepted':
                raise ValueError('Finish reviewing/processing the existing cut before starting the next one')
        if instruction is None:
            if duration is not None:raise ValueError('Planner supplies duration; use --instruction for a manual override')
            planned=self.plan_story()
            if planned['plan']['status']!='ready':return planned
            task=planned['plan']['remaining_segments'][0]
            instruction=task['instruction'];duration=task['duration']
            planner_task={'plan_id':planned['plan_id'],'script_artifact_id':planned['script_artifact_id'],
                          'world_version':planned['world_version'],'segment':task}
        if not instruction.strip():raise ValueError('Instruction must not be empty')
        world=self.store.world();cut_id=cut_id or f'cut_{len(world.accepted_cut_ids)+1:04d}'
        if planner_task and planner_task['world_version']!=world.version:raise ValueError('World changed during planning; replan before execution')
        cut=self.store.cut(cut_id)
        if (cut/'state.json').exists():raise ValueError('Cut exists; use resume or revise instead of creating a duplicate paid request')
        previous=[int(p.name[8:]) for p in cut.glob('attempt_*') if p.is_dir() and p.name[8:].isdigit()]
        if previous and not (cut/'superseded.json').exists():
            raise ValueError('Existing attempts without active state; recover the state before creating another paid request')
        # Explicit archival rewind retains old attempt paths and media. A newly
        # authorized next_cut must allocate a fresh attempt, never overwrite them.
        number=max(previous,default=-1)+1
        attempt=cut/f'attempt_{number:03d}';attempt.mkdir()
        video_backend.pin_attempt(self.cfg,attempt,new=True)
        state={'cut_id':cut_id,'instruction':instruction,'base_world_version':world.version,'attempt':number,'stage':'prepare','status':'running',
               'duration':duration or video_backend.settings(self.cfg)['duration'],'workflow_version':2,
               'tail_trim_enabled':self.cfg.get('tail_trim',{}).get('enabled',True)}
        if planner_task:
            state['planner_task']=planner_task
            atomic_json(attempt/'planner_task.json',planner_task)
        atomic_json(cut/'state.json',state);atomic_json(attempt/'base_world.json',world.model_dump())
        publish_review(self.store,state)
        self._prepare(cut,state,world)
        return self.resume(cut_id)
    def _prepare(self,cut,state,world):
        attempt=cut/f'attempt_{state["attempt"]:03d}';context=self._context(world);context['duration']=state['duration']
        if state.get('planner_task'):context['story_task']=state['planner_task']
        publish_review(self.store,state)
        from .voices import available_voices
        context['available_voices']=available_voices(self.store,video_backend.settings(self.cfg)['audio'])
        context['reference_budget']=video_backend.settings(self.cfg)['reference_budget']
        context['video_provider']=video_backend.provider(self.cfg)
        context['video_settings']={k:video_backend.settings(self.cfg)[k] for k in ('resolution','ratio','audio')}
        # Expose accepted instance-mask indices without choosing an object or
        # reference for the brain. Rejected/unreviewed attempts are not evidence.
        context['instance_mask_catalog']=[]
        for cut_id in world.accepted_cut_ids:
            source_cut=self.store.cut(cut_id)
            source_state=read_json(source_cut/'state.json')
            if source_state['status']!='accepted':continue
            manifest=source_cut/f'attempt_{source_state["attempt"]:03d}'/'instance_masks.json'
            if manifest.is_file():
                context['instance_mask_catalog'].append({'cut_id':cut_id,
                    'manifest_artifact_id':self.store.put(manifest,'instance_mask_index')})
        context['joint_route_reconstruction']=self.cfg.get('geometry',{}).get('joint_route_reconstruction',False)
        context['reconstruction_frame_budget']=(self.cfg['geometry']['projection_max_frames']
            if context['joint_route_reconstruction'] else self.cfg['vggt']['max_frames'])
        images=[self.store.asset(world.character_artifact_id)]
        repair_path=attempt/'repair_context.json'
        if repair_path.exists():
            repair=read_json(repair_path);context['repair']=repair
            previous=Path(repair['previous_attempt'])
            for name in ['route.json','references.json']:
                if (previous/name).exists():context['previous_'+name]=read_json(previous/name)
        if world.current_frame_id:images.append(self.store.asset(world.frames[world.current_frame_id].artifact_id))
        if world.accepted_cut_ids:
            prior=self.store.cut(world.accepted_cut_ids[-1]);ps=read_json(prior/'state.json')
            source=prior/f'attempt_{ps["attempt"]:03d}'/'generated.mp4'
            video=video_backend.continuation(self.cfg,source,attempt/'continuation.mp4')
            sha=self.store.put(video,'continuation',metadata={'source_cut':world.accepted_cut_ids[-1]})
            context['continuation']={'artifact_id':sha,'duration':probe(video)['duration']}
        tools=DomainTools(self.cfg,self.store,world,attempt,'prepare')
        tools.requested_duration=state['duration']
        tools.progress_callback=lambda worker,name,args,result:publish_preparation(self.store,state,worker,name,args,result)
        publish_review(self.store,state)
        self._brain_loop(tools,state['instruction'],context,images)
        # Keep localized cameras and derived reference versions in the candidate only.
        atomic_json(attempt/'prepared_world.json',tools.world.model_dump())
        state['stage']='generate';atomic_json(cut/'state.json',state)
        publish_review(self.store,state)
    def resume(self,cut_id):
        cut=self.store.cut(cut_id);state=read_json(cut/'state.json');attempt=cut/f'attempt_{state["attempt"]:03d}'
        if state['status'] in ('accepted','awaiting_review'):
            publish_review(self.store,state)
            return state
        if state['status']=='rejected':raise ValueError('Cut was rejected; use revise')
        video_backend.pin_attempt(self.cfg,attempt)
        world_path=attempt/'prepared_world.json'
        world=World.model_validate(read_json(world_path if world_path.exists() else attempt/'base_world.json'))
        if state['stage']=='prepare':self._prepare(cut,state,world)
        if state['stage']=='generate':
            # Recheck saved preparation too: old checkpoints must not bypass the
            # observed-only rule on a NEW paid submission. Existing/uncertain
            # requests remain the responsibility of Wan's task-id resume guard.
            prefix=video_backend.provider(self.cfg)
            if not (attempt/(prefix+'_job.json')).exists() and not (attempt/(prefix+'_request.json')).exists():
                from .revision import recover_route_review
                recover_route_review(self,attempt)
                from .preparation import validate_preparation
                validate_preparation(self.cfg,self.store,attempt)
            client=WanClient(self.cfg)
            generated=client.generate(read_json(attempt/'prepared.json'),attempt)
            self.store.put(generated,'generated_video',metadata={'cut_id':cut_id,'attempt':state['attempt']})
            # Older saved attempts without this flag retain their original workflow.
            state['stage']='trim_tail' if state.get('tail_trim_enabled',False) else 'stitch'
            atomic_json(cut/'state.json',state)
            publish_review(self.store,state)
        if state['stage']=='trim_tail':
            report=process_tail_trim(self,state)
            original=self.store.put(attempt/'generated_original.mp4','provider_original',
                                    metadata={'cut_id':cut_id,'attempt':state['attempt']})
            self.store.put(attempt/'generated.mp4','retained_generated_video',[original],
                           {'cut_id':cut_id,'attempt':state['attempt'],'tail_trim':report})
            self.store.event('tail_trim',{'cut_id':cut_id,'attempt':state['attempt'],**report})
            state['stage']='stitch';atomic_json(cut/'state.json',state)
            publish_review(self.store,state)
        if state['stage']=='stitch':
            if world.accepted_cut_ids:
                previous=[]
                for accepted_id in world.accepted_cut_ids:
                    prev=self.store.cut(accepted_id);ps=read_json(prev/'state.json')
                    if ps['status']!='accepted':raise ValueError('Assembly history must be accepted')
                    previous.append(prev/f'attempt_{ps["attempt"]:03d}'/'generated.mp4')
                # Accepted ingestion already provides dynamic masks; do not run SAM for stitching.
                tails=[f for f in world.frames.values() if f.cut_id==world.accepted_cut_ids[-1]]
                tail_frame=max(tails,key=lambda f:f.index) if tails else None
                mask=self.store.asset(tail_frame.mask_artifact_id) if tail_frame and tail_frame.mask_artifact_id else None
                stitch(previous,attempt/'generated.mp4',attempt/'stitched.mp4',self.cfg['stitch'],
                       cache_directory=self.store.root/'_internal/stitch_segments',subject_mask=mask,
                       subject_frame_index=tail_frame.index if tail_frame else None)
            return self._await_review(cut,state)
        if state['stage']=='review':return self._await_review(cut,state)
        if state['stage']=='analyze':
            approval=self._approval(attempt,state)
            if self.store.world().version!=approval['base_world_version']:
                raise ValueError('World changed since review; cannot analyze against a stale base')
            state['status']='processing';atomic_json(cut/'state.json',state)
            world=self.analyze(cut_id,attempt/'generated.mp4',attempt,world,state['instruction'])
            atomic_json(attempt/'candidate_world.json',world.model_dump());state['stage']='commit'
            atomic_json(cut/'state.json',state)
        if state['stage']=='commit':
            self._approval(attempt,state)
            candidate=World.model_validate(read_json(attempt/'candidate_world.json'));current=self.store.world()
            # Recover safely if a crash occurred after commit but before state.json was saved.
            if cut_id not in current.accepted_cut_ids:self.store.commit(cut_id,candidate)
            elif current.version!=candidate.version+1 or current.accepted_cut_ids[-1]!=cut_id:
                raise ValueError('World changed while finalizing this cut')
            state.update(stage='complete',status='accepted',committed_world_version=candidate.version+1);atomic_json(cut/'state.json',state)
            publish_review(self.store,state)
            cleanup_completed_attempt(self.cfg,self.store,attempt)
        return state
    def analyze(self,cut_id,video,attempt,world,instruction):
        attempt=Path(attempt)
        from .retained import retained_interval
        interval=retained_interval(attempt,video)
        sample_root,rows,sampling=sample_video(video,attempt,self.cfg['geometry']['sample_fps'])
        frame_dir=sample_root/'frames'
        for row in rows:
            fid=f'{cut_id}_f{row["index"]:08d}';sha=self.store.put(row['path'],'frame',metadata={'cut_id':cut_id,'index':row['index'],'timestamp':row['timestamp']})
            world.frames[fid]=FrameRecord(id=fid,artifact_id=sha,cut_id=cut_id,index=row['index'],timestamp=row['timestamp']);row['id']=fid
        sampled=rows
        sheets=[]
        for i in range(0,len(sampled),16):
            p=attempt/f'contact_{i//16:03d}.jpg';contact_sheet(sampled[i:i+16],p);sheets.append(p)
        from .segmentation import ingest
        prompts,masks,instance_masks=ingest(self,rows,sample_root,attempt,world,instruction,sheets,
            codex=lambda cfg: reasoning_session(cfg,codex_factory=Codex),worker=worker,session_type=VGGTSession,reconstruct=reconstruct_frames)
        # Full originals remain reconstruction evidence. Semantic analysis sees
        # only the actual retained story, without changing source frame numbers.
        sampled=[r for r in rows if r['index']>=interval['start_frame']]
        if not sampled:raise ValueError('No retained samples for story analysis')
        sheets=[]
        for i in range(0,len(sampled),16):
            p=attempt/f'retained_contact_{i//16:03d}.jpg';contact_sheet(sampled[i:i+16],p);sheets.append(p)
        # Show the brain segmentation and depth evidence, not only raw RGB.
        overlay_rows=[];depth_rows=[]
        for row in sampled:
            f=world.frames[row['id']];raw=cv2.imread(row['path']);mask=cv2.imread(str(self.store.asset(f.mask_artifact_id)),0)>0
            overlay=raw.copy();overlay[mask]=(overlay[mask]*.4+np.array([0,0,255])*.6).astype('uint8')
            op=attempt/(f.id+'_mask.jpg');cv2.imwrite(str(op),overlay);overlay_rows.append({'path':str(op),'id':f.id})
            with np.load(f.rgbd_path) as rgbd:
                depth=rgbd['depth'];valid=rgbd['valid'];values=depth[valid]
                if len(values):
                    lo,hi=np.percentile(values,[2,98]);shade=np.clip((depth-lo)/max(hi-lo,1e-6)*255,0,255).astype('uint8')
                    preview=cv2.applyColorMap(shade,cv2.COLORMAP_TURBO);preview[~valid]=0
                    dp=attempt/(f.id+'_depth.jpg');cv2.imwrite(str(dp),preview);depth_rows.append({'path':str(dp),'id':f.id})
        for label,data in [('mask',overlay_rows),('depth',depth_rows)]:
            if data:
                p=attempt/(label+'_contact.jpg');contact_sheet(data[:16],p);sheets.append(p)
        tools=DomainTools(self.cfg,self.store,world,attempt,'analyze');context=self._context(world)
        tools.observation_frame_ids={r['id'] for r in sampled}
        tools.observation_cut_id=cut_id
        analysis_state_path=self.store.cut(cut_id)/'state.json'
        analysis_state=read_json(analysis_state_path) if analysis_state_path.exists() else {}
        if analysis_state.get('planner_task'):
            context['story_task']=analysis_state['planner_task']
            context['story_task_observation_rule']='These are requested outcomes, not observations. Register only what the accepted footage actually shows, including missing/changed setups; never infer success from the instruction.'
        context['ingestion_review']={k:analysis_state.get(k) for k in ('review_source','visual_passed')}
        context['sampling']={'sample_fps':sampling['sample_fps'],'frame_count':len(sampled),
            'source_fps':sampling['source_fps'],'includes_tail':True,
            'scope':'Only these reconstruction samples are segmented and available for visual-memory registration. Last-visible means latest visible sampled frame.'}
        context['retained_interval']=interval
        context['frames']=[{'id':f.id,'artifact_id':f.artifact_id,'index':f.index,'timestamp':f.timestamp,'localized':f.pose is not None,'mask_artifact_id':f.mask_artifact_id}
            for f in world.frames.values() if f.id in tools.observation_frame_ids]
        atomic_json(attempt/'instance_masks.json',instance_masks)
        context['instance_mask_manifest']=self.store.put(attempt/'instance_masks.json','instance_mask_index')
        sampled_indices={r['index'] for r in sampled}
        if self.cfg.get('runtime',{}).get('compact_instance_mask_context',True):
            tracks={}
            for m in instance_masks:
                if m['frame_index'] not in sampled_indices:continue
                track=tracks.setdefault(m['object'],{'count':0,'first_frame':m['frame_index'],'last_frame':m['frame_index']})
                track['count']+=1;track['first_frame']=min(track['first_frame'],m['frame_index']);track['last_frame']=max(track['last_frame'],m['frame_index'])
            context['instance_mask_tracks']=tracks
            context['instance_mask_lookup']='Complete evidence retained in instance_mask_manifest. Use read_context(section="instance_masks", manifest_artifact_id=..., object_id=..., frame_index=..., offset=...) for any original mask hash/frame. Track names are SAM IDs, not semantic identity. last_detected_per_track is below.'
        else:context['instance_masks']=[m for m in instance_masks if m['frame_index'] in sampled_indices]
        context['segmentation_prompts']=prompts
        context['segmentation_manifest']=self.store.put(masks/'manifest.json','segmentation_manifest',[world.frames[r['id']].artifact_id for r in sampled])
        summaries={}
        for m in instance_masks:
            key=m['object'];f=world.frames.get(f'{cut_id}_f{m["frame_index"]:08d}')
            if f and f.id in tools.observation_frame_ids and (key not in summaries or m['frame_index']>summaries[key]['frame_index']):
                summaries[key]={'frame_index':m['frame_index'],'frame_id':f.id,'artifact_id':f.artifact_id,'mask_artifact_id':m['artifact_id']}
        context['last_detected_per_track']=summaries
        context['cut_id']=cut_id
        context['registration_instruction']='Use ASCII scene/view IDs. Use end_frame_id for explicit scene intervals. Otherwise unlabeled frames inherit the nearest scene label as a fallback. Preserve all relevant scene transitions.'
        context['visual_legend']='Raw contact sheets; mask_contact shows dynamic exclusions in red; depth_contact shows valid reconstructed depth, black means excluded/unknown.'
        self._brain_loop(tools,instruction,context,sheets+[self.store.asset(world.character_artifact_id)])
        world=tools.world
        # Registered scene associations are applied to all frames by nearest labeled interval.
        current=[f for f in world.frames.values() if f.cut_id==cut_id];labeled=[f for f in current if f.scene_id]
        if not labeled:raise ValueError('Analysis did not assign any scene')
        for f in current:
            if not f.scene_id:f.scene_id=min(labeled,key=lambda other:abs(other.index-f.index)).scene_id
            if f.scene_id not in world.scenes:raise ValueError('Frame refers to unregistered scene')
            scene=world.scenes[f.scene_id]
            if f.id not in scene.frame_ids:scene.frame_ids.append(f.id)
            if cut_id not in scene.visit_cut_ids:scene.visit_cut_ids.append(cut_id)
        world.current_frame_id=rows[-1]['id'];export_world(self.cfg,world,attempt/'world',self.store.root/'_internal/world_clouds')
        return world
    def verify(self,cut_id,accepted,message,*,source="human",visual_passed=None):
        cut=self.store.cut(cut_id);state=read_json(cut/'state.json');attempt=cut/f'attempt_{state["attempt"]:03d}'
        if accepted and (state['status']!='awaiting_review' or state['stage']!='review'):raise ValueError('Only a video awaiting review can be accepted')
        if state['status']=='accepted':raise ValueError('Cut is already accepted')
        feedback=Feedback(accepted=accepted,message=message);atomic_json(attempt/'feedback.json',feedback.model_dump())
        self.store.event(source+'_feedback',{'cut_id':cut_id,**feedback.model_dump()})
        if accepted:
            videos={name:digest(attempt/name) for name in ['generated.mp4','stitched.mp4'] if (attempt/name).is_file()}
            if 'generated.mp4' not in videos:raise ValueError('No generated video to approve')
            base=World.model_validate(read_json(attempt/'base_world.json'))
            if self.store.world().version!=base.version:raise ValueError('Stale video base world')
            atomic_json(attempt/'video_approval.json',{'accepted':True,'attempt':state['attempt'],
                'base_world_version':base.version,'videos':videos,'message':message,
                'source':source,'visual_passed':accepted if visual_passed is None else visual_passed})
            state.update(stage='analyze',status='processing',workflow_version=2,
                         review_source=source,visual_passed=accepted if visual_passed is None else visual_passed)
            atomic_json(cut/'state.json',state);publish_review(self.store,state)
            return self.resume(cut_id)
        else:
            state['status']='rejected';atomic_json(cut/'state.json',state);publish_review(self.store,state)
            evidence_images=([attempt/'overview.jpg'] if (attempt/'overview.jpg').exists() else [])+list(attempt.glob('contact_*.jpg'))[:7]
            evidence_images+=sorted((attempt/'verifier').glob('detail_*.jpg'))
            if (attempt/'tail_trim/report.json').exists():
                evidence_images+=sorted((attempt/'tail_trim/evidence').glob('*.jpg'))
                evidence_images=[p for p in evidence_images if not p.name.startswith('frame_')]
            if (attempt/'verifier_report.json').exists() and (attempt/'verifier/evidence.json').exists():
                report=read_json(attempt/'verifier_report.json')
                cited={eid for issue in report['verdict']['issues'] for eid in issue['evidence_ids']}
                evidence_images += [Path(row['path']) for row in read_json(attempt/'verifier/evidence.json')
                                    if row['evidence_id'] in cited]
            evidence_images=list(dict.fromkeys(evidence_images))
            context={'visible_evidence':[{'artifact_id':self.store.put(p,'review_contact'),'file':str(p)} for p in evidence_images]}
            for name in ['route.json','references.json','stitch_report.json','verifier_report.json']:
                if (attempt/name).exists():context[name]=read_json(attempt/name)
            if (attempt/'tail_trim/report.json').exists():
                context['tail_trim']=read_json(attempt/'tail_trim/report.json')
                context['tail_evidence']='tail_*.jpg and tail_trim overview depict the untrimmed original; review overview depicts retained output.'
            if (attempt/'prepared.json').exists():context['wan_prompt']=read_json(attempt/'prepared.json')['input']['prompt']
            with reasoning_session(self.cfg,codex_factory=Codex) as brain:
                text,_=brain.ask('Choose the earliest necessary repair stage for this review feedback. Return only JSON matching '+json.dumps(RepairPlan.model_json_schema())+
                    ' Evidence fields must cite real artifact hashes from the supplied context, not verifier labels or invented IDs.'+
                    ' Choose trim_tail when a misplaced trailing boundary can be corrected from the provider original, '
                    'including restoring all frames after an early cut. This stage reruns only ending selection/export, '
                    'never Wan. It cannot repair an original generation defect or remove more than the final two seconds.'+
                    '\nFeedback: '+message+'\nOriginal instruction: '+state['instruction']+'\nCurrent stage: '+state['stage']+
                    '\nEvidence and preparation context: '+json.dumps(context,ensure_ascii=False),evidence_images,attempt/'brain_repair')
            if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
            repair=RepairPlan.model_validate_json(text);self.store.evidence(repair.evidence)
            atomic_json(attempt/'repair.json',repair.model_dump());state['status']='rejected'
        atomic_json(cut/'state.json',state);publish_review(self.store,state);return state
    def revise(self,cut_id):
        import shutil
        cut=self.store.cut(cut_id);state=read_json(cut/'state.json')
        if state['status']!='rejected':raise ValueError('Only rejected cuts can be revised')
        old=cut/f'attempt_{state["attempt"]:03d}';video_backend.pin_attempt(self.cfg,old);repair=read_json(old/'repair.json');stage=repair['restart_stage']
        revision_source={name:digest(old/name) for name in ('base_world.json','feedback.json','repair.json')}
        revision_source['attempt']=state['attempt']
        state['attempt']+=1
        target=cut/f'attempt_{state["attempt"]:03d}'
        new=cut/f'revision_{state["attempt"]:03d}'
        if target.exists():
            # Publication completed before state update; this directory has never submitted a task.
            if read_json(target/'revision_source.json')!=revision_source:
                raise ValueError('Revision recovery inputs changed')
            pending=read_json(target/'revision_state.json')
            if pending['attempt']!=state['attempt']:raise ValueError('Revision recovery identity mismatch')
            atomic_json(cut/'state.json',pending)
            return self.resume(cut_id)
        new.mkdir(exist_ok=True)
        source_path=new/'revision_source.json'
        if source_path.exists() and read_json(source_path)!=revision_source:
            raise ValueError('Pending revision inputs changed')
        atomic_json(source_path,revision_source)
        video_backend.pin_attempt(self.cfg,new,new=True)
        shutil.copyfile(old/'base_world.json',new/'base_world.json')
        state['instruction']+='\nRequested correction: '+read_json(old/'feedback.json')['message']+'\nRepair plan: '+json.dumps(repair,ensure_ascii=False)
        if stage=='trim_tail':
            original=old/'generated_original.mp4'
            if not original.exists():original=old/'generated.mp4'
            shutil.copyfile(original,new/'generated_original.mp4')
            shutil.copyfile(original,new/'generated.mp4')
            atomic_json(new/'tail_trim_feedback.json',{
                'message':read_json(old/'feedback.json')['message'],
                'original_instruction':(read_json(old/'tail_trim_feedback.json')['original_instruction']
                    if (old/'tail_trim_feedback.json').exists() else read_json(cut/'state.json')['instruction']),
                'previous_attempt':str(old),
                'previous_trim':read_json(old/'tail_trim/report.json') if (old/'tail_trim/report.json').exists() else None})
            state.update(stage='trim_tail',tail_trim_enabled=True)
        elif stage in ('stitch','analyze'):
            shutil.copyfile(old/'generated.mp4',new/'generated.mp4');state['stage']=stage
            if (old/'generated_original.mp4').exists():
                shutil.copyfile(old/'generated_original.mp4',new/'generated_original.mp4')
            if (old/'tail_trim').is_dir():
                shutil.copytree(old/'tail_trim',new/'tail_trim',dirs_exist_ok=True)
            if stage=='analyze':
                state['stage']='review'
                if (old/'stitched.mp4').exists():shutil.copyfile(old/'stitched.mp4',new/'stitched.mp4')
        elif stage=='generate':
            # A new paid attempt must retain the exact reference order and its
            # provenance/selection audit, but carry the requested correction.
            # Never copy wan_job/request/response: the old task is immutable.
            prepared=read_json(old/'prepared.json')
            feedback=read_json(old/'feedback.json')['message']
            from .revision import rewrite_prompt
            prepared['input']['prompt']=rewrite_prompt(self,old,new,prepared,feedback,repair)
            atomic_json(new/'prepared.json',prepared)
            state['stage']='generate'
        else:
            # Preserve prior evidence as read-only context; brain re-prepares only the necessary dependencies.
            atomic_json(new/'repair_context.json',{'previous_attempt':str(old),'restart_stage':stage,'repair':repair})
            state['stage']='prepare'
        if stage in ('trim_tail','stitch','analyze','generate'):
            from .revision import copy_preparation
            copy_preparation(old,new)
        if stage in ('trim_tail','stitch','analyze'):
            if (old/'prepared.json').exists():shutil.copyfile(old/'prepared.json',new/'prepared.json')
        state['status']='running'
        if stage not in ('trim_tail','stitch','analyze'):
            state['tail_trim_enabled']=self.cfg.get('tail_trim',{}).get('enabled',True)
        atomic_json(new/'revision_state.json',state)
        new.rename(target)
        atomic_json(cut/'state.json',state)
        publish_review(self.store,state)
        return self.resume(cut_id)
