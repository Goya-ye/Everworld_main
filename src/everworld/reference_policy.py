"""Auditable reference coverage, separate from observed-image provenance."""
from .types import ReferenceSelection
from .provenance import observed_source
from .geometry import route_has_unknown_destination,validate_route_connections,validate_route_endpoint


def crosses_scenes(route):
    return bool(route and (len(route.scene_ids)>1 or route.transition_ids or route.mode=='explore'))


def coverage_role_options(world, route, fid):
    """Legal bookkeeping roles only; visual usefulness remains a Brain decision."""
    frame=world.frames.get(fid)
    if frame is None or frame.cut_id not in world.accepted_cut_ids:return []
    current=world.frames.get(world.current_frame_id)
    current_scene=current.scene_id if current else None
    if not crosses_scenes(route):
        return [{'role':'current','transition_id':None}] if frame.scene_id==current_scene else []
    options=[]
    if frame.scene_id==current_scene:options.append({'role':'start','transition_id':None})
    unknown=route_has_unknown_destination(route)
    if not unknown and route.scene_ids and frame.scene_id==route.scene_ids[-1]:
        options.append({'role':'destination','transition_id':None})
    intermediate=route.scene_ids[1:] if unknown else route.scene_ids[1:-1]
    if frame.scene_id in intermediate:options.append({'role':'intermediate','transition_id':None})
    for tid in route.transition_ids:
        if tid in world.transitions and fid in world.transitions[tid].frame_ids:
            options.append({'role':'transition','transition_id':tid})
    return options


def coverage_binding_options(refs):
    continuation=[r.artifact_id for r in refs if r.kind=='continuation']
    rgb=[r.artifact_id for r in refs if r.kind in ('environment','destination','transition')
         and r.media_type=='reference_image']
    return {
        'upload':{'selected_artifact_ids':rgb,'omission_kind':None,
                  'rule':'Select only same-view RGB derived from this candidate frame; listed IDs are not automatically compatible with every frame.'},
        'continuation_covered':{'allowed_covered_by':continuation,'minimum_items':1,
                                'rule':'Only continuation reference_video IDs; no environment images, projection or character.'},
        'rgb_covered':{'allowed_covered_by':rgb+continuation,'must_include_one_of':rgb,
                       'rule':'At least one scene RGB reference; continuation may supplement it.'},
        'out_of_view':{'covered_by':[],'rule':'Explain why this view is unnecessary across the full camera/action scope.'},
        'budget':{'covered_by':[],'rule':'Only when the final reference budget is full; record the remaining appearance gap.'}}


def selection_contract(world,route,frame_ids,refs=()):
    return {'scene_mode':'cross_scene' if crosses_scenes(route) else 'same_scene',
            'route_pending':route is None,
            'candidates':[{'frame_id':fid,'registered_scene_id':world.frames[fid].scene_id,
                           'allowed_roles':coverage_role_options(world,route,fid)}
                          for fid in dict.fromkeys(frame_ids) if fid in world.frames],
            'binding_options':coverage_binding_options(refs),
            'rule':'Use the latest route contract. Before route planning roles are provisional. '
                   'A view can have multiple legal roles; choose its evidenced use, never change the scene registration to fit a role. '
                   'Seeing a destination through a doorway does not change the source frame\'s registered scene. '
                   'Binding IDs must also be in the final selected references. '
                   'For an omitted candidate, keep selected_artifact_ids empty and choose one omission_kind with matching covered_by. '
                   'Availability is not proof of sufficient visual coverage; inspect images and explain that judgment.'}


def _core_binding_error(c, refs, budget):
    if c.selected_artifact_ids:
        return 'Uploaded core RGB must not have an omission_kind' if c.omission_kind is not None else None
    continuation={r.artifact_id for r in refs if r.kind=='continuation'}
    scene_rgb={r.artifact_id for r in refs if r.kind in ('environment','destination','transition') and r.media_type=='reference_image'}
    if c.omission_kind=='continuation_covered':
        if not c.covered_by or not set(c.covered_by)<=continuation:
            return 'Core continuation coverage must cite selected continuation RGB only'
    elif c.omission_kind=='rgb_covered':
        if not set(c.covered_by).intersection(scene_rgb) or not set(c.covered_by)<=(scene_rgb|continuation):
            return 'Core RGB coverage must cite selected scene RGB (optionally with continuation), not projection or character'
    elif c.omission_kind=='out_of_view':
        if c.covered_by:return 'Out-of-view core omission must not claim replacement coverage'
    elif c.omission_kind=='budget':
        if len(refs)<budget:return 'Cannot omit a core for budget while Wan slots remain'
        if c.covered_by:return 'Budget omission records a gap, not replacement coverage'
    else:return 'Core RGB defaults to upload; omitted core requires explicit omission_kind'
    return None


def validate_selection_fields(world,refs,route,selection,budget):
    """Report independent field conflicts together, without choosing replacements."""
    cores={s.frame_id for s in route.projection_sources} if route else set()
    issues=[]
    for index,c in enumerate(selection.coverage):
        path=f'selection.coverage[{index}]'
        for fid in c.frame_ids:
            if fid not in world.frames or world.frames[fid].cut_id not in world.accepted_cut_ids:continue
            options=coverage_role_options(world,route,fid)
            if {'role':c.role,'transition_id':c.transition_id} not in options:
                message=('Transition candidate must belong to that observed transition' if c.role=='transition' else
                         'Intermediate candidate must belong to a traversed intermediate scene' if c.role=='intermediate' else
                         'Candidate scene does not match its coverage role')
                issues.append({'field':path+'.role','message':message,'frame_id':fid,
                               'registered_scene_id':world.frames[fid].scene_id,
                               'supplied':{'role':c.role,'transition_id':c.transition_id},'allowed':options})
            if fid in cores:
                error=_core_binding_error(c,refs,budget)
                if error:issues.append({'field':path+'.omission_kind/covered_by','message':error,'frame_id':fid,
                                        'supplied':{'omission_kind':c.omission_kind,'covered_by':c.covered_by,
                                                    'selected_artifact_ids':c.selected_artifact_ids},
                                        'allowed':coverage_binding_options(refs)})
    if issues:
        from .recovery import ToolRepairError
        raise ToolRepairError('\n'.join(f"{i['field']}: {i['message']}: {i['frame_id']}" for i in issues),
            {'code':'reference_selection_fields','issues':issues,
             'instruction':'Correct these coverage fields together using legal roles and the final selected reference IDs. '
             'Do not change scene registration, choose replacement frames automatically, or repeat route reconstruction/editing '
             'for a bookkeeping-only mismatch. Reassess visual sufficiency if your intended coverage claim changes; all existing validators still apply.'})


def validate_selection(store, world, refs, route, selection, budget, provenance):
    if selection is None:
        raise ValueError('prepare_wan requires selection: record scene mode, candidate frames and coverage/omission reasons')
    selection=ReferenceSelection.model_validate(selection)
    cross=crosses_scenes(route)
    if route:
        validate_route_connections(world,route)
        validate_route_endpoint(world,route)
    unknown_destination=bool(route and route_has_unknown_destination(route))
    if (selection.scene_mode=='cross_scene') != cross:
        raise ValueError('Selection scene_mode must match the planned route; cross-scene preparation needs plan_route')
    if len(refs)>budget:
        raise ValueError('Select final references within budget; record omitted candidates explicitly instead of silently dropping them')
    by_id={r.artifact_id:r for r in refs}
    if len(by_id)!=len(refs):raise ValueError('Duplicate reference artifacts cannot fill reference slots')
    current=world.frames.get(world.current_frame_id)
    current_scene=current.scene_id if current else None
    # A portable object's appearance may come from an earlier scene. It cannot
    # supply scene coverage or establish a camera/route observation.
    sources={p['reference_artifact_id']:p['observed_source'] for p in provenance if p['kind']!='object_appearance'}
    scene_refs={r.artifact_id for r in refs if r.kind in ('environment','destination','transition')}
    if any(by_id[a].media_type!='reference_image' for a in scene_refs):
        raise ValueError('Scene RGB references must be reference_image')
    if not cross:
        if any(r.kind in ('destination','transition') for r in refs):
            raise ValueError('Same-scene clips use current-scene environment images, no destination/transition references')
        projections=[r for r in refs if r.kind=='projection']
        if projections and not route:
            raise ValueError('Same-scene projection requires an explicit current-scene route')
        if route:
            if (route.scene_ids!=[current_scene] or not route.anchor_frame_ids
                or route.anchor_frame_ids[0]!=world.current_frame_id
                or any(fid not in world.frames or world.frames[fid].scene_id!=current_scene for fid in route.anchor_frame_ids)):
                raise ValueError('Same-scene route must stay in the current scene and start at the current frame')
            if len(projections)!=1 or projections[0].media_type!='reference_video':
                raise ValueError('Same-scene planned route requires exactly one projection video')
        if any(source['scene_id']!=current_scene for source in sources.values()):
            raise ValueError('Same-scene RGB references must originate from the current scene')
        if current_scene and any(f.scene_id==current_scene and f.cut_id in world.accepted_cut_ids for f in world.frames.values()) and not scene_refs:
            # A continuation may already supply the required current-scene RGB.
            # Visual sufficiency is the brain's judgment, recorded per candidate;
            # a character sheet or sparse projection alone is not RGB coverage.
            continuation_ids={r.artifact_id for r in refs if r.kind=='continuation'}
            if not any(c.role=='current' and continuation_ids.intersection(c.covered_by)
                       for c in selection.coverage):
                raise ValueError('Omitting current-scene RGB requires recorded continuation coverage')
    elif any(source['scene_id'] not in route.scene_ids for source in sources.values()):
        raise ValueError('Cross-scene references must belong to observed scenes on the route')
    roles={c.role for c in selection.coverage}
    required={'start','destination'} if cross else {'current'}
    if not required<=roles:raise ValueError('Missing reference coverage decisions: '+', '.join(sorted(required-roles)))
    if not cross and roles!={'current'}:raise ValueError('Same-scene selection only needs current environment coverage')
    if cross and 'current' in roles:raise ValueError('Cross-scene selection uses start/destination/transition coverage')
    transitions=set(route.transition_ids) if cross else set()
    reviewed={c.transition_id for c in selection.coverage if c.role=='transition' and c.transition_id is not None}
    if reviewed!=transitions:
        raise ValueError('Record a coverage/omission decision for every known route transition. '
                         f'Missing IDs: {sorted(transitions-reviewed)}; unexpected IDs: {sorted(reviewed-transitions)}. '
                         'Observed but untraversed connections retain their real route IDs and candidate frames. '
                         'Only for an unobserved entrance on an explore route, use transition_id=null with empty '
                         'frame_ids, selected_artifact_ids and covered_by; do not invent transition IDs.')
    validate_selection_fields(world,refs,route,selection,budget)
    rows=[];accounted=set()
    intermediate_scenes=set(route.scene_ids[1:] if unknown_destination else route.scene_ids[1:-1]) if cross else set()
    for c in selection.coverage:
        if not c.reason.strip():raise ValueError('Coverage reasons must not be blank')
        if c.role!='transition' and c.transition_id is not None:raise ValueError('transition_id is only for transition coverage')
        if c.role in ('start','current'):
            eligible=[f for f in world.frames.values() if f.scene_id==current_scene]
        elif c.role=='transition':
            if c.transition_id is None:
                if route.mode!='explore' or c.frame_ids or c.selected_artifact_ids or c.covered_by:
                    raise ValueError('A null transition_id is only an empty no-observation record for an explore route; '
                                     'known route transitions still require their IDs and observed candidate frames')
                eligible=[]
            else:
                eligible=[world.frames[fid] for fid in world.transitions[c.transition_id].frame_ids]
        elif c.role=='intermediate':
            eligible=[f for f in world.frames.values() if f.scene_id in intermediate_scenes]
        elif unknown_destination:
            eligible=[]
        else:
            eligible=[f for f in world.frames.values() if route.scene_ids and f.scene_id==route.scene_ids[-1]]
        if not c.frame_ids and any(f.cut_id in world.accepted_cut_ids for f in eligible):
            raise ValueError('Observed candidates exist for '+c.role+'; cite a candidate frame even when omitting its reference')
        candidates=[]
        for fid in c.frame_ids:
            if fid not in world.frames:raise ValueError('Unknown candidate frame: '+fid)
            f=world.frames[fid]
            source=observed_source(store,world,f.artifact_id)
            # Keep the chosen frame identity even when identical RGB hashes recur.
            source.update(frame_id=f.id,frame_index=f.index,timestamp=f.timestamp,scene_id=f.scene_id,view_id=f.view_id)
            if f.cut_id not in world.accepted_cut_ids:raise ValueError('Candidate must be from an accepted cut')
            expected=current_scene if c.role in ('start','current') else (route.scene_ids[-1] if c.role=='destination' and route.scene_ids else None)
            if c.role=='destination' and unknown_destination:
                raise ValueError('Unseen destination has no observed RGB candidate; record an empty destination decision')
            if c.role=='transition':
                if fid not in world.transitions[c.transition_id].frame_ids:raise ValueError('Transition candidate must belong to that observed transition')
            elif c.role=='intermediate':
                if f.scene_id not in intermediate_scenes:raise ValueError('Intermediate candidate must belong to a traversed intermediate scene')
            elif f.scene_id!=expected:raise ValueError('Candidate scene does not match its coverage role')
            candidates.append(source)
        for aid in c.selected_artifact_ids:
            if aid not in scene_refs:raise ValueError('Coverage must select a final scene RGB reference')
            if not any(s['artifact_id']==sources[aid]['artifact_id'] for s in candidates):
                raise ValueError('Selected RGB reference must derive from a listed candidate frame')
            accounted.add(aid)
        if any(aid not in by_id for aid in c.covered_by):raise ValueError('covered_by must name a selected reference')
        rows.append({**c.model_dump(),'candidate_sources':candidates})
    if accounted!=scene_refs:raise ValueError('Every selected scene RGB reference needs a coverage decision and source frame')
    unused=budget-len(refs)
    if cross and unused and not (selection.unused_slots_reason or '').strip():
        raise ValueError('Cross-scene references leave unused slots: explain why no useful complementary view is selected')
    cores=validate_core_selection(world,refs,route,selection,budget,sources)
    return {'policy_version':3 if cores else 2,'core_frame_ids':cores,'selection':selection.model_dump(),'budget':budget,'used_slots':len(refs),
            'unused_slots':unused,'coverage':rows,'reference_artifact_ids':list(by_id)}


def validate_core_selection(world, refs, route, selection, budget, sources):
    """One evidence set: core RGB defaults to upload; temporal neighbors stay geometry-only.

    This checks traceability and explicit decisions, not whether visual coverage is truthful.
    Legacy routes without authored cores retain their existing selection rules.
    """
    if not route or not route.projection_sources:return []
    cores=[s.frame_id for s in route.projection_sources]
    if len(cores)!=len(set(cores)) or any(fid not in world.frames for fid in cores):
        raise ValueError('Unified core sources must be unique observed frame IDs')
    core_rgb={world.frames[fid].artifact_id for fid in cores}
    # Provenance traces same-view edit chains to original observed RGB.
    for r in refs:
        if r.kind not in ('environment','destination','transition'):continue
        source=sources.get(r.artifact_id)
        if not source or source['artifact_id'] not in core_rgb:
            raise ValueError('Wan scene RGB must come from unified core evidence; geometry_sources and neighbors are geometry-only. Promote needed views to projection_sources and replan first.')
    for fid in cores:
        rows=[c for c in selection.coverage if fid in c.frame_ids]
        if not rows:raise ValueError('Every unified core frame needs an upload/omission decision: '+fid)
        for c in rows:
            error=_core_binding_error(c,refs,budget)
            if error:raise ValueError(error+': '+fid)
    if len(refs)<budget and not (selection.unused_slots_reason or '').strip():
        raise ValueError('Unified core selection with unused slots requires unused_slots_reason')
    return cores
