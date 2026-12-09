"""Bounded parallel tools within one brain decision, with ordered state merges.

Up to four editor workers may overlap one local route/view worker. Everything else is
a barrier. No new reasoning agent, video submission, or retry is introduced.
"""
from concurrent.futures import ThreadPoolExecutor
import time

from .tool_args import ARGUMENTS
from .provenance import observed_source


def _invoke(tools,call):
    try:return tools.call(call.name,call.arguments,call.evidence)
    except (ValueError,KeyError) as exc:
        result={'error':str(exc)}
        if hasattr(exc,'repair'):result['repair']=exc.repair
        return result


def _footprint(tools,call):
    """Return conservative read/write resources, or None for a serial barrier."""
    if not hasattr(tools,'parallel_copy'):return None
    if call.name not in ('edit_frame','plan_route','project_view'):return None
    if tools.phase not in ('prepare','analyze'):return None
    if call.name=='plan_route' and tools.phase!='prepare':return None
    try:
        args=ARGUMENTS[call.name].model_validate(call.arguments)
        tools.store.evidence(call.evidence)
        if call.name=='edit_frame':
            # All inputs must already exist. A later round must consume a new
            # edit/projection result; never guess its hash or bypass evidence.
            tools.store.evidence(args.evidence)
            reads={args.target_artifact_id,*args.supporting_artifact_ids,
                   *(e.artifact_id for e in args.evidence),*(e.artifact_id for e in call.evidence)}
            for sha in reads:tools.store.asset(sha)
            # Assets are immutable reads, including another edit's original
            # target. Only result slots/state are written, never input bytes.
            # Keep duplicate targets serialized even if not attached to a frame.
            writes={'edit:'+args.target_artifact_id}
            # Different versions of the same registered view also conflict.
            writes.update('frame:'+f.id for f in tools.world.frames.values()
                          if args.target_artifact_id in (f.artifact_id,f.edited_artifact_id))
            if args.purpose in ('environment','anchor'):
                source=observed_source(tools.store,tools.world,args.target_artifact_id)
                writes.add('frame:'+source['frame_id'])
            writes.update('object:'+oid for oid in args.object_ids)
            if args.purpose=='character':writes.add('character_sheet')
            return reads,writes
        if call.name=='project_view':
            frame=tools.world.frames[args.frame_id]
            # Localization mutates geometry and must remain a serial barrier.
            if frame.pose is None or not frame.rgbd_path:return None
            return set(),{'view:'+args.frame_id}
        return set(),{'route'}
    except (ValueError,KeyError,FileNotFoundError):
        # Let the ordinary dispatcher report invalid inputs, in call order.
        return None


def _run_batch(tools,calls,edit_workers):
    started=time.perf_counter();jobs=[];outcomes=[]
    # At most one local renderer uses GPU/cache/output files at a time.
    with ThreadPoolExecutor(max_workers=edit_workers,thread_name_prefix='everworld-edit') as editors, \
         ThreadPoolExecutor(max_workers=1,thread_name_prefix='everworld-local') as local:
        for call in calls:
            worker=tools.parallel_copy(editing=call.name=='edit_frame')
            pool=editors if call.name=='edit_frame' else local
            jobs.append((call,worker,pool.submit(_invoke,worker,call)))
        # Wait for all workers even on failure. No prepare_wan or subsequent
        # decision may run while an earlier worker is still editing/rendering.
        for call,worker,future in jobs:
            try:outcomes.append((call,worker,future.result()))
            except Exception as exc:outcomes.append((call,worker,exc))
    fatal=None
    for call,worker,result in outcomes:
        if isinstance(result,Exception):
            if fatal is None:fatal=result
        elif 'error' not in result:tools.merge_parallel(worker,call,result)
    tools.store.event('parallel_tools',{'calls':[c.name for c in calls],
        'editor_workers':edit_workers,'local_workers':1,
        'seconds':time.perf_counter()-started,'failed':fatal is not None or any(
            isinstance(r,dict) and 'error' in r for _,_,r in outcomes)})
    if fatal is not None:raise fatal
    return [(call,result) for call,_,result in outcomes]


def execute_calls(tools,calls,cfg):
    """Yield (call, result) in original order; dependencies form barriers."""
    runtime=cfg.get('runtime',{})
    if not runtime.get('parallel_prepare_tools',True) or tools.phase!='prepare':
        for call in calls:yield call,_invoke(tools,call)
        return
    workers=cfg.get('image_editor',{}).get('max_parallel_edits',4)
    if type(workers) is not int or not 1<=workers<=4:
        raise ValueError('image_editor.max_parallel_edits must be an integer from 1 to 4')
    index=0
    while index<len(calls):
        batch=[];reads=set();writes=set();end=index
        while end<len(calls):
            footprint=_footprint(tools,calls[end])
            if footprint is None:break
            new_reads,new_writes=footprint
            if writes & (new_reads|new_writes) or reads & new_writes:break
            batch.append(calls[end]);reads.update(new_reads);writes.update(new_writes);end+=1
        # Local-only sequences get no benefit from a single local worker.
        if len(batch)>1 and any(c.name=='edit_frame' for c in batch):
            yield from _run_batch(tools,batch,workers)
            index=end
        else:
            yield calls[index],_invoke(tools,calls[index]);index+=1
