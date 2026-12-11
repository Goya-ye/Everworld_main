"""Script-level planning over accepted observations; execution stays in Harness."""
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .brain import Codex, reasoning_session
from .config import resolve
from .store import atomic_json, read_json
from .types import Record


class StoryCondition(Record):
    requirement: str = Field(min_length=1)
    support: Literal['observed', 'establish_in_segment', 'planned', 'unresolved'] = Field(description='Observed requires accepted RGB; establish_in_segment is a coherent planned introduction/reveal before use, without contradicting observations. Planned/unresolved are allowed only in future segments of a ready plan.')
    frame_ids: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1)


class StorySegment(Record):
    id: str = Field(pattern=r'^[A-Za-z0-9_-]+$')
    kind: Literal['transition', 'action', 'combined'] = Field(description='Complete action unit: complex same-scene interaction or movement arriving inside the destination. Transition denotes traversal, not a default doorway endpoint; stop there only for an explicit story action such as waiting or knocking.')
    instruction: str = Field(min_length=1, description='Only this segment: action and clearly identifiable visible setup, including any coherent introduction/reveal before use; not the whole script/history.')
    duration: int = Field(default=15, ge=2, le=30)
    preconditions: list[StoryCondition]
    establishes: list[str] = Field(description='Clearly identifiable objects/access and spatial relations to establish and check for subsequent segments; desired outcomes, never observations.')
    completion_checks: list[str] = Field(min_length=1)
    depends_on: list[str] = Field(default_factory=list)


class StoryPlan(Record):
    status: Literal['ready', 'blocked', 'complete']
    rationale: str = Field(min_length=1)
    # Full remaining outline, revised against each accepted world. Not a fixed queue.
    remaining_segments: list[StorySegment]
    observed_progress: str = Field(min_length=1)
    missing_conditions: list[str] = Field(default_factory=list, description='Blocking conflicts remaining after considering coherent setup repairs for the next executable segment. Keep future-only gaps in their segment preconditions and observed_progress.')
    remaining_core_outcomes: list[str] = Field(default_factory=list, description='User-story outcomes still unachieved, separate from visual quality or staging defects in completed actions. Required to explain a blocked plan after a review-budget continuation.')
    quality_notes: list[str] = Field(default_factory=list, description='Unresolved visual or presentation discrepancies. Preserve them on completion; they do not themselves require another segment or user acceptance.')

    @model_validator(mode='after')
    def valid_order(self):
        seen = set()
        for segment in self.remaining_segments:
            if segment.id in seen or not set(segment.depends_on) <= seen:
                raise ValueError('Segment IDs must be unique; dependencies must refer to earlier remaining segments')
            seen.add(segment.id)
        if self.status == 'complete' and self.remaining_segments:
            raise ValueError('Complete plan cannot contain remaining segments')
        if self.status == 'complete' and (self.remaining_core_outcomes or self.missing_conditions):
            raise ValueError('Complete plan cannot contain unmet core outcomes or blocking prerequisites')
        if self.status == 'ready':
            if not self.remaining_segments or self.missing_conditions:
                raise ValueError('Ready plan needs a next segment and no blocking missing conditions')
            if any(c.support in ('planned', 'unresolved') for c in self.remaining_segments[0].preconditions):
                raise ValueError('Next segment prerequisites must be observed or explicitly established within the segment')
        if self.status == 'blocked' and not self.missing_conditions:
            raise ValueError('Blocked plan must explain missing conditions')
        return self


class PlannerReply(Record):
    inspect_frame_ids: list[str] = Field(default_factory=list, max_length=12)
    plan: StoryPlan | None = None

    @model_validator(mode='after')
    def one_action(self):
        if bool(self.inspect_frame_ids) == (self.plan is not None):
            raise ValueError('Request frames OR return a plan')
        return self


def discover_inputs(source, character=None, script=None):
    """Only inspect the supplied directory, never recursively guess a script."""
    source = Path(source).resolve()
    directory = source if source.is_dir() else source.parent
    if not source.exists():
        raise ValueError(f'Input does not exist: {source}')
    if character:
        image = Path(character).resolve()
    elif source.is_file():
        image = source
    else:
        images = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp'))
        if len(images) != 1:
            raise ValueError('Input directory needs one character image; use --character to select explicitly')
        image = images[0]
    if not image.is_file() or image.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp'):
        raise ValueError('A character image is required')
    if script is not None:
        script_path = Path(script).resolve()
    else:
        scripts = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == '.txt')
        if len(scripts) > 1:
            raise ValueError('Multiple .txt files found; use --script to select the screenplay explicitly')
        script_path = scripts[0] if scripts else None
    if script_path:
        if not script_path.is_file() or script_path.suffix.lower() != '.txt':
            raise ValueError('Script must be a .txt file')
        if not script_path.read_text(encoding='utf-8-sig').strip():
            raise ValueError('Script is empty; provide a UTF-8 screenplay')
    return image, script_path


def attach_script(store, path):
    artifact_id = store.put(path, 'story_script')
    atomic_json(store.root/'_internal/story.json', {'script_artifact_id': artifact_id, 'source_name': Path(path).name})


def script_enabled(store):
    return (store.root/'_internal/story.json').is_file()


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _validate_evidence(plan, world, eligible=None):
    for segment in plan.remaining_segments:
        for condition in segment.preconditions:
            if condition.support == 'observed' and not condition.frame_ids:
                raise ValueError('Observed spatial/object prerequisites require accepted frame evidence')
            for fid in condition.frame_ids:
                if fid not in world.frames or world.frames[fid].cut_id not in world.accepted_cut_ids or (eligible is not None and fid not in eligible):
                    raise ValueError(f'Not an accepted observation: {fid}')


def plan_story(harness):
    store, cfg = harness.store, harness.cfg
    if not script_enabled(store):
        raise ValueError('Image-only mode: provide --instruction for each cut; no screenplay is attached')
    # Never inspect or progress through an unreviewed/partly-ingested cut.
    states = [read_json(p) for p in store.cut_states()]
    if any(s['status'] != 'accepted' for s in states):
        raise ValueError('Finish reviewing/processing the existing cut before planning the next one')
    world = store.world()
    from .retained import accepted_intervals, retained_frame
    intervals=accepted_intervals(store,world)
    eligible={fid for fid,f in world.frames.items()
              if f.cut_id in world.accepted_cut_ids and retained_frame(f,intervals)}
    manifest = read_json(store.root/'_internal/story.json')
    script = store.asset(manifest['script_artifact_id']).read_text(encoding='utf-8-sig')
    from .video_backend import instructions, settings as video_settings, provider
    rules = instructions(cfg, 'planner.txt')
    history = [{k: s.get(k) for k in ('cut_id', 'attempt', 'instruction', 'duration', 'planner_task', 'review_source', 'visual_passed')} for s in states if s['cut_id'] in world.accepted_cut_ids]
    for task in history:task['retained_interval']=intervals.get(task['cut_id'],{'start_frame':0,'start_seconds':0.0})
    settings = cfg.get('planner', {})
    motion_budget = {k: cfg['geometry'][k] for k in ('max_translation_speed', 'max_rotation_deg_per_second')}
    motion_budget['max_speed_multiplier'] = cfg['geometry'].get('max_speed_multiplier', 1.0)
    identity = {'script': manifest['script_artifact_id'], 'world': world.model_dump(), 'accepted_tasks': history,
                'rules': rules, 'settings': settings, 'motion_budget': motion_budget,
                'brain': cfg['brain'], 'schema': PlannerReply.model_json_schema()}
    if provider(cfg) != 'wan': identity['video_settings'] = video_settings(cfg)
    key = _hash(identity)
    root = store.root/'_internal/planner'
    result_path = root/key/'plan.json'
    if result_path.exists():
        saved = read_json(result_path)
        plan = StoryPlan.model_validate(saved['plan'])
        _validate_evidence(plan, world, eligible)
        atomic_json(store.root/'story_plan.json', saved)
        return saved
    previous_path = store.root/'story_plan.json'
    context = harness._context(world)
    context.update(script=script, accepted_tasks=history, target_duration=settings.get('target_duration', 15),
                   retained_intervals=intervals, motion_budget=motion_budget,
                   completion_policy='Complete when core story outcomes are achieved in retained observations. Keep unresolved quality notes and failed review records; do not block solely to ask approval of exhausted quality retries. Block only for genuinely unachieved core outcomes or necessary prerequisites that cannot be coherently resolved.',
                   video_budget={k: video_settings(cfg)[k] for k in ('max_total_video_seconds', 'max_input_video_seconds', 'continuation_seconds')},
                   previous_plan=read_json(previous_path)['plan'] if previous_path.exists() else None,
                   frames={fid: {k: getattr(f, k) for k in ('cut_id', 'timestamp', 'scene_id', 'view_id', 'roles', 'reason')}
                           for fid, f in world.frames.items() if fid in eligible})
    images = [store.asset(world.character_artifact_id)]
    labels = ['Current unified character sheet (identity only, no environment evidence)']
    if world.current_frame_id and world.current_frame_id in eligible:
        images.append(store.asset(world.frames[world.current_frame_id].artifact_id))
        labels.append(world.current_frame_id)
    inspected = labels[1:]
    feedback = []
    with reasoning_session(cfg,codex_factory=Codex) as brain:
        for i in range(settings.get('max_rounds', 6)):
            prompt = (rules+'\nCONTEXT:\n'+json.dumps(context, ensure_ascii=False)+
                      '\nATTACHED IMAGES IN ORDER:\n'+json.dumps(labels, ensure_ascii=False)+
                      '\nPREVIOUSLY INSPECTED FRAME IDS:\n'+json.dumps(inspected)+
                      '\nVALIDATION FEEDBACK:\n'+json.dumps(feedback, ensure_ascii=False)+
                      '\nReturn JSON matching:\n'+json.dumps(PlannerReply.model_json_schema()))
            raw, _ = brain.ask(prompt, images, root/key/f'round_{i:03d}')
            try:
                if raw.startswith('```'):
                    raw = raw.split('\n', 1)[1].rsplit('```', 1)[0]
                reply = PlannerReply.model_validate_json(raw)
                if reply.inspect_frame_ids:
                    for fid in reply.inspect_frame_ids:
                        if fid not in context['frames']:
                            raise ValueError(f'Not an accepted frame: {fid}')
                    labels = reply.inspect_frame_ids
                    images = [store.asset(world.frames[fid].artifact_id) for fid in labels]
                    inspected = list(dict.fromkeys(inspected+labels))
                    feedback = []
                    continue
                plan = reply.plan
                _validate_evidence(plan, world, eligible)
                if (plan.status=='blocked' and any(t.get('review_source')=='revision_budget' for t in history)
                    and not plan.remaining_core_outcomes):
                    raise ValueError('A blocked plan after bounded review must identify genuinely remaining core story outcomes. If core actions are complete, return complete with quality_notes; do not request approval solely for retained visual discrepancies.')
            except (ValueError, KeyError) as exc:
                feedback = [str(exc)]
                continue
            saved = {'plan_id': key, 'world_version': world.version, 'script_artifact_id': manifest['script_artifact_id'],
                     'accepted_cut_ids': world.accepted_cut_ids, 'inspected_frame_ids': inspected, 'plan': plan.model_dump()}
            atomic_json(result_path, saved)
            atomic_json(store.root/'story_plan.json', saved)
            store.event('story_plan', {'plan_id': key, 'status': plan.status, 'world_version': world.version})
            return saved
    raise RuntimeError('Planner exceeded its reasoning budget; inspect _internal/planner logs; no cut was started')
