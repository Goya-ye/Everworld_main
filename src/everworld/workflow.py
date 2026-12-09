"""Durable screenplay execution with automatic review or two human gates."""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
from pathlib import Path

from .planner import discover_inputs, StorySegment
from .store import atomic_json, read_json, digest
from .verifier import review_video, feedback_message


class Workflow:
    def __init__(self, harness):
        self.harness = harness
        self.store = harness.store
        self.path = self.store.root/'_internal/workflow.json'

    @contextmanager
    def lock(self):
        path = self.store.root/'_internal/workflow.lock'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another workflow process is already running this case') from None
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def initialize(self, source, mode):
        if mode not in ('normal', 'debug'):
            raise ValueError('Mode must be normal or debug')
        image, script = discover_inputs(source)
        if script is None:
            raise ValueError('Both modes require a screenplay .txt and one character image')
        from .voices import discover_voices, voice_identity, attach_voices
        voices=discover_voices(source)
        identity = {'image_sha256': digest(image), 'script_sha256': digest(script)}
        if voices:identity['voices']=voice_identity(voices)
        if self.path.exists():
            saved = read_json(self.path)
            if saved['inputs'] != identity or saved['mode'] != mode:
                raise ValueError('Existing case has different input or mode; use a new --case')
        else:
            if (self.store.root/'world.json').exists():
                raise ValueError('Existing case is not managed by this workflow; use a new --case')
            saved = {'mode': mode, 'inputs': identity, 'status': 'initializing',
                     'pending_plan': None, 'initial_attempts': {},
                     'max_revisions': self.harness.cfg['verifier']['max_revisions']}
            if not isinstance(saved['max_revisions'], int) or saved['max_revisions'] < 0:
                raise ValueError('verifier.max_revisions must be a nonnegative integer')
            atomic_json(self.path, saved)
        if not (self.store.root/'world.json').exists():
            self.harness.initialize(source)
        # Recover an interruption between world initialization and script attachment.
        if not (self.store.root/'_internal/story.json').exists():
            from .planner import attach_script
            attach_script(self.store, script)
        attach_voices(self.store,voices)
        return saved

    def _save(self, data, status):
        data['status'] = status
        if status != 'needs_attention':data.pop('pause_reason', None)
        atomic_json(self.path, data)

    def status(self):
        saved = read_json(self.path)
        result = {'case': self.store.root.name, 'mode': saved['mode'], 'status': saved['status'],
                  'world_version': self.store.world().version}
        if saved.get('pending_plan') and saved['status'] == 'awaiting_plan':
            result['next_segment'] = saved['pending_plan']['segment']
            result['next_command'] = f'everworld approve-plan {self.store.root.name}'
        outstanding = [read_json(p) for p in self.store.cut_states() if read_json(p)['status'] != 'accepted']
        if outstanding:
            state = outstanding[0]
            result['cut'] = state
            public = self.store.review_cut(state['cut_id'])
            result['video'] = str(public/'generated.mp4')
            result['cumulative_video'] = str(public/'stitched.mp4')
            result['next_command'] = f'everworld review {self.store.root.name} --accept OR --feedback "your correction"'
        if saved.get('planner_result') and saved['status'] in ('blocked','complete'):
            result['planner_result'] = saved['planner_result']
        if saved['status']=='needs_attention':
            result['reason']=saved['pause_reason']
            result['next_command']=f'everworld continue {self.store.root.name}'
        result['failed_reviews_retained'] = [read_json(p)['cut_id'] for p in self.store.cut_states()
                                            if read_json(p).get('visual_passed') is False]
        return result

    def drive(self):
        from .recovery import BrainPaused
        try:
            return self._drive()
        except BrainPaused as error:
            saved=read_json(self.path)
            saved['pause_reason']=str(error)
            self._save(saved,'needs_attention')
            return self.status()

    def _drive(self):
        saved = read_json(self.path)
        h = self.harness
        while True:
            states = [read_json(p) for p in self.store.cut_states()]
            outstanding = [s for s in states if s['status'] != 'accepted']
            if len(outstanding) > 1:
                raise ValueError('Multiple unfinished cuts; inspect state before continuing')
            if outstanding:
                state = outstanding[0]
                cid = state['cut_id']
                attempt = self.store.cut(cid)/f'attempt_{state["attempt"]:03d}'
                if state['status'] == 'rejected':
                    # Repair reasoning can fail after rejection was persisted. Retry only reasoning.
                    if not (attempt/'repair.json').exists():
                        feedback = read_json(attempt/'feedback.json')
                        h.verify(cid, False, feedback['message'], source='verifier' if saved['mode']=='normal' else 'human')
                    h.revise(cid)
                    continue
                if state['status'] != 'awaiting_review':
                    h.resume(cid)
                    continue
                if saved['mode'] == 'debug':
                    self._save(saved, 'awaiting_video_review')
                    return self.status()
                if cid not in saved['initial_attempts']:
                    saved['initial_attempts'][cid] = state['attempt']
                    self._save(saved, 'verifying')
                report = review_video(h, state)
                verdict = report['verdict']
                used = state['attempt'] - saved['initial_attempts'][cid]
                if verdict['passed']:
                    h.verify(cid, True, feedback_message(report), source='verifier', visual_passed=True)
                elif used < saved['max_revisions']:
                    h.verify(cid, False, feedback_message(report), source='verifier', visual_passed=False)
                else:
                    # Budget exhaustion authorizes ingestion, not a fictional passing visual verdict.
                    atomic_json(attempt/'review_budget_exhausted.json', {
                        'visual_passed': False, 'revisions_used': used, 'report': str(attempt/'verifier_report.json'),
                        'policy': 'Continue using actual observations; retain all unresolved defects.'})
                    h.verify(cid, True, feedback_message(report), source='revision_budget', visual_passed=False)
                continue
            world = self.store.world()
            if len(world.accepted_cut_ids) >= h.cfg.get('workflow', {}).get('max_cuts', 100):
                self._save(saved, 'cut_limit_reached')
                return self.status()
            pending = saved.get('pending_plan')
            if pending and pending['world_version'] != world.version:
                saved['pending_plan'] = pending = None
            if pending is None:
                planned = h.plan_story()
                if planned['plan']['status'] != 'ready':
                    saved['planner_result'] = planned
                    self._save(saved, planned['plan']['status'])
                    return self.status()
                pending = {'plan_id': planned['plan_id'], 'script_artifact_id': planned['script_artifact_id'],
                           'world_version': planned['world_version'],
                           'segment': planned['plan']['remaining_segments'][0],
                           'approved': saved['mode'] == 'normal'}
                saved['pending_plan'] = pending
                self._save(saved, 'ready' if pending['approved'] else 'awaiting_plan')
            if not pending['approved']:
                self._save(saved, 'awaiting_plan')
                return self.status()
            self._save(saved, 'generating')
            task = {k:v for k,v in pending.items() if k != 'approved'}
            h.next_cut(task['segment']['instruction'], duration=task['segment']['duration'], planner_task=task)

    def approve_plan(self, instruction=None, duration=None):
        saved = read_json(self.path)
        if saved['mode'] != 'debug' or saved['status'] != 'awaiting_plan':
            raise ValueError('No debug segment is awaiting plan approval')
        pending = saved['pending_plan']
        if pending['world_version'] != self.store.world().version:
            raise ValueError('Plan belongs to a stale world; resume to replan')
        if instruction is not None:
            if not instruction.strip():
                raise ValueError('Instruction must not be empty')
            pending['original_segment'] = deepcopy(pending['segment'])
            pending['segment'].update(instruction=instruction, preconditions=[], establishes=[],
                                      completion_checks=['Complete the user-edited action according to observed evidence.'])
        if duration is not None:
            pending['segment']['duration'] = duration
        StorySegment.model_validate(pending['segment'])
        pending['approved'] = True
        self._save(saved, 'ready')
        self.store.event('human_plan_approval', pending)
        return self.drive()

    def review(self, accepted, message=''):
        saved = read_json(self.path)
        if saved['mode'] != 'debug' or saved['status'] != 'awaiting_video_review':
            raise ValueError('No debug video is awaiting human review')
        states = [read_json(p) for p in self.store.cut_states() if read_json(p)['status']=='awaiting_review']
        if len(states) != 1:
            raise ValueError('Expected exactly one video awaiting review')
        if not accepted and not message.strip():
            raise ValueError('A rejected video needs concrete feedback')
        self.harness.verify(states[0]['cut_id'], accepted, message, source='human')
        return self.drive()
