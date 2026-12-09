"""Bounded reasoning recovery; never retries a video submission or weakens a gate."""
import hashlib
import json


class ToolRepairError(ValueError):
    """Ordinary validation failure with actionable, non-mutating repair details."""
    def __init__(self, message, repair):
        super().__init__(message)
        self.repair = repair


class BrainPaused(RuntimeError):
    """A durable bounded stop, not a failed video or permission to restart."""


class RoundBudget:
    def __init__(self, settings, state=None):
        state = state or {}
        self.base = settings['max_tool_rounds']
        self.cap = settings.get('max_total_tool_rounds', 20)
        self.extra = state.get('extra', 0)
        self.seen = set(state.get('seen', []))
        self.last_progress = state.get('last_progress', -1)
        self.spent_progress = state.get('spent_progress', -1)

    def observe(self, round_index, calls):
        for call, result in calls:
            if call.name not in ('plan_route', 'edit_frame', 'inspect', 'localize_frames',
                                 'locate_object', 'spatial_hints') or 'error' in result:
                continue
            signature = hashlib.sha256(json.dumps(
                [call.name, result], sort_keys=True, default=str).encode()).hexdigest()
            if signature not in self.seen:
                self.seen.add(signature)
                self.last_progress = round_index

    def allow(self, next_round, recovery_used):
        limit = min(self.cap, self.base + recovery_used + self.extra)
        if next_round < limit:
            return True
        if (next_round < self.cap and self.last_progress >= next_round-2
                and self.last_progress > self.spent_progress):
            self.extra += min(2, self.cap-limit)
            self.spent_progress = self.last_progress
            return next_round < min(self.cap, self.base+recovery_used+self.extra)
        return False

    def snapshot(self):
        return {'extra': self.extra, 'seen': sorted(self.seen),
                'last_progress': self.last_progress, 'spent_progress': self.spent_progress}


class BrainRecovery:
    def __init__(self, budget, state=None):
        self.budget=budget
        state=state or {}
        self.used=state.get('used',0)
        self.failures=dict(state.get('failures',{}))
        self.feedback=state.get('feedback')

    def record(self, failures):
        self.used+=1
        rows=[]
        for failure in failures:
            signature=hashlib.sha256(json.dumps(failure,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            count=self.failures.get(signature,0)+1;self.failures[signature]=count
            rows.append(dict(failure,occurrences=count))
        self.feedback={
            'failures':rows,'recovery_round':self.used,'recovery_budget':self.budget,
            'instruction':(
                'Correct the failed request using the existing tools and evidence. Inspect missing historical '
                'frames or context and choose a legal alternative; do not stop at an application-repair claim. '
                'For an observed destination, inspect historical endpoint cameras; wanting a closer, centered '
                'or differently oriented composition does not make them inapplicable. Preserve retrace rules. '
                'Repeated identical failures require different arguments or new relevant evidence, not the '
                'same call again. Reuse completed edits and geometry. Do not waive validation, fabricate '
                'observations, change the requested story, or resubmit a video task. '
                'Return a valid decision with corrective calls; finish only after the current phase has produced its required validated outputs.')}
        return self.used<=self.budget

    def snapshot(self):
        return {'used':self.used,'failures':self.failures,'feedback':self.feedback}

    def exhausted_message(self):
        return 'Brain exhausted automatic correction budget: '+json.dumps(self.feedback['failures'],ensure_ascii=False)
