"""Bounded reasoning recovery; never retries a video submission or weakens a gate."""
import hashlib
import json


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
