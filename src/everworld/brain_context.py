"""Lossless, session-local prompt deltas; canonical snapshots stay on disk."""
import json
import re

_MARKERS = re.compile(r'\n(USER INSTRUCTION|CONTEXT|AVAILABLE TOOLS|TOOL HISTORY|ATTACHED IMAGES IN ORDER|PREVIOUSLY INSPECTED FRAME IDS|VALIDATION FEEDBACK|Return JSON matching(?: this schema)?):\n?')


def sections(prompt):
    if '\nCONTEXT:\n' not in prompt:
        return None
    parts = _MARKERS.split(prompt)
    result = {'INSTRUCTIONS': parts[0]}
    for i in range(1, len(parts), 2):
        if parts[i] in result:
            return None
        result[parts[i]] = parts[i + 1]
    return result


def delta(previous, current):
    """All changes are explicit; no summarization or semantic deletion."""
    patch = {'replace_sections': {}, 'remove_sections': sorted(set(previous) - set(current))}
    for key, value in current.items():
        if previous.get(key) == value:
            continue
        try:
            old = json.loads(previous[key]); new = json.loads(value)
            if key == 'CONTEXT' and isinstance(old, dict) and isinstance(new, dict):
                patch['context_set'] = {k: v for k, v in new.items() if k not in old or old[k] != v}
                patch['context_remove'] = sorted(set(old) - set(new))
                continue
            if key == 'TOOL HISTORY' and isinstance(old, list) and isinstance(new, list) and new[:len(old)] == old:
                patch['append_tool_history'] = new[len(old):]
                continue
        except (KeyError, ValueError, TypeError):
            pass
        patch['replace_sections'][key] = value
    return patch


class PromptContext:
    def __init__(self, snapshot_interval=6):
        self.previous = None
        self.turns = 0
        self.snapshot_interval = max(1, int(snapshot_interval))

    def encode(self, prompt, force=False):
        current = sections(prompt)
        if current is None:
            return prompt, None, 'full'
        if force or self.previous is None or self.turns % self.snapshot_interval == 0:
            return ('FULL CONTEXT SNAPSHOT: replaces all earlier application context. '
                    'Use current attachments with their supplied identities. If earlier images are absent after a restart, '
                    'retrieve/inspect their retained artifact IDs before relying on visual details.\n' + prompt), current, 'full'
        patch = delta(self.previous, current)
        encoded = ('CONTEXT DELTA for this same conversation. Retain unchanged sections of the last full snapshot. '
                   'Apply replace_sections verbatim; remove_sections deletes sections. context_set replaces top-level '
                   'CONTEXT keys, context_remove deletes keys; append_tool_history appends completed tool results. '
                   'Prior images remain evidence; newly attached images follow the current tool results/labels. '
                   'Do not repeat completed tools. If read_context is listed, request read_context(section="full") when context is missing. '
                   'Return JSON under the unchanged response schema.\n' + json.dumps(patch, ensure_ascii=False))
        # Never pay more to send a delta than a complete snapshot.
        if len(encoded) >= len(prompt):
            return prompt, current, 'full'
        return encoded, current, 'delta'

    def commit(self, current):
        self.previous = current
        self.turns += 1
