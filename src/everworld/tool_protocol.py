"""Typed brain actions and lossless expansion of compact observation citations."""
from functools import lru_cache
from typing import Annotated, Literal, Union
from pydantic import Field, create_model
from .types import Decision, ToolCall, Evidence
from .tool_args import ARGUMENTS, INPUT_ARGUMENTS


@lru_cache(maxsize=8)
def decision_model(names):
    """Use exactly the dispatcher input models, once, in the response schema."""
    calls = [create_model('Call_' + name, __base__=ToolCall,
                          name=(Literal[name], ...), arguments=(INPUT_ARGUMENTS[name], ...))
             for name in names]
    if not calls:
        raise ValueError('Brain phase needs at least one tool')
    action = calls[0] if len(calls) == 1 else Annotated[Union[tuple(calls)], Field(discriminator='name')]
    return create_model('ToolDecision', __base__=Decision,
                        calls=(list[action], Field(default_factory=list)))


def parse_decision(raw, names):
    # Validate the WHOLE decision before dispatch: an invalid later tool must
    # not leave earlier tools partially applied. Keep only supplied arguments.
    parsed = decision_model(tuple(sorted(names))).model_validate_json(raw)
    return Decision.model_validate(parsed.model_dump(exclude_unset=True))


def expand_arguments(name, args, world):
    """Resolve deterministic source metadata; never infer states or evidence reasons."""
    data = INPUT_ARGUMENTS[name].model_validate(args).model_dump(exclude={'schema_version'})
    if name not in ('register_frames', 'update_memory'):
        return ARGUMENTS[name].model_validate(data).model_dump(exclude={'schema_version'})

    def frame_evidence(item):
        fid = item['frame_id']
        if fid not in world.frames:
            raise ValueError(f'Unknown evidence frame_id: {fid}')
        frame = world.frames[fid]
        return Evidence(artifact_id=frame.artifact_id, frame_index=frame.index,
                        reason=item['reason'], region_xyxy=item.get('region_xyxy')).model_dump()

    def citation(item):
        return frame_evidence(item) if 'frame_id' in item else Evidence.model_validate(item).model_dump()

    pool = {key: citation(item) for key, item in data.pop('evidence_pool').items()}

    def evidence(items):
        result = []
        for item in items:
            if isinstance(item, str):
                if item not in pool:
                    raise ValueError(f'Unknown evidence_pool key: {item}; define it in this same call')
                result.append(dict(pool[item]))
            else:
                result.append(citation(item))
        return result

    if name == 'register_frames':
        for record in data['registrations']:
            record['evidence'] = evidence(record['evidence']) if record['evidence'] else [frame_evidence(record)]
    else:
        for record in data['transitions'] + data['objects']:
            record['evidence'] = evidence(record['evidence'])
    return ARGUMENTS[name].model_validate(data).model_dump(exclude={'schema_version'})
