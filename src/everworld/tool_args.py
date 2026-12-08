"""Machine-readable arguments, shared by prompt catalog and dispatch validation."""
from pydantic import create_model, Field, model_validator
from typing import Literal
from .types import Record,Evidence,FrameRole,RoutePlan,RouteReview,EditRequest,Reference,ReferenceSelection,Scene,Transition,DynamicState

def spec(name,**fields):
    return create_model(name,__base__=Record,**fields)

class Registration(Record):
    frame_id: str
    scene_id: str
    view_id: str
    roles: list[FrameRole] = Field(description='Only environment, anchor, dynamic, entry. Connections are Transition records, not a transition role. Describe interactions and tail observations in reason.')
    reason: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)
    end_frame_id: str | None = Field(default=None,description='Optional inclusive scene interval end in the same cut. Roles apply to frame_id; interval frames inherit scene only.')


ARGUMENTS={
 'read_context':spec('ReadContext',section=(Literal['full','instance_masks'],'full'),manifest_artifact_id=(str|None,None),object_id=(str|None,None),frame_index=(int|None,None),offset=(int,Field(default=0,ge=0)),limit=(int,Field(default=100,ge=1,le=500))),
 'retrieve':spec('Retrieve',query=(str,''),scene_id=(str|None,None),limit=(int,Field(default=16,ge=1,le=24))),
 'inspect':spec('Inspect',artifact_ids=(list[str],Field(min_length=1,max_length=12))),
 'localize_frames':spec('LocalizeFrames',frame_ids=(list[str],Field(min_length=1,max_length=12))),
 'connections':spec('Connections',from_scene=(str,...),to_scene=(str,...)),
 'plan_route':RoutePlan,
 'project_view':spec('ProjectView',frame_id=(str,...),scene_ids=(list[str],...),transition_ids=(list[str],[])),
 'locate_object':spec('LocateObject',frame_id=(str,...),pixels=(list[list[float]],...)),
 'spatial_hints':spec('SpatialHints',frame_id=(str,...),world_points=(list[list[float]],...)),
 'edit_frame':EditRequest,
 'cutout':spec('Cutout',artifact_id=(str,...),mask_artifact_id=(str,...),box_xyxy=(list[int],Field(min_length=4,max_length=4)),evidence=(list[Evidence],Field(min_length=1))),
 'prepare_wan':spec('PrepareWan',prompt=(str,...),references=(list[Reference],Field(min_length=1)),selection=(ReferenceSelection,...),duration=(int|None,None),route_review=(RouteReview|None,None)),
 'register_frames':spec('RegisterFrames',registrations=(list[Registration],...)),
 'update_memory':spec('UpdateMemory',scenes=(list[Scene],[]),transitions=(list[Transition],[]),objects=(list[DynamicState],[])),
 'set_character':spec('SetCharacter',artifact_id=(str,...),evidence=(list[Evidence],Field(min_length=1))),
}


class FrameEvidence(Record):
    frame_id: str = Field(description='Existing observed frame ID. The harness resolves its ORIGINAL RGB hash and original frame index; never an edited view, mask or projection.')
    reason: str = Field(min_length=1)
    region_xyxy: list[float] | None = None


# Compact input types inherit canonical constraints. Only evidence transport
# differs; the dispatcher expands it and validates ARGUMENTS before any effect.
EvidenceInput = Evidence | FrameEvidence | str


class RegistrationInput(Registration):
    evidence: list[EvidenceInput] = Field(default_factory=list, description='Full evidence, frame_id+reason citations, or keys in evidence_pool. If omitted/empty, cite this registration original frame using its reason. Supply explicit supporting evidence for other views/regions.')


class TransitionInput(Transition):
    evidence: list[EvidenceInput] = Field(min_length=1)


class DynamicStateInput(DynamicState):
    evidence: list[EvidenceInput] = Field(min_length=1)


EvidencePool = dict[str, Evidence | FrameEvidence]
POOL = Field(default_factory=dict, description='Optional call-local named citations. Reuse a key in evidence lists only when the SAME evidence and reason apply. No cross-call references or inferred citations.')


def _validate_pool_keys(self):
    records = (self.registrations if hasattr(self, 'registrations') else self.transitions + self.objects)
    missing = sorted({item for record in records for item in record.evidence
                      if isinstance(item, str) and item not in self.evidence_pool})
    if missing:
        raise ValueError(f'Undefined evidence_pool keys in this call: {missing}')
    return self


INPUT_ARGUMENTS = {
    **ARGUMENTS,
    'register_frames': create_model('RegisterFramesInput', __base__=ARGUMENTS['register_frames'],
                                    __validators__={'pool_keys': model_validator(mode='after')(_validate_pool_keys)},
                                    registrations=(list[RegistrationInput], ...), evidence_pool=(EvidencePool, POOL)),
    'update_memory': create_model('UpdateMemoryInput', __base__=ARGUMENTS['update_memory'],
                                 __validators__={'pool_keys': model_validator(mode='after')(_validate_pool_keys)},
                                 transitions=(list[TransitionInput], []), objects=(list[DynamicStateInput], []),
                                 evidence_pool=(EvidencePool, POOL)),
}
