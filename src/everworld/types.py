from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

FrameRole = Literal['environment','anchor','dynamic','entry']

class Record(BaseModel):
    model_config = ConfigDict(extra='forbid', validate_assignment=True)
    schema_version: int = 1

class Evidence(Record):
    artifact_id: str
    reason: str
    frame_index: int | None = None
    timestamp: float | None = None
    region_xyxy: list[float] | None = None

class Pose(Record):
    # Canonical computer-vision convention: camera-to-world, x right, y down, z forward.
    c2w: list[list[float]]
    intrinsics: list[list[float]]
    world_version: int = 0
    provenance: Literal['reconstructed', 'localized', 'planned'] = 'reconstructed'

    @model_validator(mode='after')
    def valid_matrices(self):
        import numpy as np
        p=np.asarray(self.c2w);k=np.asarray(self.intrinsics)
        if p.shape!=(4,4) or k.shape!=(3,3) or not np.isfinite(p).all() or not np.isfinite(k).all():
            raise ValueError('Pose requires finite 4x4 c2w and 3x3 intrinsics')
        if not np.allclose(p[3],[0,0,0,1],atol=1e-5) or not np.allclose(p[:3,:3].T@p[:3,:3],np.eye(3),atol=1e-3) or np.linalg.det(p[:3,:3])<.99:
            raise ValueError('c2w must contain a proper rigid camera rotation')
        if k[0,0]<=0 or k[1,1]<=0 or not np.allclose(k[2],[0,0,1],atol=1e-5):
            raise ValueError('Invalid camera intrinsics')
        return self

class FrameRecord(Record):
    id: str
    artifact_id: str
    cut_id: str
    index: int
    timestamp: float
    scene_id: str | None = None
    view_id: str | None = None
    roles: list[FrameRole] = Field(default_factory=list)
    reason: str = Field(default='', description='Visible regions/landmarks and occlusion limits. Preserve clear historical static-layout evidence; record suspected later drift separately from intentional changes.')
    pose: Pose | None = None
    rgbd_path: str | None = None
    mask_artifact_id: str | None = None
    edited_artifact_id: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)

class DynamicState(Record):
    object_id: str
    scene_id: str
    description: str
    status: Literal['visible', 'occluded', 'contained', 'removed', 'consumed']
    last_visible_frame_id: str
    evidence: list[Evidence] = Field(min_length=1)
    position_world: list[float] | None = None
    orientation_xyzw: list[float] | None = None
    support_object: str | None = None
    state_version: int = 1
    source: Literal['observed','user_requested','inferred'] = 'observed'

class Scene(Record):
    id: str
    description: str
    visit_cut_ids: list[str] = Field(default_factory=list)
    frame_ids: list[str] = Field(default_factory=list)

class Transition(Record):
    id: str
    from_scene: str
    to_scene: str | None
    frame_ids: list[str]
    description: str
    traversed: bool = False
    evidence: list[Evidence] = Field(min_length=1)

class MaskAsset(Record):
    asset_id: str = Field(pattern=r'^[A-Za-z0-9_-]+$')
    description: str = Field(min_length=1, description='Visually identified physical object or part to keep excluded from static geometry.')
    reason: str = Field(min_length=1, description='Observed motion or explicitly requested future physical change; future changes remain intentions.')
    last_visible_frame_id: str
    evidence: list[Evidence] = Field(min_length=1)

class World(Record):
    version: int = 0
    accepted_cut_ids: list[str] = Field(default_factory=list)
    scenes: dict[str, Scene] = Field(default_factory=dict)
    transitions: dict[str, Transition] = Field(default_factory=dict)
    frames: dict[str, FrameRecord] = Field(default_factory=dict)
    objects: dict[str, DynamicState] = Field(default_factory=dict)
    mask_assets: dict[str, MaskAsset] = Field(default_factory=dict)
    character_artifact_id: str
    character_evidence: list[Evidence] = Field(default_factory=list)
    current_frame_id: str | None = None

class RouteTiming(Record):
    time: float = Field(ge=0, allow_inf_nan=False, description='Seconds on the full NEW-content timeline, excluding the continuation prefix.')
    pose_index: int = Field(ge=0, description='Index into anchor_frame_ids followed by explore_poses. Repeat an index at a later time for a hold.')
    reason: str = Field(min_length=1, description='Action/camera stage ending at this time; explain holds too.')

class ProjectionSource(Record):
    frame_id: str
    role: Literal['start','anchor','target','connection','context']
    reason: str = Field(min_length=1, description='Unified core evidence: geometry/region and appearance this observed RGB contributes along the full action-centered camera route. Core RGB is a Wan candidate by default.')
    state_reason: str = Field(min_length=1, description='Per-region reliability, not whole-cut recency: identify clear static-layout evidence, occluded/unknown areas and actual object changes. Explain why older unchanged evidence remains valid and flag unexplained newer drift; do not treat masks or generated repairs as observed geometry.')

class GeometrySource(Record):
    frame_id: str
    reason: str = Field(min_length=1, description='Complementary environment angle or surface this accepted original adds to reconstruction, with sufficient visual overlap for joint alignment.')
    state_reason: str = Field(min_length=1, description='Why this region remains compatible with the current static layout across visits; retain saved dynamic masks and exclude contradictory layout evidence.')

class RGBGuidedPassage(Record):
    transition_id: str = Field(min_length=1, description='Actual recorded connection on this route, even if not previously traversed. RGB proves its visible opening/approach, not precise 3D geometry.')
    frame_ids: list[str] = Field(min_length=1, description='Inspected ORIGINAL accepted connection frames in the unified core set; not invented or edited geometry.')
    reference_artifact_ids: list[str] = Field(min_length=1, description='Selected Wan scene RGB references derived from these same original views, including same-view edits. Projection/character images cannot substitute for this evidence.')
    visible_connection: str = Field(min_length=1, description='What the original RGB clearly shows: open passage, approach and connection direction. Explain actual visual evidence, not merely that the requested destination exists.')
    geometry_limitation: str = Field(min_length=1, description='Which depth/doorway coordinates are low-confidence, filtered or missing; do not claim RGB makes them measured.')
    planned_passage: str = Field(min_length=1, description='How additional planned cameras continue from reliable geometry through this RGB-evidenced opening into uncertain space; identify uncertainty and concrete passage/landmarks for the final prompt.')

class RouteReview(Record):
    projection_artifact_id: str
    geometry_key: str
    known_route_valid: bool | None = Field(default=None, description='Required true for new joint routes after checking reliable measured portions and RGB passage evidence for contradictions. This does NOT certify complete depth/collision freedom. Missing or low-confidence depth alone is not false: record visibly open connections with uncertain depth in rgb_guided_passages and continue with planned exploration. False for an observed closed wall/blocked passage, material conflict with reliable geometry, or missing necessary bend; repair those before submission. Legacy saved reviews may omit it.')
    rgb_guided_passages: list[RGBGuidedPassage] = Field(default_factory=list, description='Explicit RGB-supported passage decisions where connection depth is insufficient. Empty when unnecessary. Keep real connection IDs and original source evidence; selected same-view RGB must reach Wan. This cannot override an observed obstruction or reliable geometry conflict.')
    geometry_conflicts: list[str] = Field(default_factory=list, description='Unresolved positive contradictions such as crossing an observed solid wall, blocked passage or reliable measured misalignment. Nonempty blocks submission even with RGB-guided passages. Missing depth/point-cloud holes alone belong in limitations, not here.')
    target_checks: str = Field(min_length=1, description='Check action-target identity/location and visibility using fresh geometry plus observed RGB; do not treat geometry holes as success.')
    camera_checks: str = Field(min_length=1, description='Check complete route/holds/orientations and readable action framing against fresh geometry. Confirm an applicable historical endpoint is selected as the final visited camera, and return anchors retain their order/poses without extra large rotations merely to display an entrance. Assess necessity of each selected historical waypoint and unnecessary detours, movement reversals or large turn-and-return. Evidence coverage alone does not require visiting its source camera. Preserve necessary connections, explicit holds and selected historical views in the active geometry; check between-anchor travel for wall intersections and missing bends; revise/rerender an unnecessarily circuitous route before final review.')
    coverage_limitations: str = Field(min_length=1, description='Remaining genuinely unobserved, uncertain or occluded areas; explain observed-target gaps rather than hiding them.')

class RoutePlan(Record):
    mode: Literal['stay','retrace','explore'] = Field(description='stay permits same-scene camera movement and planned poses; retrace follows selected necessary historical camera anchors; explore handles first passage through an observed but untraversed connection or extends into unknown space. Returning to a known object does not itself require camera retrace.')
    anchor_frame_ids: list[str] = Field(description='Ordered mandatory historical CAMERA views, starting at the actual current tail. Fresh joint routes resolve each selected frame to its current joint-reconstruction extrinsics, preserving historical records and lens intrinsics; routes without joint reconstruction use accepted saved poses. Do not invent a replacement angle for a selected view. Core evidence/environment RGB is not automatically a waypoint; explain every additional anchor and retain necessary connections or explicit retrace.')
    scene_ids: list[str]
    transition_ids: list[str]
    endpoint_frame_id: str | None = Field(default=None, description='Applicable historical camera at the actual route endpoint, after inspecting target evidence. If it exists, MUST select it as the final anchor AND final visited pose, not merely projection evidence. A previously visible target location requires a historical endpoint unless evidence shows relocation, blocked access, changed layout or a different location. Closer, centered or differently oriented framing is not a reason to reject it. Null only when no applicable historical endpoint exists (including genuine exploration); explain in endpoint_reason.')
    endpoint_reason: str = Field(default='', description='Required for fresh timed routes: identify the actual destination and inspected historical endpoint evidence, or explain why no applicable historical endpoint camera exists. Choose the historical view of the actual target location; other context/appearance frames remain evidence only. Composition preferences cannot justify rejecting an observed target endpoint.')
    rationale: str = Field(description='Explain the action-centered route and, by frame ID, why each historical anchor after the tail must be visited rather than used as core evidence only. Necessary connection/traversal constraints, an applicable historical endpoint camera, or explicit camera retrace justify waypoints; target recognition or broad RGB coverage alone does not. Explain any necessary detours or turn reversals.')
    evidence: list[Evidence]
    # Additional cameras are planned, including in known space, never asserted observed.
    explore_poses: list[Pose] = Field(default_factory=list, description='Additional planned camera poses, also allowed within a known scene using mode=stay. Appended after anchor_frame_ids in timeline indexing; do not relabel planned cameras as measured historical anchors.')
    waypoint_order: list[int] = Field(default_factory=list, description='Optional traversal order of indices into anchor_frame_ids followed by explore_poses. Empty means natural index order. Otherwise use every index exactly once, start at0, retain historical anchor relative order; planned poses may be inserted BETWEEN anchors to follow a real bend or avoid an obstacle. timeline follows this order, with repeated adjacent indices only for holds. No automatic route insertion or collision avoidance.')
    target_scene_description: str | None = None
    timeline: list[RouteTiming] = Field(default_factory=list, description='Full new-content timeline from0 to requested duration; visit every pose in waypoint_order (natural index order if empty), including stationary stages. A complete timeline is required before route rendering.')
    projection_sources: list[ProjectionSource] = Field(default_factory=list, description='Unified core evidence for BOTH geometry and Wan RGB: includes every route anchor plus target-identifying RGB and needed connection/context views. Inclusion here does NOT make a camera waypoint; only anchor_frame_ids imposes historical camera visits. Core images default to upload after state edits; explicit justified omissions only. Automatically added temporal neighbors are geometry-only. Separate reconstruction and Wan budgets.')
    geometry_sources: list[GeometrySource] = Field(default_factory=list, description='Optional geometry-only complementary environment views from accepted cuts in the planned scenes/connections, distinct from projection_sources. These originals and their same-cut/scene temporal neighbors join reconstruction under the shared frame budget. They are not core frames, route anchors or Wan RGB candidates; promote a view to projection_sources if needed for those roles. Requires joint route reconstruction.')

class EditRequest(Record):
    target_artifact_id: str
    purpose: Literal['environment','anchor','character','object_appearance']
    instruction: str
    evidence: list[Evidence] = Field(min_length=1, description='For each relevant region, cite the inspected clear source and reason: static detail to preserve, evidenced/requested change, or unresolved occlusion. Use source-image region_xyxy when helpful. Historical RGB can support a region hidden or drifted in the target; edited support is not independent observation.')
    supporting_artifact_ids: list[str] = Field(default_factory=list, max_length=4, description='At most4 attached supports besides target. Prioritize clear historical RGB for hidden/drifted static regions plus necessary current-state/projection evidence. For object_appearance, target and supports must be accepted ORIGINAL RGB showing the object, not edited images or projections. A support-only view need not become a Wan reference or camera waypoint.')
    object_ids: list[str] = Field(default_factory=list)
    # Actual view-specific instructions: coordinates, endpoints, occlusion, orientation.
    spatial_constraints: list[str] = Field(default_factory=list, description='Target-view placement, landmarks, boundaries, scale, support and occlusion. Map each regional evidence source into this camera; preserve static details and apply actual changes separately. State uncertain correspondence rather than inventing geometry.')

    @model_validator(mode='after')
    def appearance_contract(self):
        if self.target_artifact_id in self.supporting_artifact_ids or len(set(self.supporting_artifact_ids))!=len(self.supporting_artifact_ids):
            raise ValueError('Edit attachments must be distinct; do not repeat the target')
        if self.purpose=='object_appearance':
            if len(self.object_ids)!=1 or not self.object_ids[0].strip():
                raise ValueError('Object appearance editing requires one stable object_id')
            attached={self.target_artifact_id,*self.supporting_artifact_ids}
            if not attached<={e.artifact_id for e in self.evidence}:
                raise ValueError('Cite each attached original and its object appearance evidence')
        return self

class Reference(Record):
    artifact_id: str
    voice_character: str | None = Field(default=None, description='For a voice reference, the exact character name from the available voice catalog; otherwise null.')
    kind: Literal['character','continuation','projection','destination','transition','environment','cutout','object_appearance','voice']
    media_type: Literal['reference_image','reference_video','reference_audio']
    duration: float = 0
    priority: float = 0
    reason: str
    evidence: list[Evidence] = Field(default_factory=list)

class ReferenceCoverage(Record):
    role: Literal['current', 'start', 'destination', 'transition', 'intermediate'] = Field(description='Choose an allowed role from the latest reference_selection_contract for this candidate. Roles use its registered scene and recorded transition membership, not merely scenery visible through a doorway. One frame may have multiple legal roles; the brain chooses its evidenced use.')
    transition_id: str | None = Field(default=None,description='Recorded route transition ID, including observed but untraversed connections. For an unobserved entrance on an explore route, null is allowed only with empty frame_ids, selected_artifact_ids and covered_by; explain the lack of observations in reason.')
    frame_ids: list[str] = Field(default_factory=list, max_length=1, description='One observed candidate frame per decision, including omitted views. Empty only if this role has no eligible observed candidate.')
    selected_artifact_ids: list[str] = Field(default_factory=list, description='Final RGB references selected for this role; empty means omitted.')
    covered_by: list[str] = Field(default_factory=list, description='Bind to omission_kind: continuation_covered permits ONLY final selected continuation video hashes; rgb_covered requires at least one final selected scene RGB hash and optionally continuation; out_of_view/budget require an empty list. Use binding_options in the latest contract; projection, character and object-appearance references cannot replace scene RGB.')
    omission_kind: Literal['continuation_covered','rgb_covered','out_of_view','budget'] | None = Field(default=None, description='For uploaded core RGB use null. For an omitted core, keep selected_artifact_ids empty and bind covered_by according to this choice: continuation_covered means sufficient continuation RGB; rgb_covered means sufficient selected scene RGB; out_of_view means unnecessary across the full camera/action scope including reasonable following/turn/occlusion-release margin; budget means a full reference budget with an explicit tradeoff. The brain must judge visual sufficiency.')
    reason: str = Field(min_length=1, description='Concrete selection/omission reason, including information gained or lost. For out_of_view, explain irrelevance even under reasonable framing variation; exact projection exclusion alone is insufficient. Do not just say budget.')

class ReferenceSelection(Record):
    speaking_characters: list[str] = Field(default_factory=list, description='Characters who actually speak in this segment when audio is enabled. Use exact configured voice names where available; empty for no dialogue. Reserve their voice reference slots before selecting visual references.')
    scene_mode: Literal['same_scene', 'cross_scene']
    coverage: list[ReferenceCoverage] = Field(min_length=1)
    unused_slots_reason: str | None = Field(default=None, description='Required when cross-scene selection leaves reference slots unused.')

class ToolCall(Record):
    name: str
    arguments: dict
    evidence: list[Evidence] = Field(default_factory=list)

class Decision(Record):
    rationale: str
    calls: list[ToolCall] = Field(default_factory=list)
    done: bool = False
    result: dict = Field(default_factory=dict)

class Feedback(Record):
    accepted: bool
    message: str
    evidence: list[Evidence] = Field(default_factory=list)

class RepairPlan(Record):
    restart_stage: Literal['retrieve','route','edit','prepare_wan','generate','trim_tail','stitch','analyze']
    rationale: str
    changes: list[str]
    evidence: list[Evidence]
