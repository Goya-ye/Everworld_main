"""Public CLI. Workflow runs own their plan and review gates."""
import argparse
import json
from pathlib import Path
import shutil
import sys

from .config import load_config, resolve
from .harness import Harness
from .store import atomic_json, read_json
from .workflow import Workflow


def export_schemas(directory):
    from . import types
    from .tools import CATALOG
    from .planner import StoryCondition, StorySegment, StoryPlan, PlannerReply
    from .verifier import VisualIssue, VisualVerdict, VerifierReply
    from .revision import PromptRevision
    directory = Path(directory)
    models = [getattr(types, name) for name in (
        'Evidence','Pose','FrameRecord','DynamicState','Scene','Transition','World',
        'RoutePlan','EditRequest','Reference','ReferenceCoverage','ReferenceSelection',
        'ToolCall','Decision','Feedback','RepairPlan')]
    models += [StoryCondition, StorySegment, StoryPlan, PlannerReply,
               VisualIssue, VisualVerdict, VerifierReply, PromptRevision]
    for model in models:
        atomic_json(directory/(model.__name__+'.json'), model.model_json_schema())
    atomic_json(directory/'tools.json', CATALOG)
    from .tool_args import INPUT_ARGUMENTS
    from .tool_protocol import decision_model
    atomic_json(directory/'ToolDecision.json', decision_model(tuple(sorted(INPUT_ARGUMENTS))).model_json_schema())


def main(argv=None):
    parser = argparse.ArgumentParser(prog='everworld')
    parser.add_argument('--config', help='YAML overrides; defaults ship inside the package')
    parser.add_argument('--workdir', help='Override the runtime/model work directory')
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='Plan and run a screenplay; rerun the same command to resume')
    run.add_argument('--input', required=True, help='Directory with one screenplay TXT and one character image')
    run.add_argument('--case', help='Output case ID; defaults to the input directory name')
    run.add_argument('--mode', choices=['normal','debug'])
    resume = sub.add_parser('continue', help='Resume an existing workflow without bypassing its gates')
    resume.add_argument('case')
    approve = sub.add_parser('approve-plan', help='Debug: approve or edit the pending segment and generate it')
    approve.add_argument('case'); approve.add_argument('--instruction'); approve.add_argument('--duration', type=int)
    review = sub.add_parser('review', help='Debug: accept a video or request a revision')
    review.add_argument('case')
    choice = review.add_mutually_exclusive_group(required=True)
    choice.add_argument('--accept', action='store_true'); choice.add_argument('--feedback')
    review.add_argument('--message', default='')
    for name in ('status','organize'):
        sub.add_parser(name).add_argument('case')
    sub.add_parser('doctor')
    schemas = sub.add_parser('schemas'); schemas.add_argument('--output', default='schemas')
    # Low-level controls for integrators; they cannot bypass a managed workflow.
    init = sub.add_parser('init'); init.add_argument('case'); init.add_argument('--input', required=True)
    nxt = sub.add_parser('next'); nxt.add_argument('case'); nxt.add_argument('--instruction'); nxt.add_argument('--duration', type=int)
    sub.add_parser('plan').add_argument('case')
    for name in ('resume','revise'):
        cmd = sub.add_parser(name); cmd.add_argument('case'); cmd.add_argument('cut')
    verify = sub.add_parser('verify'); verify.add_argument('case'); verify.add_argument('cut')
    choice = verify.add_mutually_exclusive_group(required=True)
    choice.add_argument('--accept', action='store_true'); choice.add_argument('--reject', action='store_true')
    verify.add_argument('--message', default='')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.workdir:
        cfg['_root'] = str(Path(args.workdir).resolve())
    if args.command == 'doctor':
        from .video_backend import check_setup
        try:
            import torch
            gpu = {'cuda': torch.cuda.is_available(), 'torch': torch.__version__}
        except ImportError:
            gpu = {'cuda': False, 'torch': None}
        try:
            wan = check_setup(cfg)
        except (RuntimeError, ValueError) as error:
            wan = {'ready': False, 'reason': str(error)}
        from .config import openai_key
        backends={role:cfg[role].get('backend','codex_app_server') for role in ('brain','verifier','image_editor')}
        codex_required=any(b.startswith('codex') for b in backends.values())
        api_required=any(b.startswith('openai') for b in backends.values())
        api={'required':api_required}
        if api_required:
            try:openai_key(cfg);api['key_configured']=True
            except RuntimeError as error:api.update(key_configured=False,reason=str(error))
        result = {'python': sys.version.split()[0], **gpu,
                  **{name: bool(shutil.which(name)) for name in ('ffmpeg','ffprobe','git','uv','codex')},
                  'sam3_checkpoint': resolve(cfg,cfg['sam3']['checkpoint']).is_file(),
                  'vggt_checkpoint': resolve(cfg,cfg['vggt']['checkpoint']).is_file(),
                  'wan': wan, 'workdir': cfg['_root'], 'model_backends':backends,
                  'codex_required':codex_required,'openai':api}
    elif args.command == 'schemas':
        export_schemas(args.output); result = {'schemas': str(Path(args.output).resolve())}
    else:
        case = args.case or Path(args.input).resolve().name
        harness = Harness(cfg, case)
        flow = Workflow(harness)
        if args.command in ('run','continue','approve-plan','review'):
            with flow.lock():
                if args.command == 'run':
                    mode = args.mode or (read_json(flow.path)['mode'] if flow.path.exists() else cfg['workflow']['mode'])
                    flow.initialize(args.input, mode)
                    result = flow.drive()
                elif not flow.path.exists():
                    raise ValueError('This case has no screenplay workflow; start with run --input')
                elif args.command == 'continue': result = flow.drive()
                elif args.command == 'approve-plan': result = flow.approve_plan(args.instruction, args.duration)
                else: result = flow.review(args.accept, args.feedback or args.message)
        elif args.command == 'status':
            result = flow.status() if flow.path.exists() else {
                'world_version': harness.store.world().version,
                'cuts': [read_json(p) for p in harness.store.cut_states()]}
        else:
            with flow.lock():
                if flow.path.exists() and args.command != 'organize':
                    raise ValueError('Use workflow continue/approve-plan/review; low-level commands cannot bypass its gates')
                if args.command == 'organize': result = harness.organize()
                elif args.command == 'init':
                    result = harness.initialize(args.input).model_dump()
                    from .planner import script_enabled
                    if script_enabled(harness.store):
                        result = {'world':result, 'story':harness.plan_story()}
                elif args.command == 'next': result = harness.next_cut(args.instruction, duration=args.duration)
                elif args.command == 'plan': result = harness.plan_story()
                elif args.command == 'resume': result = harness.resume(args.cut)
                elif args.command == 'revise': result = harness.revise(args.cut)
                else: result = harness.verify(args.cut, args.accept, args.message)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
