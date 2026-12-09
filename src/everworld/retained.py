"""Authoritative original-frame interval retained by lossless assembly."""
from pathlib import Path
import math
from .store import read_json, digest


def retained_interval(attempt, video=None):
    attempt = Path(attempt)
    video = Path(video) if video is not None else attempt/'generated.mp4'
    path = attempt/'stitch_report.json'
    if not path.exists():
        timing = attempt/'continuation_timing.json'
        if timing.exists() and read_json(timing).get('overlap_seconds', 0) > 0:
            raise ValueError('Missing seam decision for retained-content evidence')
        return {'start_frame': 0, 'start_seconds': 0.0, 'seam_sha256': None}
    from .stitch import _info
    info = _info(video)
    report = read_json(path)
    fps = float(info['fps'])
    frame = report.get('trim_frame')
    if (report.get('version') != 3 or report.get('algorithm') != 'ssim_direct_join_v1'
        or report.get('current_sha256') != digest(video)
        or type(frame) is not int or not 0 < frame < info['frames']
        or report.get('match_frame') != frame-1 or report.get('blend_frames') != 0
        or not math.isclose(report.get('fps', 0), fps, abs_tol=1e-6)
        or not math.isclose(report.get('trim_seconds', -1), frame/fps, abs_tol=1e-6)):
        raise ValueError('Invalid or stale seam decision for retained-content evidence')
    bounds = report.get('candidate_frame_bounds', [])
    if len(bounds) != 2 or not bounds[0] <= frame-1 <= bounds[1]:
        raise ValueError('Invalid retained-frame search bounds')
    return {'start_frame': frame, 'start_seconds': frame/fps, 'seam_sha256': digest(path)}


def accepted_intervals(store, world):
    intervals = {}
    for cid in world.accepted_cut_ids:
        state_path = store.cut(cid)/'state.json'
        if not state_path.exists():
            continue
        state = read_json(state_path)
        if state['status'] != 'accepted':
            raise ValueError('Retained history must be accepted')
        intervals[cid] = retained_interval(state_path.parent/f"attempt_{state['attempt']:03d}")
    return intervals


def retained_frame(frame, intervals):
    return frame.index >= intervals.get(frame.cut_id, {}).get('start_frame', 0)
