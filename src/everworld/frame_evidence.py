"""Compact existing spatial evidence accompanying visual inspection; no new inference."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .route_geometry import local_frame
from .geometry import motion_time_bounds


@lru_cache(maxsize=128)
def _depth_summary(path, size, mtime_ns, ctime_ns, inode):
    with np.load(path) as data:
        depth = data['depth']
        positive = np.isfinite(depth) & (depth > 0)
        valid = positive & data['valid'].astype(bool) if 'valid' in data else None
        return {'shape': list(depth.shape), 'positive_fraction': float(positive.mean()),
                'valid_fraction': float(valid.mean()) if valid is not None else None}


def frame_evidence(world, frame_ids, geometry, settings):
    def resolve(fid):
        if geometry and fid not in geometry['frames']:
            return None
        return local_frame(world, geometry, fid) if geometry else world.frames[fid]

    start = resolve(world.current_frame_id) if world.current_frame_id in world.frames else None
    result = []
    for fid in dict.fromkeys(frame_ids):
        original = world.frames[fid]
        frame = resolve(fid)
        row = {'frame_id': fid, 'original_artifact_id': original.artifact_id,
               'edited_artifact_id': original.edited_artifact_id,
               'geometry_scope': ('outside_current_joint_geometry' if frame is None else
                                  'current_joint' if geometry else 'historical_world'),
               'geometry_key': geometry['key'] if geometry else None}
        if frame is not None:
            row['pose'] = frame.pose.model_dump() if frame.pose else None
            row['depth'] = {'available': False}
            if frame.rgbd_path:
                path = Path(frame.rgbd_path)
                if path.is_file():
                    try:
                        stat = path.stat()
                        row['depth'] = dict(available=True, **_depth_summary(
                            str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
                    except (OSError, ValueError, KeyError) as error:
                        # RGB inspection remains usable; reconstruction/route
                        # validators still reject broken geometry when used.
                        row['depth'] = {'available': False, 'read_error': str(error)}
            if frame.pose and start and start.pose:
                a, b = np.asarray(start.pose.c2w), np.asarray(frame.pose.c2w)
                distance = float(np.linalg.norm(b[:3, 3]-a[:3, 3]))
                angle = float(np.rad2deg((Rotation.from_matrix(a[:3, :3]).inv()*
                                         Rotation.from_matrix(b[:3, :3])).magnitude()))
                nominal,minimum = motion_time_bounds(distance,angle,settings)
                row['relative_to_current_tail'] = {
                    'frame_id': start.id, 'distance_world_units': distance, 'rotation_degrees': angle,
                    'direct_motion_default_seconds': nominal,'direct_motion_min_seconds': minimum,
                    'speed_multiplier_limit': settings.get('max_speed_multiplier',1.0)}
        result.append(row)
    return {'frames': result,
            'interpretation': 'Existing camera/depth evidence, not object positions or a collision verdict. '
            'Default-motion time is a pacing reference; minimum time includes the bounded speedup. '
            'Direct-motion estimates are not a traversable path or full route duration. '
            'Historical-world values are preliminary before joint reconstruction; never mix coordinate scopes. '
            'A valid-depth fraction does not establish depth validity at a specific object pixel. '
            'Use original RGB for geometry; edited RGB depicts intended appearance/state.'}
