"""SSIM frame selection and direct joins; no flow, warping or blending."""
import math
from itertools import islice
from pathlib import Path
import cv2
import numpy as np
from .store import digest


def ssim_map(a, b):
    """Luminance SSIM with the standard 11x11 Gaussian window (sigma 1.5)."""
    a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va = np.maximum(blur(a*a)-ma*ma, 0)
    vb = np.maximum(blur(b*b)-mb*mb, 0)
    covariance = blur(a*b)-ma*mb
    return ((2*ma*mb+6.5025)*(2*covariance+58.5225))/((ma*ma+mb*mb+6.5025)*(va+vb+58.5225))


def match_overlap(previous, current, cfg, fps, overlap, *, subject_mask=None, subject_frame_index=None):
    from .stitch import iter_rgb
    last = None
    last_index = -1
    for last_index, last in enumerate(iter_rgb(previous)):
        pass
    if last is None:
        raise ValueError('Previous video contains no frames')
    radius = cfg.get('search_seconds', .2)
    if not math.isfinite(float(overlap)) or overlap <= 0 or not 0 <= radius <= .2:
        raise ValueError('Invalid SSIM continuation search interval')
    low, high = max(0, overlap-radius), overlap+radius
    first, final = math.ceil(low*fps-1e-8), math.floor(high*fps+1e-8)
    # Include one frame after the search interval: a match must leave content to play.
    head = list(islice(iter_rgb(current), final+2))
    final = min(final, len(head)-2)
    if final < first:
        raise ValueError('No continuation frames in the SSIM search interval')
    region = None
    mask_info = {'kind': 'full_frame', 'reason': 'No accepted tail mask supplied'}
    if subject_mask is not None:
        if subject_frame_index != last_index:
            mask_info['reason'] = 'Available mask is not from the exact previous tail frame'
        else:
            path = Path(subject_mask)
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError('Cannot read accepted tail mask: '+str(path))
            mask = cv2.resize(mask, (last.shape[1], last.shape[0]), interpolation=cv2.INTER_NEAREST)>0
            mask_info = {'kind': 'dynamic_mask', 'sha256': digest(path), 'frame_index': last_index,
                         'dilation_pixels': 10}
            if mask.any():
                region = cv2.dilate(mask.astype(np.uint8), np.ones((21,21), np.uint8))>0
            else:
                mask_info.update(kind='full_frame', reason='Accepted tail mask is empty')
    weight = cfg.get('subject_weight', .65) if region is not None else 0
    rows = []
    for index in range(first, final+1):
        if head[index].shape != last.shape:
            raise ValueError('SSIM matching requires identical frame dimensions')
        similarity = ssim_map(last, head[index])
        interior = similarity[5:-5,5:-5] if min(similarity.shape)>10 else similarity
        full = float(interior.mean())
        subject = float(similarity[region].mean()) if region is not None else None
        score = (1-weight)*full + weight*(subject if subject is not None else full)
        rows.append({'frame': index, 'time_seconds': index/fps, 'full_ssim': full,
                     'subject_ssim': subject, 'score': score})
    best = max(rows, key=lambda row: row['score'])
    trim = best['frame']+1
    return {'version': 3, 'algorithm': 'ssim_direct_join_v1', 'match_frame': best['frame'],
            'trim_frame': trim, 'trim_seconds': trim/fps, 'overlap_seconds': overlap,
            'search_seconds': [low, high], 'candidate_frame_bounds': [first, final],
            'blend_frames': 0, 'subject_weight': weight, 'subject_mask': mask_info,
            'selected': best, 'scores': rows, 'fps': fps,
            'search_boundary': best['frame'] in (first, final),
            'current_sha256': digest(current), 'previous_original_sha256': digest(previous),
            'policy': 'Keep the previous original intact; retain current frames after the match. '
                      'Trim audio at the same timestamp; no flow, blending or time stretching.',
            'quality_note': 'Best SSIM in this interval is not a calibrated continuity verdict.'}
