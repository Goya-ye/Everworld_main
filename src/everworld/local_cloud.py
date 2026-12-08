"""Persistent dense projection clouds keyed by exact, ordered RGB-D contents."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from .geometry import cloud_from_rgbd
from .store import atomic_json, digest


class LocalCloudCache:
    def __init__(self, root):
        self.root = Path(root)
        self._last = None

    def get(self, files):
        started = time.perf_counter()
        # Hash actual files, not just paths: depth, masks, alignment and colors
        # are all part of validity. Preserve order for equal-depth color ties.
        sources = [digest(path) for path in files]
        spec = {'version': 1, 'rgbd_sha256': sources, 'sampling': 'all_valid'}
        key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        target = self.root / key
        if self._last is not None and self._last[0] == key:
            points, colors = self._last[1:]
            hit = 'memory'
        else:
            hit = 'disk'
            if not target.is_dir():
                hit = 'miss'
                self.root.mkdir(parents=True, exist_ok=True)
                temporary = Path(tempfile.mkdtemp(prefix='.building-', dir=self.root))
                try:
                    points, colors = cloud_from_rgbd(files, voxel_size=None)
                    np.save(temporary / 'points.npy', points, allow_pickle=False)
                    np.save(temporary / 'colors.npy', colors, allow_pickle=False)
                    atomic_json(temporary / 'sources.json', spec)
                    # Publish complete arrays and provenance together. Another
                    # process may have atomically published the same key first.
                    try:
                        os.rename(temporary, target)
                    except OSError:
                        if not target.is_dir():
                            raise
                finally:
                    shutil.rmtree(temporary, ignore_errors=True)
            # Private copy-on-write maps are safe for tensor adapters expecting
            # writable buffers; they never modify the persistent cache files.
            points = np.load(target / 'points.npy', mmap_mode='c', allow_pickle=False)
            colors = np.load(target / 'colors.npy', mmap_mode='c', allow_pickle=False)
            self._last = key, points, colors
        # LRU applies only to disposable clouds, never content-addressed assets.
        os.utime(target,None)
        return points, colors, {
            'key': key, 'cache': hit, 'points': len(points),
            'sampling': 'all_valid', 'rgbd_sha256': sources,
            'seconds': time.perf_counter() - started,
        }
