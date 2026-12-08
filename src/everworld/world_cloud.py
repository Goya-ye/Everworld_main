"""Exact, incremental display clouds; never used for Wan projection sampling."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from .geometry import cloud_from_rgbd, voxel_reduce, viewer_html
from .store import atomic_json, digest, read_json, safe_id


class WorldCloudCache:
    def __init__(self, root, voxel_size):
        self.root=Path(root)
        self.size=float(voxel_size)
        if not np.isfinite(self.size) or self.size<=0:
            raise ValueError('Voxel size must be positive and finite')
        # One instance per export: shared scene sources are hashed only once.
        self.hashes={}
        self.viewer_hash=digest(Path(__file__).with_name('viewer.html'))

    def _spec(self, sources):
        return {'version':1,'voxel_size':self.size,'rgbd_sha256':sources}

    def _target(self, kind, spec):
        key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        return self.root/kind/key

    def _publish(self, target, points, colors, spec, html=False):
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=Path(tempfile.mkdtemp(prefix='.building-',dir=target.parent))
        try:
            np.save(temporary/'points.npy',points,allow_pickle=False)
            np.save(temporary/'colors.npy',colors,allow_pickle=False)
            atomic_json(temporary/'sources.json',spec)
            if html:viewer_html(points,colors,temporary/'view.html')
            try:os.rename(temporary,target)
            except OSError:
                if not target.is_dir():raise
        finally:shutil.rmtree(temporary,ignore_errors=True)

    @staticmethod
    def _arrays(target):
        return tuple(np.load(target/name,mmap_mode='r',allow_pickle=False)
                     for name in ('points.npy','colors.npy'))

    def get(self, files, group):
        started=time.perf_counter();files=[str(Path(f).resolve()) for f in files]
        for f in files:
            if f not in self.hashes:self.hashes[f]=digest(f)
        sources=[self.hashes[f] for f in files];spec=self._spec(sources)
        spec['viewer_sha256']=self.viewer_hash
        target=self._target('groups',spec)
        head=self.root/'heads'/(safe_id(group)+'.json')
        report={'cache':'disk','frames':len(files),'new_frame_clouds':0,'reused_prefix_frames':0}
        if not target.is_dir():
            report['cache']='build';parts=[];prefix=0
            # An append-only scene/world can extend its previous exact aggregate.
            # Reordering, removal, changed depth/mask/pose or size invalidates this.
            previous=read_json(head) if head.is_file() else None
            if previous and previous.get('voxel_size')==self.size and previous.get('version')==1:
                old=previous['rgbd_sha256'];prior=self._target('groups',previous)
                if old and sources[:len(old)]==old and prior.is_dir():
                    parts.append(self._arrays(prior));prefix=len(old)
                    report['reused_prefix_frames']=prefix
            for f,sha in zip(files[prefix:],sources[prefix:]):
                frame_spec=self._spec([sha]);frame=self._target('frames',frame_spec)
                if not frame.is_dir():
                    points,colors=cloud_from_rgbd([f],self.size)
                    self._publish(frame,points,colors,frame_spec)
                    report['new_frame_clouds']+=1
                parts.append(self._arrays(frame))
            if parts:
                points,colors=voxel_reduce(np.concatenate([p for p,c in parts]),
                                          np.concatenate([c for p,c in parts]),self.size)
            else:points,colors=np.empty((0,3)),np.empty((0,3),np.uint8)
            self._publish(target,points,colors,spec,html=True)
        atomic_json(head,spec)
        points,colors=self._arrays(target)
        report.update(key=target.name,points=len(points),seconds=time.perf_counter()-started,
                      rgbd_sha256=sources)
        return points,colors,target/'view.html',report
