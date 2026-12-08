"""Content-addressed files and append-only provenance. Secrets never enter the ledger."""
import hashlib
import json
import os
import re
import shutil
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import fcntl
from .types import World

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def read_json(path): return json.loads(Path(path).read_text())

def safe_id(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', value): raise ValueError('ID must contain letters, digits, _ or -')
    return value

class Store:
    def __init__(self, case):
        self.root = Path(case).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root/'assets').mkdir(exist_ok=True)
        (self.root/'cuts').mkdir(exist_ok=True)
        self._thread_lock = threading.RLock()

    @contextmanager
    def lock(self):
        with (self.root/'.lock').open('a') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try: yield
            finally: fcntl.flock(f, fcntl.LOCK_UN)

    def put(self, path, kind, parents=(), metadata=None):
        p = Path(path).resolve(); sha = digest(p)
        # Parallel edits/rendering share this Store. Publish a file and its
        # manifest together, including when two tasks produce identical bytes.
        with self._thread_lock:
            dest = self.root/'assets'/f'{sha}{p.suffix.lower()}'
            if not dest.exists(): shutil.copyfile(p, dest)
            manifest = dest.with_suffix(dest.suffix+'.json')
            if not manifest.exists():
                atomic_json(manifest, {'id':sha,'sha256':sha,'path':str(dest.relative_to(self.root)),
                    'kind':kind,'parents':list(parents),'metadata':metadata or {}})
        return sha

    def asset(self, sha):
        if not re.fullmatch('[a-f0-9]{64}', sha): raise ValueError('Invalid artifact hash')
        with self._thread_lock:
            files = [p for p in (self.root/'assets').glob(sha+'*') if p.name==sha or len(p.suffixes)==1]
            if len(files) != 1: raise KeyError(f'Unknown or ambiguous artifact {sha}')
            if digest(files[0]) != sha: raise ValueError('Artifact was modified')
        return files[0]

    def evidence(self, records):
        for item in records: self.asset(item.artifact_id if hasattr(item,'artifact_id') else item['artifact_id'])

    def event(self, stage, payload):
        record={'time':datetime.now(timezone.utc).isoformat(),'stage':stage,'payload':payload}
        with self._thread_lock, (self.root/'events.jsonl').open('a') as f:
            f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')

    def world(self): return World.model_validate(read_json(self.root/'world.json'))

    def initialize(self, character):
        if (self.root/'world.json').exists(): raise ValueError('Case already initialized')
        sha=self.put(character,'character')
        world=World(character_artifact_id=sha)
        atomic_json(self.root/'world.json',world.model_dump())
        atomic_json(self.root/'world_versions/000000.json',world.model_dump())
        return world

    def cut(self, cut_id):
        """Private execution workspace; user-facing files live in review_cut()."""
        p=self.root/'_internal'/'cuts'/safe_id(cut_id); p.mkdir(parents=True,exist_ok=True)
        return p

    def review_cut(self, cut_id):
        p=self.root/'cuts'/safe_id(cut_id);p.mkdir(parents=True,exist_ok=True)
        return p

    def cut_states(self):
        return sorted((self.root/'_internal'/'cuts').glob('*/state.json'))

    def migrate_cut_layout(self):
        """Move legacy workspaces without losing attempts or changing asset hashes."""
        moved={}
        with self.lock():
            legacy=[p for p in (self.root/'cuts').iterdir() if p.is_dir() and (p/'state.json').exists()]
            for old in legacy:
                new=self.root/'_internal'/'cuts'/safe_id(old.name)
                if new.exists():raise ValueError('Both legacy and internal cut exist: '+old.name)
            for old in legacy:
                new=self.root/'_internal'/'cuts'/old.name;new.parent.mkdir(parents=True,exist_ok=True)
                old.rename(new);old.mkdir();moved[str(old)]=str(new)
            if moved:
                def rewrite(value):
                    if isinstance(value,dict):return {k:rewrite(v) for k,v in value.items()}
                    if isinstance(value,list):return [rewrite(v) for v in value]
                    if isinstance(value,str):
                        for old,new in moved.items():
                            if value==old or value.startswith(old+'/'):return new+value[len(old):]
                    return value
                paths=list((self.root/'_internal'/'cuts').rglob('*.json'))
                paths+=list((self.root/'world_versions').glob('*.json'))
                if (self.root/'world.json').exists():paths.append(self.root/'world.json')
                for path in paths:
                    value=read_json(path);updated=rewrite(value)
                    if updated!=value:atomic_json(path,updated)
                self.event('layout_migration',{'paths':moved})
        return moved

    def commit(self, cut_id, candidate):
        with self.lock():
            previous=self.world()
            if candidate.version != previous.version: raise ValueError('Stale candidate; rebase before accepting')
            if cut_id in previous.accepted_cut_ids: raise ValueError('Cut already accepted')
            updated=candidate.model_copy(deep=True)
            updated.version+=1; updated.accepted_cut_ids.append(cut_id)
            atomic_json(self.root/f'world_versions/{updated.version:06d}.json',updated.model_dump())
            atomic_json(self.root/'world.json',updated.model_dump())
            self.event('commit',{'cut_id':cut_id,'world_version':updated.version})
            return updated
