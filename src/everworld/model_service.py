"""Local, same-user model daemons; weights survive CLI invocations, jobs do not.

One connection is one GPU lease. Workers serialize GPU work with a shared flock,
park weights on CPU on close/disconnect, and exit after an idle timeout. JSON only.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

PROTOCOL = 1


def enabled(cfg):
    return cfg.get('runtime', {}).get('persistent_model_workers', True)


def service_spec(cfg, operation):
    if operation not in ('sam3', 'vggt'):
        raise ValueError('Unsupported local model')
    runtime = cfg.get('runtime', {})
    minimal = {'_root': cfg['_root'], operation: cfg[operation], 'runtime': {
        k: runtime.get(k, default) for k, default in (
            ('vggt_load_mode', 'meta_mmap'), ('rgbd_compression_level', 1),
            ('model_worker_timeout_seconds', 900), ('model_worker_idle_seconds', 600))}}
    if operation == 'vggt':
        minimal['geometry'] = {'projection_max_frames': cfg['geometry'].get('projection_max_frames',72)}
    checkpoint = Path(cfg[operation]['checkpoint'])
    if not checkpoint.is_absolute(): checkpoint = Path(cfg['_root']) / checkpoint
    stat = checkpoint.stat()
    sources = [Path(__file__), Path(__file__).with_name('models.py'), Path(__file__).with_name('model_loading.py'), Path(__file__).with_name('geometry.py'), Path(__file__).with_name('array_io.py')]
    if operation == 'sam3': sources.append(Path(__file__).with_name('sam_features.py'))
    identity = {'protocol': PROTOCOL, 'config': minimal, 'python': sys.executable,
                'checkpoint': [str(checkpoint.resolve()), stat.st_size, stat.st_mtime_ns],
                'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'sources': [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    root = Path(runtime.get('model_worker_root', f'/tmp/everworld-models-{os.getuid()}'))
    # Unix socket paths have a platform length limit. Fail clearly before launch.
    directory = root / (operation + '-' + key)
    if len(os.fsencode(directory / 'worker.sock')) >= 104: raise ValueError('model_worker_root is too long')
    return root, directory, minimal


def _private_dir(path):
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink() or path.stat().st_uid != os.getuid():
        raise RuntimeError('Model worker directory must belong to this user and not be a symlink')
    path.chmod(0o700)


def _connect(path, timeout):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try: sock.connect(str(path))
    except BaseException: sock.close(); raise
    return sock


def _exchange(stream, request):
    stream.write(json.dumps(request).encode() + b'\n'); stream.flush()
    line = stream.readline(16 * 1024 * 1024)
    if not line: raise RuntimeError('Model worker disconnected; job was not automatically replayed')
    response = json.loads(line)
    if not response.get('ok'): raise RuntimeError('Model worker failed: ' + response.get('error', 'unknown'))
    return response


def ensure_service(cfg, operation):
    root, directory, minimal = service_spec(cfg, operation)
    _private_dir(root); _private_dir(directory)
    timeout = minimal['runtime']['model_worker_timeout_seconds']
    path = directory / 'worker.sock'
    with (directory / 'startup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            # Connection succeeds even while this single-thread worker is busy.
            # Do not ping/wait here: the active GPU lease may be held by our caller.
            sock = _connect(path, 1); sock.close()
            return root, directory, timeout
        except (FileNotFoundError, ConnectionRefusedError):
            pass
        path.unlink(missing_ok=True)
        config = directory / 'config.json'
        config.write_text(json.dumps(minimal)); config.chmod(0o600)
        with (directory / 'service.log').open('w') as log:
            process = subprocess.Popen([sys.executable, '-m', 'everworld.model_service',
                '--serve', str(directory), '--operation', operation, '--gpu-lock', str(root / 'gpu.lock')],
                cwd=cfg['_root'], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        (directory / 'pid').write_text(str(process.pid))
        deadline = time.monotonic() + min(timeout, 30)
        while time.monotonic() < deadline:
            if process.poll() is not None: raise RuntimeError(f'Model service startup failed; inspect {directory}/service.log')
            try:
                sock = _connect(path, 1); sock.close()
                return root, directory, timeout
            except (FileNotFoundError, ConnectionRefusedError): time.sleep(.05)
        process.terminate()
        raise TimeoutError('Local model service did not start')


class ModelLease:
    def __init__(self, cfg, operation):
        _, self.directory, timeout = ensure_service(cfg, operation)
        self.sock = _connect(self.directory / 'worker.sock', timeout)
        self.stream = self.sock.makefile('rwb')
        self.closed = False

    def run(self, job, directory, prewarm=False):
        directory = Path(directory).resolve(); directory.mkdir(parents=True, exist_ok=True)
        request = {'operation': 'prewarm' if prewarm else 'run', 'job': job,
                   'log': str(directory / ('model_prewarm.log' if prewarm else 'model_service.log'))}
        started = time.monotonic()
        response = _exchange(self.stream, request)
        from .store import atomic_json
        atomic_json(directory / ('prewarm_service.json' if prewarm else 'model_service.json'),
                    {**response, 'elapsed_seconds': time.monotonic()-started,
                     'service_directory': str(self.directory)})
        return response

    def close(self):
        if self.closed: return
        self.closed = True
        try: _exchange(self.stream, {'operation': 'close'})
        finally: self.stream.close(); self.sock.close()

    def __enter__(self): return self
    def __exit__(self, *exc):
        if exc[0] is not None:
            # Server resets/parks before releasing its GPU lock even on EOF.
            self.closed = True; self.stream.close(); self.sock.close()
        else: self.close()


def warmup(cfg, directory):
    with ModelLease(cfg, 'vggt') as lease:
        return lease.run({}, directory, prewarm=True)


def _park(cache, operation):
    if not cache: return
    import torch
    if operation == 'sam3':
        predictor = cache.get('predictor')
        if predictor is not None:
            # Successful jobs close their own session; this handles failed jobs.
            for sid in list(predictor._all_inference_states):
                predictor.handle_request({'type': 'close_session', 'session_id': sid})
            predictor.model.cpu()
            cache['parked'] = True
    elif 'model' in cache:
        cache['model'].cpu(); cache['prewarmed_cpu'] = True
    import gc
    gc.collect(); torch.clear_autocast_cache(); torch.cuda.empty_cache()


def serve(directory, operation, gpu_lock):
    directory = Path(directory)
    cfg = json.loads((directory / 'config.json').read_text())
    idle = float(cfg['runtime']['model_worker_idle_seconds'])
    if idle <= 0: raise ValueError('model_worker_idle_seconds must be positive')
    cache = {}; path = directory / 'worker.sock'
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path)); path.chmod(0o600); listener.listen(16); listener.settimeout(idle)
    try:
        while True:
            try: conn, _ = listener.accept()
            except socket.timeout: break
            conn.settimeout(cfg['runtime']['model_worker_timeout_seconds'])
            fatal = False; locked = False; parked = False
            with conn, conn.makefile('rwb') as stream, Path(gpu_lock).open('a') as lock:
                try:
                    while True:
                        line = stream.readline(16 * 1024 * 1024)
                        if not line: break
                        request = json.loads(line); op = request['operation']
                        if op == 'close':
                            _park(cache, operation); parked = True
                            stream.write(b'{"ok":true}\n'); stream.flush(); break
                        if op not in ('run', 'prewarm'): raise ValueError('Invalid model operation')
                        if op == 'prewarm' and operation != 'vggt': raise ValueError('Only VGGT CPU prewarm is supported')
                        if op == 'run' and not locked:
                            fcntl.flock(lock, fcntl.LOCK_EX); locked = True
                        log_path = Path(request['log']); log_path.parent.mkdir(parents=True, exist_ok=True)
                        with log_path.open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                            from .models import reconstruct, segment, prewarm_vggt
                            reused = bool(cache)
                            if op == 'prewarm':
                                result = prewarm_vggt(cfg, cache) if not cache else {'already_loaded': True}
                            elif operation == 'sam3':
                                segment(cfg, **request['job'], model_cache=cache); result = {}
                            else:
                                reconstruct(cfg, **request['job'], model_cache=cache); result = {}
                        response = {'ok': True, 'pid': os.getpid(), 'model_reused': reused, 'warmup': result}
                        stream.write(json.dumps(response).encode()+b'\n'); stream.flush()
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    fatal = True
                    try: stream.write(json.dumps({'ok': False, 'error': str(exc)}).encode()+b'\n'); stream.flush()
                    except OSError: pass
                finally:
                    try:
                        if not parked: _park(cache, operation)
                    finally:
                        if locked: fcntl.flock(lock, fcntl.LOCK_UN)
            # A failed task can contaminate model state. Exit, never reuse it.
            if fatal: break
    finally:
        listener.close(); path.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--serve', required=True)
    parser.add_argument('--operation', choices=['sam3','vggt'], required=True)
    parser.add_argument('--gpu-lock', required=True)
    args=parser.parse_args(); serve(args.serve,args.operation,args.gpu_lock)

if __name__ == '__main__': main()
