"""Windowed reconstruction with shared-frame Sim(3) alignment and provenance."""
import json,shutil,subprocess,sys,hashlib,selectors,time
from contextlib import nullcontext
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .store import atomic_json,read_json,digest
from .config import worker_config
from .types import Pose
from .geometry import unproject,robust_similarity,transform_pose
from .array_io import save_rgbd
from .cleanup import cleanup_window_inputs

class VGGTSession:
    """One scoped worker; optional CPU prewarm overlaps SAM, GPU work waits."""
    def __init__(self,cfg,directory):
        self.cfg=cfg;self.directory=Path(directory);self.process=None;self.log=None
        self.prewarm_pending=False;self.prewarm_started=None
        self.lease=None;self.warm_future=None;self.warm_pool=None

    def __enter__(self):return self

    def _start(self):
        if self.process is None:
            import yaml
            self.directory.mkdir(parents=True,exist_ok=True)
            config=self.directory/'resolved_config.yaml'
            config.write_text(yaml.safe_dump(worker_config(self.cfg)))
            self.log=(self.directory/'vggt_session.log').open('w')
            self.process=subprocess.Popen([sys.executable,'-u','-m','everworld.models','vggt-session','--config',str(config)],
                cwd=self.cfg['_root'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
    def _send(self,request):
        self.process.stdin.write(json.dumps(request)+'\n');self.process.stdin.flush()

    def _receive(self):
        with selectors.DefaultSelector() as ready:
            ready.register(self.process.stdout,selectors.EVENT_READ)
            if not ready.select(self.cfg.get('runtime',{}).get('model_worker_timeout_seconds',900)):
                raise TimeoutError('VGGT worker timed out')
        response=json.loads(self.process.stdout.readline())
        if not response.get('ok'):raise RuntimeError(response.get('error','VGGT failed'))
        return response

    def prewarm(self):
        from .model_service import enabled,warmup
        runtime=self.cfg.get('runtime',{})
        if enabled(self.cfg):
            if not runtime.get('prewarm_vggt_cpu',True) or not runtime.get('reuse_vggt_model',True):return
            if self.warm_future is None:
                from concurrent.futures import ThreadPoolExecutor
                self.warm_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='vggt-prewarm')
                self.warm_future=self.warm_pool.submit(warmup,self.cfg,self.directory)
            return
        runtime=self.cfg.get('runtime',{})
        if not runtime.get('prewarm_vggt_cpu',True) or not runtime.get('reuse_vggt_model',True):return
        if self.process is not None:return
        self.prewarm_started=time.perf_counter()
        try:
            self._start()
            self._send({'operation':'prewarm','log':str(self.directory/'vggt_prewarm.log')})
            self.prewarm_pending=True
        except (OSError,ValueError,RuntimeError) as exc:
            self.close(abort=True)
            atomic_json(self.directory/'prewarm.json',{'status':'fallback','error':str(exc)})

    def _finish_prewarm(self):
        if not self.prewarm_pending:return
        started=time.perf_counter()
        try:
            response=self._receive()
            report={'status':'ready','worker':response['warmup']}
        except (OSError,ValueError,RuntimeError,KeyError) as exc:
            self.close(abort=True)
            report={'status':'fallback','error':str(exc)}
        self.prewarm_pending=False
        report.update(wait_seconds=round(time.perf_counter()-started,4),
                      elapsed_seconds=round(time.perf_counter()-self.prewarm_started,4))
        atomic_json(self.directory/'prewarm.json',report)

    def run(self,job,directory):
        from .model_service import enabled,ModelLease
        if enabled(self.cfg) and self.cfg.get('runtime',{}).get('reuse_vggt_model',True):
            directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
            atomic_json(directory/'vggt_job.json',job)
            if self.warm_future is not None:
                self.warm_future.result(timeout=self.cfg.get('runtime',{}).get('model_worker_timeout_seconds',900))
            if self.lease is None:self.lease=ModelLease(self.cfg,'vggt')
            self.lease.run(job,directory)
            return
        if not self.cfg.get('runtime',{}).get('reuse_vggt_model',True):
            return worker(self.cfg,'vggt',job,directory)
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        atomic_json(directory/'vggt_job.json',job)
        self._finish_prewarm()
        self._start()
        try:
            self._send({'job':job,'log':str(directory/'vggt.log')})
            self._receive()
        except (OSError,ValueError,RuntimeError) as exc:
            raise RuntimeError(f'VGGT worker failed; inspect {directory}/vggt.log and {self.directory}/vggt_session.log') from exc

    def __exit__(self,*exc):
        self.close(abort=exc[0] is not None or self.prewarm_pending)

    def close(self,abort=False):
        try:
            if self.lease is not None:
                if abort:self.lease.__exit__(RuntimeError,None,None)
                else:self.lease.close()
        finally:
            self.lease=None
            if self.warm_pool is not None:self.warm_pool.shutdown(wait=True,cancel_futures=True);self.warm_pool=None
        if self.process is not None:
            proc=self.process
            try:
                if proc.poll() is None:
                    if abort:proc.terminate()
                    else:
                        try:self._send({'operation':'close'})
                        except (OSError,ValueError):proc.terminate()
                    try:proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
                proc.stdin.close();proc.stdout.close()
                self.process=None
        if self.log is not None:self.log.close();self.log=None
        self.prewarm_pending=False

def worker(cfg,operation,job,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    job_path=directory/f'{operation}_job.json';atomic_json(job_path,job)
    from .model_service import enabled,ModelLease
    if operation in ('sam3','vggt') and enabled(cfg) and (operation!='vggt' or cfg.get('runtime',{}).get('reuse_vggt_model',True)):
        with ModelLease(cfg,operation) as lease:lease.run(job,directory)
        return
    config_path=directory/'resolved_config.yaml'
    import yaml
    config_path.write_text(yaml.safe_dump(worker_config(cfg)))
    with (directory/f'{operation}.log').open('w') as log:
        proc=subprocess.run([sys.executable,'-m','everworld.models',operation,'--job',str(job_path),
             '--config',str(config_path)],cwd=cfg['_root'],stdout=log,stderr=subprocess.STDOUT)
    if proc.returncode:raise RuntimeError(f'{operation} worker failed; inspect {directory}/{operation}.log')

def align_records(cfg,records,reference_pairs):
    source=[];target=[]
    for new,old in reference_pairs:
        with np.load(new) as a,np.load(old) as b:
            da,db=a['depth'],b['depth']
            if da.shape!=db.shape:raise ValueError('Shared reconstruction frame preprocessing changed')
            v=a['valid']&b['valid'];p=unproject(da,a['K'],a['c2w']);q=unproject(db,b['K'],b['c2w'])
            ids=np.flatnonzero(v.ravel())[::4]
            source.append(p.reshape(-1,3)[ids]);target.append(q.reshape(-1,3)[ids])
    if not source:raise ValueError('No shared static frame for alignment')
    g=cfg['geometry'];s,R,t,report=robust_similarity(np.concatenate(source),np.concatenate(target),g['minimum_alignment_points'],g['alignment_max_relative_rmse'])
    for record in records:
        path=Path(record['rgbd'])
        with np.load(path) as raw:d={k:raw[k] for k in raw.files}
        d['depth']=d['depth']*s;d['c2w']=transform_pose(d['c2w'],s,R,t)
        save_rgbd(path,d,cfg.get('runtime',{}).get('rgbd_compression_level',1));record['c2w']=d['c2w'].tolist()
    return report

def reconstruct_frames(cfg,store,world,frame_ids,mask_dir,directory,previous_frame_ids=(),session=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    limit=cfg['vggt']['max_frames'];overlap=3
    if limit<=overlap:raise ValueError('vggt.max_frames must exceed the 3-frame overlap')
    pending=list(frame_ids);prior=[f for f in previous_frame_ids if world.frames[f].rgbd_path][-overlap:]
    all_reports=[];batch=0
    with (VGGTSession(cfg,directory) if session is None else nullcontext(session)) as session:
        while pending:
            fresh=pending[:limit-len(prior)];pending=pending[len(fresh):]
            selected=prior+fresh;work=directory/f'window_{batch:03d}';inp=work/'input';masks=work/'masks';out=work/'rgbd'
            signature={'frames':[{k:getattr(world.frames[f],k) for k in ('artifact_id','mask_artifact_id')} for f in selected],
                       'prior_rgbd':[world.frames[f].rgbd_path for f in prior], 'vggt':cfg['vggt'],
                       # Rendering backend selection does not change reconstructed RGB-D.
                       'geometry':{k:v for k,v in cfg['geometry'].items() if k not in ('render_backend','render_cuda_min_points')}}
            cache=work/'aligned_cache.json'
            cached=read_json(cache) if cache.exists() else None
            if cached and cached['signature']==signature and all(Path(r['rgbd']).is_file() for r in cached['records']):
                records=cached['records'];report=cached['report']
            else:
                # An old success marker must not make a failed replacement
                # window eligible for input cleanup. Preserve it as evidence.
                if cache.exists():
                    archive=work/'cache_history'/f'{digest(cache)}.json'
                    archive.parent.mkdir(exist_ok=True)
                    if not archive.exists():shutil.copyfile(cache,archive)
                    cache.unlink()
                inp.mkdir(parents=True,exist_ok=True);masks.mkdir(exist_ok=True)
                paths=[]
                for i,fid in enumerate(selected):
                    frame=world.frames[fid];source=store.asset(frame.artifact_id);dest=inp/f'{i:08d}.jpg'
                    Image.open(source).convert('RGB').save(dest,quality=95);paths.append(str(dest))
                    if fid in prior:
                        with np.load(frame.rgbd_path) as old:mask=old['dynamic'].astype('uint8')*255
                        im=Image.open(source);mask=cv2.resize(mask,im.size,interpolation=cv2.INTER_NEAREST)
                    else:
                        original=store.asset(frame.mask_artifact_id) if frame.mask_artifact_id else Path(mask_dir)/f'{frame.index:08d}.png'
                        mask=cv2.imread(str(original),cv2.IMREAD_GRAYSCALE)
                        if mask is None:raise ValueError(f'Missing segmentation mask for {fid}')
                    cv2.imwrite(str(masks/(dest.stem+'.png')),mask)
                job={'paths':paths,'mask_dir':str(masks),'output':str(out)}
                atomic_json(work/'vggt_job.json',job)
                session.run(job,work)
                records=read_json(out/'manifest.json')
                report={'window':batch,'frames':selected}
                if prior:
                    pairs=[(records[i]['rgbd'],world.frames[fid].rgbd_path) for i,fid in enumerate(prior)]
                    report['alignment']=align_records(cfg,records,pairs)
                elif world.accepted_cut_ids:
                    raise ValueError('Existing world has no shared frames; cannot assert a global alignment')
                atomic_json(cache,{'signature':signature,'records':records,'report':report})
            for i,fid in enumerate(selected):
                if fid in prior:continue
                rec=records[i];frame=world.frames[fid]
                sha=store.put(rec['rgbd'],'rgbd',[frame.artifact_id],{'world_version':world.version,'alignment':report.get('alignment')})
                frame.rgbd_path=str(store.asset(sha))
                frame.pose=Pose(c2w=rec['c2w'],intrinsics=rec['intrinsics'],world_version=world.version)
            if cfg.get('runtime',{}).get('cleanup_temporary_files',True):cleanup_window_inputs(store,work)
            all_reports.append(report);prior=fresh[-overlap:];batch+=1
    atomic_json(directory/'alignment.json',all_reports)
    return all_reports

def export_world(cfg,world,directory,cache_directory=None):
    from .world_cloud import WorldCloudCache
    started=time.perf_counter()
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    cache=WorldCloudCache(cache_directory or directory/'cloud_cache',cfg['geometry']['voxel_size'])
    paths=[f.rgbd_path for f in world.frames.values() if f.rgbd_path]
    points,colors,html,global_report=cache.get(paths,'world')
    np.savez_compressed(directory/'world_cloud.npz',points=points,colors=colors)
    shutil.copyfile(html,directory/'world.html');reports={'world':global_report,'scenes':{}}
    for sid,scene in world.scenes.items():
        files=[world.frames[f].rgbd_path for f in scene.frame_ids if world.frames[f].rgbd_path]
        from .store import safe_id
        xyz,rgb,html,report=cache.get(files,'scene_'+safe_id(sid))
        shutil.copyfile(html,directory/(safe_id(sid)+'.html'));reports['scenes'][sid]=report
    reports['total_seconds']=time.perf_counter()-started
    atomic_json(directory/'export_timings.json',reports)
    return reports
