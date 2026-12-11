"""Local GPU workers. Invoke in separate processes to release CUDA between models."""
import argparse,gc,json,sys,contextlib,traceback
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .config import load_config,resolve
from .geometry import valid_depth
from .store import atomic_json
from .array_io import save_rgbd

def record_segmentation(frame_index,outputs,paths,output,union,objects,prompt_index):
    """Translate dense predictor positions back to original video frame numbers."""
    if not 0<=frame_index<len(paths):raise ValueError('SAM3 returned an invalid frame position')
    source_index=int(paths[frame_index].stem)
    masks=outputs.get('out_binary_masks',[])
    if hasattr(masks,'detach'):masks=masks.detach().cpu().numpy()
    masks=np.asarray(masks,dtype=bool)
    if not masks.size:return
    ids=np.asarray(outputs.get('out_obj_ids',np.arange(len(masks))))
    for oid,mask in zip(ids,masks):
        mask=np.squeeze(mask);key=f'prompt{prompt_index}_object{int(oid)}'
        if not mask.any():continue
        dest=Path(output)/key;dest.mkdir(exist_ok=True)
        cv2.imwrite(str(dest/f'{source_index:08d}.png'),mask.astype('uint8')*255)
        objects.setdefault(key,[]).append(source_index)
    combined=np.any(masks,axis=0).squeeze()
    union[frame_index]=union.get(frame_index,np.zeros_like(combined))|combined

def segment(cfg,frames_dir,prompts,output,model_cache=None,force_tracker_propagation=False):
    import time
    started=time.perf_counter()
    import torch
    torch.set_num_threads(8)
    from sam3.model_builder import build_sam3_video_predictor
    ckpt=resolve(cfg,cfg['sam3']['checkpoint'])
    if not ckpt.is_file():raise FileNotFoundError(f'SAM3 checkpoint missing: {ckpt}')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    reused=model_cache is not None and 'predictor' in model_cache
    if reused:
        predictor=model_cache['predictor']
        if predictor._all_inference_states:raise RuntimeError('SAM worker retained an earlier video session')
        if model_cache.get('parked'):
            predictor.model.cuda();model_cache['parked']=False
    else:
        predictor=build_sam3_video_predictor(checkpoint_path=str(ckpt),gpus_to_use=[0])
        if model_cache is not None:model_cache['predictor']=predictor
    loaded=time.perf_counter()
    paths=sorted(Path(frames_dir).glob('*.jpg'));union={};objects={}
    # Reuse decoded frames across independent concept queries. reset_session clears tracking
    # state while preserving loaded video tensors; never mix IDs from different concepts.
    session=predictor.handle_request({'type':'start_session','resource_path':str(frames_dir),
        'offload_video_to_cpu':True})['session_id']
    from .sam_features import SamImageFeatureCache
    features=SamImageFeatureCache(predictor.model.detector,cfg['sam3'].get('image_feature_cache_mib',4096))
    try:
        with features:
            for pi,prompt in enumerate(prompts):
                if pi:predictor.handle_request({'type':'reset_session','session_id':session})
                req={'type':'add_prompt','session_id':session,'frame_index':prompt.get('frame_index',0)}
                for field in ['text','points','point_labels','obj_id','bounding_boxes','bounding_box_labels']:
                    if field in prompt:req[field]=prompt[field]
                first=predictor.handle_request(req)
                propagation={'type':'propagate_in_video','session_id':session,'propagation_direction':'both',
                    'start_frame_index':prompt.get('frame_index',0)}
                if force_tracker_propagation:propagation['force_tracker_propagation']=True
                stream=predictor.handle_stream_request(propagation)
                import itertools
                for item in itertools.chain([first],stream):
                    if prompt.get('start_frame_index',0)<=item['frame_index']<=prompt.get('end_frame_index',len(paths)-1):
                        record_segmentation(item['frame_index'],item['outputs'],paths,output,union,objects,pi)
    finally:predictor.handle_request({'type':'close_session','session_id':session})
    for i,path in enumerate(paths):
        im=Image.open(path);mask=union.get(i,np.zeros((im.height,im.width),bool))
        if mask.shape!=(im.height,im.width):mask=cv2.resize(mask.astype('uint8'),im.size,interpolation=cv2.INTER_NEAREST)>0
        radius=cfg['sam3']['dilation_pixels']
        if radius:mask=cv2.dilate(mask.astype('uint8'),np.ones((2*radius+1,2*radius+1),np.uint8))>0
        cv2.imwrite(str(output/f'{path.stem}.png'),mask.astype('uint8')*255)
    atomic_json(output/'manifest.json',{'prompts':prompts,'objects':{k:sorted(set(v)) for k,v in objects.items()},
        'frames':[p.name for p in paths],
        'frame_mapping':[{'sam_index':i,'frame_index':int(p.stem),'filename':p.name} for i,p in enumerate(paths)]})
    atomic_json(output/'timings.json',{'model_reused':reused,'frames':len(paths),'prompts':len(prompts),
                'load_seconds':loaded-started,'tracking_and_save_seconds':time.perf_counter()-loaded,
                'total_seconds':time.perf_counter()-started,'remaining_sessions':len(predictor._all_inference_states),
                'image_feature_cache':features.stats})
    if model_cache is None:
        predictor.shutdown();del predictor;gc.collect();torch.cuda.empty_cache()

def prewarm_vggt(cfg,cache):
    """Import dependencies and load CPU weights only; SAM retains the GPU."""
    import time
    started=time.perf_counter();last=started;timings={}
    def mark(name):
        nonlocal last
        now=time.perf_counter();timings['model_to_cpu' if name=='model_to_cuda' else name]=round(now-last,4);last=now
    import torch
    torch.set_num_threads(8)
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images,_crop_to_supported_aspect_ratio
    from vggt_omega.utils.pose_enc import encoding_to_camera
    mark('imports')
    from .model_loading import load_inference_model
    model=load_inference_model(VGGTOmega,resolve(cfg,cfg['vggt']['checkpoint']),device='cpu',
        mode=cfg.get('runtime',{}).get('vggt_load_mode','meta_mmap'),mark=mark)
    cache.update(model=model,prewarmed_cpu=True)
    return {'seconds':timings,'total_seconds':round(time.perf_counter()-started,4),
            'cuda_initialized':torch.cuda.is_initialized()}

def reconstruct(cfg,paths,mask_dir,output,model_cache=None,route_reconstruction=False):
    import time
    started=time.perf_counter();last=started;timings={}
    def mark(name):
        nonlocal last
        now=time.perf_counter();timings[name]=round(now-last,4);last=now
        print(f'VGGT timing {name}: {timings[name]:.3f}s',flush=True)
    import torch
    torch.set_num_threads(8)
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images,_crop_to_supported_aspect_ratio
    from vggt_omega.utils.pose_enc import encoding_to_camera
    mark('imports')
    ckpt=resolve(cfg,cfg['vggt']['checkpoint'])
    if not ckpt.is_file():raise FileNotFoundError(f'VGGT-Omega checkpoint missing: {ckpt}')
    limit=cfg['geometry'].get('projection_max_frames',72) if route_reconstruction else cfg['vggt']['max_frames']
    if len(paths)>limit:raise ValueError('Too many reconstruction frames for the configured route/ingestion budget')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    reused=model_cache is not None and 'model' in model_cache
    if reused:
        model=model_cache['model']
        if model_cache.get('prewarmed_cpu'):
            model=model.to('cuda');torch.cuda.synchronize();mark('model_to_cuda')
            model_cache.update(model=model,prewarmed_cpu=False)
    else:
        from .model_loading import load_inference_model
        model=load_inference_model(VGGTOmega,ckpt,mode=cfg.get('runtime',{}).get('vggt_load_mode','meta_mmap'),mark=mark)
        if model_cache is not None:model_cache['model']=model
    torch.cuda.reset_peak_memory_stats()
    # Keep RGB intact for camera inference. Exclude dynamic pixels from depth fusion explicitly;
    # blacking them out is not a supported validity-mask input to the official network.
    images=load_and_preprocess_images([str(p) for p in paths],image_resolution=cfg['vggt']['resolution']).cuda()
    torch.cuda.synchronize();mark('image_preprocessing')
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):pred=model(images)
    torch.cuda.synchronize();mark('inference')
    ext,K=encoding_to_camera(pred['pose_enc'],pred['images'].shape[-2:])
    def cpu(t):return t.detach().float().cpu().numpy()[0]
    ext=cpu(ext);K=cpu(K);depth=cpu(pred['depth'])[...,0];conf=cpu(pred['depth_conf'])
    if conf.ndim==4:conf=conf[...,0]
    rgb=np.moveaxis(cpu(pred['images']),1,-1);rgb=(rgb*255).clip(0,255).astype('uint8')
    records=[]
    for i,path in enumerate(paths):
        path=Path(path);h,w=depth[i].shape
        mask_path=Path(mask_dir)/(path.stem+'.png')
        if not mask_path.is_file():raise FileNotFoundError(f'Explicit dynamic mask missing: {mask_path}')
        raw=Image.open(mask_path).convert('RGB');raw=_crop_to_supported_aspect_ratio(raw)
        dynamic=np.array(raw.resize((w,h),Image.Resampling.NEAREST))[:,:,0]>0
        valid=valid_depth(depth[i],conf[i],dynamic,cfg['vggt']['confidence_percentile'],cfg['vggt']['depth_edge_rtol'])
        e=np.eye(4);e[:3,:4]=ext[i];c2w=np.linalg.inv(e)
        dest=output/(path.stem+'.npz')
        save_rgbd(dest,dict(rgb=rgb[i],depth=depth[i],confidence=conf[i],valid=valid,dynamic=dynamic,K=K[i],c2w=c2w),
                  cfg.get('runtime',{}).get('rgbd_compression_level',1))
        records.append({'source':str(path),'rgbd':str(dest),'c2w':c2w.tolist(),'intrinsics':K[i].tolist(),'valid_fraction':float(valid.mean())})
    atomic_json(output/'manifest.json',records)
    mark('postprocess_and_save')
    atomic_json(output/'timings.json',{'frames':len(paths),'model_reused':reused,
        'load_mode':cfg.get('runtime',{}).get('vggt_load_mode','meta_mmap'),'seconds':timings,
        'total_seconds':round(time.perf_counter()-started,4),
        'peak_cuda_memory_mib':round(torch.cuda.max_memory_allocated()/1024**2,1)})
    del model,pred,images
    if model_cache is None:gc.collect();torch.cuda.empty_cache()
    return records

def serve_vggt(cfg):
    """One model per reconstruction invocation; stdout is a small JSON protocol."""
    cache={}
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('operation')=='close':break
        try:
            with Path(request['log']).open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    if request.get('operation')=='prewarm':
                        warmup=prewarm_vggt(cfg,cache)
                    else:reconstruct(cfg,**request['job'],model_cache=cache)
                except Exception:
                    traceback.print_exc()
                    raise
            response={'ok':True}
            if request.get('operation')=='prewarm':response['warmup']=warmup
        except Exception as exc:
            response={'ok':False,'error':str(exc)}
        print(json.dumps(response),flush=True)
        if not response['ok']:break

def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['sam3','vggt','vggt-session']);p.add_argument('--job');p.add_argument('--config');a=p.parse_args()
    cfg=load_config(a.config)
    if a.operation=='vggt-session':serve_vggt(cfg);return
    if not a.job:p.error('--job is required for a single model job')
    job=json.loads(Path(a.job).read_text())
    if a.operation=='sam3':segment(cfg,**job)
    else:reconstruct(cfg,**job)
if __name__=='__main__':main()
