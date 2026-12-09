"""Original-source assembly: frame-accurate seams and lossless video/audio encoding."""
import cv2
import numpy as np
from pathlib import Path
import json
import subprocess
import tempfile
import hashlib,shutil,time,os
import fcntl
from fractions import Fraction
from itertools import islice
from .media import run
from .store import atomic_json,read_json,digest

def flow_pair(a,b):
    ga=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);gb=cv2.cvtColor(b,cv2.COLOR_RGB2GRAY)
    f=cv2.calcOpticalFlowFarneback(ga,gb,None,.5,4,21,4,7,1.5,0)
    back=cv2.calcOpticalFlowFarneback(gb,ga,None,.5,4,21,4,7,1.5,0)
    y,x=np.indices(ga.shape,dtype=np.float32);mx=x+f[:,:,0];my=y+f[:,:,1]
    warped_back=cv2.remap(back,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    residual=np.linalg.norm(f+warped_back,axis=2)
    inside=(mx>=0)&(mx<ga.shape[1]-1)&(my>=0)&(my<ga.shape[0]-1)
    warped_b=cv2.remap(b,mx,my,cv2.INTER_LINEAR)
    photo=np.abs(warped_b.astype(float)-a.astype(float)).mean(2)
    return f,back,residual,inside,photo

def iter_rgb(path):
    cap=cv2.VideoCapture(str(path))
    try:
        while True:
            ok,bgr=cap.read()
            if not ok:break
            yield cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    finally:cap.release()

def load_rgb(path,fps=None):return list(iter_rgb(path))

def _info(path):
    streams=json.loads(run(['ffprobe','-v','error','-show_streams','-of','json',path]))['streams']
    v=next(s for s in streams if s['codec_type']=='video')
    frames=v.get('nb_frames')
    if not frames or frames=='N/A':
        counted=json.loads(run(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
                                '-show_entries','stream=nb_read_frames','-of','json',path]))
        frames=counted['streams'][0]['nb_read_frames']
    return {'width':v['width'],'height':v['height'],'pix_fmt':v['pix_fmt'],
            'fps':Fraction(v['avg_frame_rate']),'frames':int(frames),
            'audio':next((s for s in streams if s['codec_type']=='audio'),None)}


def _last_frame(path):
    last=None
    for last in iter_rgb(path):pass
    if last is None:raise ValueError('Previous video contains no frames')
    return last


def _match(previous,current,cfg,fps,*,subject_mask=None,subject_frame_index=None):
    from .seam import match_overlap
    return match_overlap(previous,current,cfg,fps,cfg['overlap_seconds'],
                         subject_mask=subject_mask,subject_frame_index=subject_frame_index)


def _read_report(path,current,previous,fps):
    if not path.is_file():raise ValueError('Missing saved seam decision: '+str(path))
    report=read_json(path)
    if abs(report['fps']-float(fps))>1e-6:raise ValueError('Saved seam FPS differs from original')
    for key,source in [('current_sha256',current),('previous_original_sha256',previous)]:
        if key in report and report[key]!=digest(source):raise ValueError('Saved seam source changed: '+str(source))
    if not isinstance(report['match_frame'],int) or report['match_frame']<0:
        raise ValueError('Invalid saved seam frame')
    if report.get('version')==2:
        if (report.get('trim_frame')!=report['match_frame']+1 or
            report.get('trim_frame')!=round(report['overlap_seconds']*float(fps)) or
            not isinstance(report.get('blend_frames'),int) or not 2<=report['blend_frames']<=report['trim_frame']):
            raise ValueError('Invalid saved overlap timing')
    if report.get('version')==3:
        import math
        bounds=report.get('candidate_frame_bounds',[])
        interval=report.get('search_seconds',[])
        if (report.get('algorithm')!='ssim_direct_join_v1' or
            report.get('trim_frame')!=report['match_frame']+1 or report.get('blend_frames')!=0 or
            len(bounds)!=2 or not all(type(v) is int for v in bounds) or
            not 0<=bounds[0]<=report['match_frame']<=bounds[1] or
            len(interval)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in interval) or
            not interval[0]-1e-8<=report['match_frame']/float(fps)<=interval[1]+1e-8 or
            any(key not in report for key in ('current_sha256','previous_original_sha256'))):
            raise ValueError('Invalid saved SSIM seam decision')
    elif report.get('version',1) not in (1,2):
        raise ValueError('Unsupported saved seam version')
    return report


def _patch(previous,current,start,count,cfg,path,info):
    """Keep the existing four-frame flow correction; only these pixels are altered."""
    last=_last_frame(previous)
    frames=list(islice(iter_rgb(current),start,start+count));result=[]
    for k,frame in enumerate(frames):
        back,_,fb,inside,_=flow_pair(frame,last);h,w=frame.shape[:2]
        y,x=np.indices((h,w),dtype=np.float32);amount=(count-k)/(count+1)
        warped=cv2.remap(frame,x-amount*back[:,:,0],y-amount*back[:,:,1],cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        reliable=inside&(fb<cfg['maximum_fb_error'])
        result.append(np.where(reliable[:,:,None],warped,frame))
    args=['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24',
          '-s',f'{info["width"]}x{info["height"]}','-r',str(info['fps']),'-i','-',
          '-an','-c:v','libx264','-qp','0','-preset','fast','-threads','2','-pix_fmt','yuv420p',str(path)]
    proc=subprocess.run(args,input=b''.join(f.tobytes() for f in result),capture_output=True)
    if proc.returncode:raise RuntimeError(proc.stderr.decode()[-2000:])


def _cached_segment(root,signature,filename,build):
    """Only publish complete, verified derived media; never trust a partial cache."""
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    entry=root/key;media=entry/filename;meta=entry/'segment.json'
    if entry.is_symlink():raise ValueError('Segment cache cannot be a symlink')
    if meta.is_file() and media.is_file():
        try:
            saved=read_json(meta)
            if saved['signature']==signature and saved['sha256']==digest(media):
                return media,key,True
        except (KeyError,ValueError):pass
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.building-',dir=root) as temp:
        temp=Path(temp);target=temp/filename
        build(target)
        atomic_json(temp/'segment.json',{'signature':signature,'sha256':digest(target),'bytes':target.stat().st_size})
        if entry.exists():shutil.rmtree(entry)
        # TemporaryDirectory tolerates its original path having been renamed.
        temp.rename(entry)
    return media,key,False


def _video_segment(source,previous,start,blend,cfg,path,info):
    count=info['frames']-start
    args=['ffmpeg','-y','-v','error','-filter_complex_threads','1','-threads','2','-i',str(source)]
    with tempfile.TemporaryDirectory(prefix='.patch-',dir=path.parent) as work:
        tail=cfg.get('_tail_seam')
        tail_count=tail['report']['blend_frames'] if tail else 0
        if tail_count and count<blend+tail_count:
            raise ValueError('Adjacent seam windows would overlap within a short clip')
        pieces=[];filters='';inputs=1
        if blend:
            patch=Path(work)/'patch.mp4';_patch(previous,source,start,blend,cfg,patch,info)
            args+=['-threads','2','-i',str(patch)]
            filters+=f'[{inputs}:v]setpts=PTS-STARTPTS[p];';pieces.append('[p]');inputs+=1
        if count>blend+tail_count:
            filters+=f'[0:v]trim=start_frame={start+blend}:end_frame={info["frames"]-tail_count},setpts=PTS-STARTPTS[b];'
            pieces.append('[b]')
        if tail:
            from .legacy_seam import overlap_frames
            patch=Path(work)/'overlap.mp4'
            frames=overlap_frames(source,Path(tail['next_source']),tail['report'],cfg)
            encode=['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24',
                    '-s',f'{info["width"]}x{info["height"]}','-r',str(info['fps']),'-i','-',
                    '-an','-c:v','libx264','-qp','0','-preset','fast','-threads','2','-pix_fmt','yuv420p',str(patch)]
            proc=subprocess.run(encode,input=b''.join(f.tobytes() for f in frames),capture_output=True)
            if proc.returncode:raise RuntimeError(proc.stderr.decode()[-2000:])
            args+=['-threads','2','-i',str(patch)]
            filters+=f'[{inputs}:v]setpts=PTS-STARTPTS[t];';pieces.append('[t]')
        filters+=''.join(pieces)+(f'concat=n={len(pieces)}:v=1:a=0[v]' if len(pieces)>1 else 'null[v]')
        args+=['-filter_complex',filters,'-map','[v]','-an','-c:v','libx264','-qp','0','-preset','fast',
               '-threads','4','-bf','0','-pix_fmt','yuv420p','-fps_mode','passthrough',
               '-video_track_timescale',str(info['fps'].numerator),str(path)]
        run(args)
    actual=_info(path)
    if actual['frames']!=count or any(actual[k]!=info[k] for k in ('fps','width','height','pix_fmt')):
        raise ValueError('Cached segment changed pixels format, frame count or timing')


def _audio_segment(source,info,begin,samples,rate,channels,path):
    args=['ffmpeg','-y','-v','error']
    if info['audio']:
        args+=['-threads','2','-i',str(source),'-map','0:a:0']
        prefix=f'atrim=start_sample={begin},asetpts=PTS-STARTPTS,'
    else:
        args+=['-f','lavfi','-i',f'anullsrc=r={rate}:cl='+('mono' if channels==1 else 'stereo')]
        prefix=''
    args+=['-af',prefix+f'apad,atrim=end_sample={samples},asetpts=PTS-STARTPTS',
           '-vn','-c:a','pcm_f32le','-f','f32le',str(path)]
    run(args)
    if path.stat().st_size!=samples*channels*4:raise ValueError('Cached audio changed sample count')


def _prune_segments(root,active):
    """Retain the current assembly's reusable segments, discard obsolete recipes."""
    removed=0
    for entry in root.iterdir():
        if entry.name in active or len(entry.name)!=64 or any(c not in '0123456789abcdef' for c in entry.name):continue
        if entry.is_symlink() or not entry.is_dir():continue
        names={p.name for p in entry.iterdir()}
        if names not in ({'segment.json','video.mp4'},{'segment.json','audio.f32'}):continue
        if any(p.is_symlink() for p in entry.iterdir()):continue
        removed+=sum(p.stat().st_size for p in entry.iterdir());shutil.rmtree(entry)
    return removed


def stitch(previous,current,output,cfg,*,reuse_report=False,cache_directory=None,subject_mask=None,subject_frame_index=None):
    history=[Path(previous)] if isinstance(previous,(str,Path)) else [Path(p) for p in previous]
    if not history:raise ValueError('Stitch requires previous original clips')
    cache=Path(cache_directory) if cache_directory is not None else history[0].parent/'.stitch_segments'
    cache.mkdir(parents=True,exist_ok=True)
    # Protect atomic publication and pruning from concurrent assemblies of a case.
    with (cache/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _stitch(history,current,output,cfg,reuse_report=reuse_report,cache_directory=cache,
                       subject_mask=subject_mask,subject_frame_index=subject_frame_index)


def _stitch(previous,current,output,cfg,*,reuse_report=False,cache_directory=None,subject_mask=None,subject_frame_index=None):
    """Assemble original clips, NEVER a previous cumulative encode.

    ``previous`` is the ordered list of selected originals (one Path is supported
    for a two-clip call). Historical trims come from each original's sibling
    stitch_report.json. reuse_report rebuilds the current seam without rewriting
    its historical report. Nothing changes the immutable originals or approvals.
    """
    started=time.perf_counter()
    history=[Path(previous)] if isinstance(previous,(str,Path)) else [Path(p) for p in previous]
    if not history:raise ValueError('Stitch requires previous original clips')
    current=Path(current);output=Path(output);sources=history+[current]
    if any(p.name=='stitched.mp4' for p in sources):
        raise ValueError('Pass original generated clips, never a cumulative stitched.mp4')
    if output.resolve() in {p.resolve() for p in sources}:raise ValueError('Output cannot replace a source')
    infos=[_info(p) for p in sources];first=infos[0];fps=first['fps']
    # Lossless means no hidden resizing, frame-rate conversion or chroma conversion.
    if fps<=0 or first['pix_fmt']!='yuv420p':raise ValueError('Lossless assembly requires yuv420p video and positive FPS')
    for info in infos[1:]:
        if any(info[k]!=first[k] for k in ('width','height','pix_fmt','fps')):
            raise ValueError('Lossless assembly requires matching dimensions, pixel format and FPS; no automatic rescaling')
    audios=[info['audio'] for info in infos if info['audio']]
    audio=audios[0] if audios else None
    if audio and any(any(a.get(k)!=audio.get(k) for k in ('sample_rate','channels','channel_layout')) for a in audios):
        raise ValueError('Lossless assembly requires matching audio rate and channel layout')
    if audio and audio['channels'] not in (1,2):raise ValueError('Assembly supports mono/stereo audio')
    starts=[0];reports=[]
    for i,source in enumerate(sources[1:],1):
        report_path=source.parent/'stitch_report.json'
        if i<len(sources)-1 or reuse_report:
            report=_read_report(report_path,source,sources[i-1],fps)
        else:
            contract_path=source.parent/'continuation_timing.json'
            if contract_path.exists():
                from .seam import match_overlap
                contract=read_json(contract_path)
                if contract['version']!=2 or contract['overlap_seconds']<=0:
                    raise ValueError('Invalid continuation timing contract')
                if abs(infos[i]['frames']/float(fps)-contract['output_seconds'])>1/float(fps):
                    raise ValueError('Generated duration differs from the saved continuation timing contract')
                report=match_overlap(sources[i-1],source,cfg,float(fps),contract['overlap_seconds'],
                                     subject_mask=subject_mask,subject_frame_index=subject_frame_index)
            else:report=_match(sources[i-1],source,cfg,float(fps),
                               subject_mask=subject_mask,subject_frame_index=subject_frame_index)
            atomic_json(output.parent/'stitch_report.json',report)
        if report.get('version')==2 and (report['valid_fraction']<cfg['minimum_valid_fraction'] or
                                        report['photometric_error']>cfg['maximum_photometric_error']):
            raise ValueError('No reliable optical-flow overlap in saved report; inspect stitch_report.json')
        starts.append(report['match_frame']+1);reports.append(report)
    if any(start>=info['frames'] for start,info in zip(starts,infos)):
        raise ValueError('Continuation contains no new frames')
    output.parent.mkdir(parents=True,exist_ok=True)
    manifest={'schema_version':2,'assembly':'original_sources_lossless','video_codec':'h264',
              'video_encoding':'libx264 qp=0 yuv420p; SSIM joins preserve all retained pixels; historical reports retain their original corrections',
              'audio_encoding':'alac, 24-bit PCM' if audio else None,'fps':str(fps),'sources':[]}
    cache=Path(cache_directory) if cache_directory is not None else history[0].parent/'.stitch_segments'
    cache=cache.resolve();cache.mkdir(parents=True,exist_ok=True)
    hashes=[digest(p) for p in sources];active=set();videos=[];audios=[];cache_rows=[]
    before_segments=time.perf_counter()
    for i,(source,info,start) in enumerate(zip(sources,infos,starts)):
        tick=time.perf_counter();count=info['frames']-start
        blend=min(4,count) if i and reports[i-1].get('version',1)<2 else 0
        segment_cfg=dict(cfg)
        tail=reports[i] if i<len(reports) and reports[i].get('version')==2 else None
        if tail:segment_cfg['_tail_seam']={'next_source':str(sources[i+1]),'report':tail}
        signature={'version':1,'kind':'video','source_sha256':hashes[i],
                   'previous_sha256':hashes[i-1] if blend else None,'start_frame':start,'frames':count,
                   'seam_frames':blend,'maximum_fb_error':cfg['maximum_fb_error'] if blend else None,
                   'opencv_version':cv2.__version__ if blend else None,
                   'format':{k:str(info[k]) for k in ('fps','width','height','pix_fmt')},
                   'encoding':'libx264 qp0 fast bf0 yuv420p; timebase=1/fps.numerator'}
        if tail:
            signature['tail_seam']={'next_sha256':hashes[i+1],'report':tail,
                                   'maximum_fb_error':cfg['maximum_fb_error'],
                                   'maximum_photometric_error':cfg['maximum_photometric_error']}
        video,key,hit=_cached_segment(cache,signature,'video.mp4',
            lambda path:_video_segment(source,sources[i-1] if i else None,start,blend,segment_cfg,path,info))
        active.add(key);videos.append(video)
        row={'path':str(source.resolve()),'sha256':hashes[i],'start_frame':start,'source_frames':info['frames'],
             'output_frames':count,'seam_corrected_frames':blend,'video_cache_key':key}
        if tail:row['tail_fused_frames']=tail['blend_frames']
        timing={'source':str(source),'video_cache_hit':hit,'video_seconds':time.perf_counter()-tick}
        if audio:
            rate=int(audio['sample_rate']);channels=audio['channels']
            begin=round(Fraction(start,1)/fps*rate);samples=round(Fraction(count,1)/fps*rate)
            signature={'version':1,'kind':'audio','source_sha256':hashes[i],'start_sample':begin,
                       'samples':samples,'rate':rate,'channels':channels,'format':'f32le','silent':not bool(info['audio'])}
            tick=time.perf_counter()
            pcm,key,hit=_cached_segment(cache,signature,'audio.f32',
                lambda path:_audio_segment(source,info,begin,samples,rate,channels,path))
            active.add(key);audios.append(pcm);row.update(audio_cache_key=key,audio_samples=samples)
            timing.update(audio_cache_hit=hit,audio_seconds=time.perf_counter()-tick)
        manifest['sources'].append(row);cache_rows.append(timing)
    after_segments=time.perf_counter()
    # Video packets are copied, not re-encoded. Assemble cached audio samples once
    # into ALAC, avoiding concat-demuxer audio packet padding/timestamp gaps.
    with tempfile.TemporaryDirectory(prefix='.stitch-',dir=output.parent) as temp:
        temp=Path(temp);playlist=temp/'video.ffconcat';lines=['ffconcat version 1.0']
        for i,video in enumerate(videos):
            # Relative numeric links avoid ffconcat escaping/path-injection issues.
            link=temp/f'video_{i}.mp4';os.symlink(video,link)
            lines.append(f'file video_{i}.mp4')
        playlist.write_text('\n'.join(lines)+'\n')
        encoded=temp/'assembled.mp4'
        args=['ffmpeg','-y','-v','error','-f','concat','-safe','1','-i',str(playlist)]
        if audio:
            pcm=temp/'assembled.f32'
            with pcm.open('wb') as dest:
                for source in audios:
                    with source.open('rb') as src:shutil.copyfileobj(src,dest,1024*1024)
            args+=['-f','f32le','-ar',str(rate),'-ac',str(channels),'-i',str(pcm)]
        args+=['-map','0:v:0','-c:v','copy']
        if audio:args+=['-map','1:a:0','-c:a','alac','-sample_fmt','s32p']
        args+=['-video_track_timescale',str(fps.numerator),'-movflags','+faststart',str(encoded)]
        run(args)
        encoded_info=_info(encoded);expected=sum(row['output_frames'] for row in manifest['sources'])
        if encoded_info['frames']!=expected or encoded_info['fps']!=fps:
            raise ValueError('Assembly changed frame count or timing')
        packets=json.loads(run(['ffprobe','-v','error','-select_streams','v:0','-show_packets',
                               '-show_entries','packet=pts,duration','-of','json',encoded]))['packets']
        if len(packets)!=expected or any(p.get('pts')!=i*fps.denominator or p.get('duration')!=fps.denominator
                                        for i,p in enumerate(packets)):
            raise ValueError('Assembly introduced video timestamp gaps or overlaps')
        if audio:
            a=encoded_info['audio'];actual_samples=Fraction(a['duration_ts'])*Fraction(a['time_base'])*rate
            if actual_samples!=sum(row['audio_samples'] for row in manifest['sources']):
                raise ValueError('Assembly changed audio sample count')
        manifest.update(output_frames=expected,duration=float(Fraction(expected,1)/fps),
                        output_sha256=digest(encoded),output_bytes=encoded.stat().st_size)
        encoded.replace(output)
    atomic_json(output.with_suffix('.sources.json'),manifest)
    freed=_prune_segments(cache,active)
    atomic_json(output.with_suffix('.timings.json'),{'cache_directory':str(cache),'segments':cache_rows,
        'video_cache_hits':sum(row['video_cache_hit'] for row in cache_rows),'video_segments_built':sum(not row['video_cache_hit'] for row in cache_rows),
        'seconds':{'validation_and_matching':before_segments-started,'segments':after_segments-before_segments,
                   'mux_publish_cleanup':time.perf_counter()-after_segments,'total':time.perf_counter()-started},
        'obsolete_cache_bytes_removed':freed,'video_stream_copy':True})
    return reports[-1]
