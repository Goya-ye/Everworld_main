"""Original-source assembly: frame-accurate seams and lossless video/audio encoding."""
import cv2
from pathlib import Path
import json
import tempfile
import hashlib,shutil,time,os
import fcntl
from fractions import Fraction
from .media import run
from .store import atomic_json,read_json,digest

def iter_rgb(path):
    cap=cv2.VideoCapture(str(path))
    try:
        while True:
            ok,bgr=cap.read()
            if not ok:break
            yield cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    finally:cap.release()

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


def _read_report(path,current,previous,fps):
    if not path.is_file():raise ValueError('Missing saved seam decision: '+str(path))
    report=read_json(path)
    if report.get('version')!=3 or report.get('algorithm')!='ssim_direct_join_v1':
        raise ValueError('Unsupported saved seam format; expected an SSIM direct-join report')
    import math
    saved_fps=report.get('fps')
    if not isinstance(saved_fps,(int,float)) or not math.isfinite(saved_fps) or abs(saved_fps-float(fps))>1e-6:
        raise ValueError('Saved seam FPS differs from original')
    for key,source in [('current_sha256',current),('previous_original_sha256',previous)]:
        if report.get(key)!=digest(source):raise ValueError('Saved seam source changed: '+str(source))
    frame=report.get('match_frame');bounds=report.get('candidate_frame_bounds',[])
    interval=report.get('search_seconds',[])
    if (type(frame) is not int or frame<0 or report.get('trim_frame')!=frame+1 or report.get('blend_frames')!=0 or
        len(bounds)!=2 or not all(type(v) is int for v in bounds) or not 0<=bounds[0]<=frame<=bounds[1] or
        len(interval)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in interval) or
        not interval[0]-1e-8<=frame/float(fps)<=interval[1]+1e-8):
        raise ValueError('Invalid saved SSIM seam decision')
    return report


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


def _video_segment(source,start,path,info):
    count=info['frames']-start
    run(['ffmpeg','-y','-v','error','-filter_complex_threads','1','-threads','2','-i',str(source),
         '-filter_complex',f'[0:v]trim=start_frame={start}:end_frame={info["frames"]},setpts=PTS-STARTPTS[v]',
         '-map','[v]','-an','-c:v','libx264','-qp','0','-preset','fast',
         '-threads','4','-bf','0','-pix_fmt','yuv420p','-r',str(info['fps']),'-fps_mode','cfr',
         '-video_track_timescale',str(info['fps'].numerator),str(path)])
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
            from .seam import match_overlap
            contract_path=source.parent/'continuation_timing.json'
            if not contract_path.is_file():
                raise ValueError('Missing continuation timing contract: '+str(contract_path))
            contract=read_json(contract_path)
            if contract['version']!=2 or contract['overlap_seconds']<=0:
                raise ValueError('Invalid continuation timing contract')
            from .tail_trim import provider_frame_count
            provider_frames=provider_frame_count(source,infos[i])
            if abs(provider_frames/float(fps)-contract['output_seconds'])>1/float(fps):
                raise ValueError('Generated duration differs from the saved continuation timing contract')
            report=match_overlap(sources[i-1],source,cfg,float(fps),contract['overlap_seconds'],
                                 subject_mask=subject_mask,subject_frame_index=subject_frame_index)
            atomic_json(output.parent/'stitch_report.json',report)
        starts.append(report['match_frame']+1);reports.append(report)
    if any(start>=info['frames'] for start,info in zip(starts,infos)):
        raise ValueError('Continuation contains no new frames')
    output.parent.mkdir(parents=True,exist_ok=True)
    manifest={'schema_version':2,'assembly':'original_sources_lossless','video_codec':'h264',
              'video_encoding':'libx264 qp=0 yuv420p; SSIM joins preserve all retained pixels',
              'audio_encoding':'alac, 24-bit PCM' if audio else None,'fps':str(fps),'sources':[]}
    cache=Path(cache_directory) if cache_directory is not None else history[0].parent/'.stitch_segments'
    cache=cache.resolve();cache.mkdir(parents=True,exist_ok=True)
    hashes=[digest(p) for p in sources];active=set();videos=[];audios=[];cache_rows=[]
    before_segments=time.perf_counter()
    for i,(source,info,start) in enumerate(zip(sources,infos,starts)):
        tick=time.perf_counter();count=info['frames']-start
        signature={'version':3,'kind':'video','source_sha256':hashes[i],
                   'start_frame':start,'frames':count,
                   'format':{k:str(info[k]) for k in ('fps','width','height','pix_fmt')},
                   'encoding':'libx264 qp0 fast bf0 yuv420p; timebase=1/fps.numerator'}
        video,key,hit=_cached_segment(cache,signature,'video.mp4',
            lambda path:_video_segment(source,start,path,info))
        active.add(key);videos.append(video)
        row={'path':str(source.resolve()),'sha256':hashes[i],'start_frame':start,'source_frames':info['frames'],
             'output_frames':count,'video_cache_key':key}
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
