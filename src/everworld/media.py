import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

def run(args):
    p=subprocess.run([str(x) for x in args],capture_output=True,text=True)
    if p.returncode: raise RuntimeError(p.stderr[-2000:])
    return p.stdout

def probe(path):
    d=json.loads(run(['ffprobe','-v','error','-show_format','-show_streams','-of','json',path]))
    s=next(s for s in d['streams'] if s['codec_type']=='video')
    a,b=map(float,s['avg_frame_rate'].split('/'))
    return {'width':s['width'],'height':s['height'],'fps':a/b if b else 0,
            'duration':float(d['format']['duration']),'audio':any(s['codec_type']=='audio' for s in d['streams'])}

def extract_frames(video, directory, fps=2, all_frames=False):
    if not all_frames and (isinstance(fps,bool) or not np.isfinite(fps) or fps<=0):
        raise ValueError('Sampling fps must be finite and positive')
    out=Path(directory);out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(video)); native=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(native) or native<=0:
        cap.release();raise ValueError('Unreadable video')
    # Select the nearest source frame at each sampling time. A rounded fixed
    # stride drifts (30 / round(30 / 4) = 3.75 fps rather than 4 fps).
    rate=native if all_frames else min(float(fps),native)
    rows=[]; i=0; sample_index=0; next_index=0; last=None
    while True:
        ok,bgr=cap.read()
        if not ok: break
        last=bgr
        if i==next_index:
            p=out/f'{i:08d}.jpg';cv2.imwrite(str(p),bgr,[cv2.IMWRITE_JPEG_QUALITY,95])
            rows.append({'path':str(p),'index':i,'timestamp':i/native})
            sample_index+=1;next_index=round(sample_index*native/rate)
        i+=1
    cap.release()
    if last is not None and (not rows or rows[-1]['index']!=i-1):
        p=out/f'{i-1:08d}.jpg'; cv2.imwrite(str(p),last,[cv2.IMWRITE_JPEG_QUALITY,95])
        rows.append({'path':str(p),'index':i-1,'timestamp':(i-1)/native})
    return rows

def tail(video, output, seconds=1, audio=False):
    info=probe(video)
    if info['duration']<seconds: raise ValueError('Video shorter than requested continuation')
    sound=(['-map','0:a:0','-af',f'apad,atrim=duration={seconds}',
            '-c:a','aac','-b:a','192k'] if audio and info['audio'] else ['-an'])
    run(['ffmpeg','-y','-v','error','-sseof',f'-{seconds}','-i',video,'-t',seconds,'-map','0:v:0',
         # Container audio can extend beyond the last video frame. Pad the final
         # image if necessary so frame quantization cannot produce a 23-frame tail.
         '-vf',f'fps=24,tpad=stop_mode=clone:stop_duration={seconds}',
         '-frames:v',round(seconds*24),'-c:v','libx264','-pix_fmt','yuv420p',*sound,output])
    return Path(output)

def contact_sheet(rows, output, columns=4, cell=(320,210)):
    if not rows: raise ValueError('No frames for contact sheet')
    canvas=Image.new('RGB',(columns*cell[0],((len(rows)+columns-1)//columns)*cell[1]),'white')
    draw=ImageDraw.Draw(canvas)
    for i,row in enumerate(rows):
        im=Image.open(row['path']).convert('RGB');im.thumbnail((cell[0],cell[1]-25))
        x=(i%columns)*cell[0];y=(i//columns)*cell[1]
        canvas.paste(im,(x,y));draw.text((x+4,y+cell[1]-23),str(row.get('id',row.get('index',i))),fill='black')
    canvas.save(output);return Path(output)

def encode_frames(frames, output, fps):
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    iterator=iter(frames); first=next(iterator); h,w=first.shape[:2]
    p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
        '-r',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',str(output)],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        p.stdin.write(np.ascontiguousarray(first,dtype=np.uint8).tobytes())
        for frame in iterator: p.stdin.write(np.ascontiguousarray(frame,dtype=np.uint8).tobytes())
        p.stdin.close();error=p.stderr.read();code=p.wait()
        if code: raise RuntimeError(error.decode()[-2000:])
    finally:
        if p.poll() is None: p.kill();p.wait()
    return output
