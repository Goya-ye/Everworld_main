"""DashScope async API with durable submissions and ephemeral accelerated uploads."""
import hashlib
import json
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse
import requests
from PIL import Image
from .config import dashscope_key
from .store import atomic_json, read_json, digest
from .media import probe

class WanError(RuntimeError): pass

NO_SUBTITLES_INSTRUCTION='No subtitles or overlaid text.'
AUDIO_FADE_INSTRUCTION='Fade audio smoothly in and out at the clip boundaries; keep the picture continuous.'

def continuation_timing(duration, references):
    """Planner duration is NEW content; the provider also returns the prefix."""
    sources=[r for r in references if r.kind=='continuation']
    if len(sources)>1:raise ValueError('Exactly one reference_video must be the continuation source')
    overlap=sources[0].duration if sources else 0
    if sources and sources[0].media_type!='reference_video':
        raise ValueError('Exactly one reference_video must be the continuation source')
    if not isinstance(duration,int) or isinstance(duration,bool) or duration<2:
        raise ValueError('New-content duration must be integer >=2')
    if not 0<=overlap<=15 or abs(overlap-round(overlap))>1e-3:
        raise ValueError('Continuation duration must be a whole number of seconds')
    return {'version':2,'new_content_seconds':duration,'overlap_seconds':round(overlap),
            'output_seconds':duration+round(overlap)}


def continuation_prompt(prompt,references,duration=None):
    """Explicit extension intent for fresh preparations, using final media order.

    Reference-video transport alone does not designate extension. Keep this
    instruction case-independent; saved requests/tasks are never rewritten here.
    """
    sources=[ref for ref in references if ref.kind=='continuation']
    if not sources:return prompt
    if len(sources)!=1 or sources[0].media_type!='reference_video':
        raise ValueError('Exactly one reference_video must be the continuation source')
    instruction=(f'Extend [[{sources[0].artifact_id}]] forward in time, continuing after its final frame. '
                 'Preserve the opening camera position, orientation and framing, subject state and spatial relationships. '
                 'Continue the existing camera and subject motion smoothly into the subsequent actions.')
    if duration is not None:
        timing=continuation_timing(duration,references);overlap=timing['overlap_seconds']
        instruction+=(f' Return {timing["output_seconds"]} seconds TOTAL: retain the supplied {overlap}s video '
                      f'as output seconds 0-{overlap}, then add {duration}s of NEW content over output seconds '
                      f'{overlap}-{timing["output_seconds"]}. Preserve the reference prefix including its existing sound '
                      'when audio is enabled. All action timings below are relative to the NEW content unless explicitly '
                      'labelled output seconds. Begin new actions and new dialogue only after this prefix; '
                      'do not replay or move them into the reference interval.')
    instruction,_=resolve_reference_tokens(instruction,references)
    if instruction in prompt:return prompt
    prefix='Generate single shot.'
    if prompt.startswith(prefix):
        return prefix+'\n'+instruction+'\n'+prompt[len(prefix):].lstrip()
    return instruction+'\n'+prompt

class WanClient:
    def __init__(self,cfg):
        self.cfg=cfg;self.c=cfg['wan'];self.key=dashscope_key(cfg);self.http=requests.Session()
    @property
    def headers(self):
        return {'Authorization':'Bearer '+self.key,'Content-Type':'application/json',
                'X-DashScope-Async':'enable','X-DashScope-OssResourceResolve':'enable'}
    def _json(self,response):
        try: data=response.json()
        except ValueError: raise WanError(f'Non-JSON API response: HTTP {response.status_code}') from None
        if not response.ok: raise WanError(f"HTTP {response.status_code}: {data.get('code','unknown')} {data.get('message','')[:350]}".replace(self.key,'[REDACTED]'))
        return data
    def upload(self,path,cache_dir):
        p=Path(path);cache=Path(cache_dir);cache.mkdir(parents=True,exist_ok=True)
        h=digest(p); entry=cache/(h+'.json')
        if entry.exists():
            saved=read_json(entry)
            if saved['model']==self.c['model'] and saved['expires_at']>time.time()+3600: return saved['url']
        r=self.http.get(self.c['upload_policy_url'],params={'action':'getPolicy','model':self.c['model']},
                        headers={'Authorization':'Bearer '+self.key},timeout=30)
        policy=self._json(r)['data'];host=urlparse(policy['upload_host']).hostname
        if not host or not host.endswith('.aliyuncs.com') or '.oss-' not in host:
            raise WanError('Unexpected upload host')
        if p.stat().st_size>float(policy['max_file_size_mb'])*1024**2: raise WanError('Upload exceeds policy size')
        bucket=host.split('.oss-',1)[0]
        endpoints={'original':policy['upload_host'],'global':f'https://{bucket}.oss-accelerate.aliyuncs.com',
                   'overseas':f'https://{bucket}.oss-accelerate-overseas.aliyuncs.com'}
        failures=[]
        for route in self.c['upload_routes']:
            object_key=policy['upload_dir']+'/'+h+'-'+uuid.uuid4().hex[:8]+p.suffix
            data={'OSSAccessKeyId':policy['oss_access_key_id'],'Signature':policy['signature'],'policy':policy['policy'],
                  'x-oss-object-acl':policy['x_oss_object_acl'],'x-oss-forbid-overwrite':policy['x_oss_forbid_overwrite'],
                  'key':object_key,'success_action_status':'200'}
            try:
                start=time.monotonic()
                with p.open('rb') as f:
                    result=self.http.post(endpoints[route],data=data,files={'file':(p.name,f)},timeout=(20,180),allow_redirects=False)
                if result.status_code not in (200,204): failures.append(f'{route}: HTTP {result.status_code}');continue
                saved={'model':self.c['model'],'url':'oss://'+object_key,'expires_at':time.time()+48*3600,
                       'route':route,'sha256':h,'elapsed_seconds':time.monotonic()-start}
                atomic_json(entry,saved);return saved['url']
            except requests.RequestException as e: failures.append(f'{route}: {type(e).__name__}')
        raise WanError('All upload routes failed: '+', '.join(failures))

    def prepare(self,prompt,references,store,duration=None):
        duration=duration or self.c['duration']
        timing=continuation_timing(duration,references)
        prompt=continuation_prompt(prompt,references,duration)
        if NO_SUBTITLES_INSTRUCTION not in prompt:prompt=prompt.rstrip()+'\n'+NO_SUBTITLES_INSTRUCTION
        from .voices import audio_prompt, validate_voice_references, audio_info
        validate_voice_references(store,references,self.c['audio'])
        prompt=audio_prompt(prompt,references,self.c['audio'])
        duration=timing['output_seconds']
        if not isinstance(duration,int) or duration<2: raise ValueError('Duration must be integer >=2')
        if len(prompt)>20000: raise ValueError('Prompt too long; must not silently truncate')
        validate_references(references,self.c,duration)
        media=[]
        for ref in references:
            p=store.asset(ref.artifact_id)
            if ref.media_type=='reference_image':
                with Image.open(p) as im:
                    w,h=im.size
                    if min(w,h)<240 or max(w,h)>8000 or max(w,h)/min(w,h)>8: raise ValueError('Invalid Wan image dimensions')
                    if im.mode in ('RGBA','LA') or 'transparency' in im.info:
                        # Transport encoding only: preserve the original character sheet.
                        # Wan rejects alpha channels, so composite onto a neutral white matte.
                        rgba=im.convert('RGBA')
                        opaque=Image.alpha_composite(Image.new('RGBA',im.size,(255,255,255,255)),rgba).convert('RGB')
                        directory=store.root/'uploads'/'normalized';directory.mkdir(parents=True,exist_ok=True)
                        dest=directory/(ref.artifact_id+'.png');opaque.save(dest)
                        sha=store.put(dest,'wan_opaque_reference',[ref.artifact_id],{'matte':'white','operation':'alpha_composite'})
                        p=store.asset(sha)
                        if self.cfg.get('runtime',{}).get('cleanup_temporary_files',True):dest.unlink()
                        store.event('wan_reference_encoding',{'source_artifact_id':ref.artifact_id,'uploaded_artifact_id':sha})
                if p.stat().st_size>20*1024**2: raise ValueError('Image exceeds 20MB')
            elif ref.media_type=='reference_audio':
                m=audio_info(p)
                if abs(m['duration']-ref.duration)>0.1:raise ValueError('Reference audio duration metadata mismatch')
                if p.suffix.lower() not in ('.wav','.mp3') or p.stat().st_size>15*1024**2:
                    raise ValueError('Reference audio must be WAV/MP3 and at most 15MB')
            else:
                m=probe(p)
                if abs(m['duration']-ref.duration)>0.1: raise ValueError('Reference duration metadata mismatch')
                if not 1<=m['duration']<=15 or m['fps']<16 or min(m['width'],m['height'])<240 or max(m['width'],m['height'])>4096: raise ValueError('Invalid reference video format')
                if p.stat().st_size>100*1024**2: raise ValueError('Video exceeds 100MB')
            media.append({'type':ref.media_type,'url':self.upload(p,store.root/'uploads')})
        return {'model':self.c['model'],'input':{'prompt':prompt,'media':media},'parameters':{
            'resolution':self.c['resolution'],'ratio':self.c['ratio'],'duration':duration,
            'audio':self.c['audio'],'prompt_extend':self.c['prompt_extend']}}

    def generate(self,payload,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        request_path=directory/'wan_request.json';job_path=directory/'wan_job.json'
        fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
        if request_path.exists() and read_json(request_path)!=payload: raise WanError('Request changed; use a new attempt directory')
        atomic_json(request_path,payload)
        if job_path.exists():
            job=read_json(job_path)
            if not job.get('task_id'): raise WanError('Ambiguous prior submission; inspect job before retrying to avoid double billing')
            task_id=job['task_id']
        else:
            # A timeout after POST may still create a billable job. Never auto-resubmit.
            atomic_json(job_path,{'fingerprint':fingerprint,'state':'submitting','task_id':None})
            response=self.http.post(self.c['api_base']+'/services/aigc/video-generation/video-synthesis',json=payload,headers=self.headers,timeout=(20,90))
            data=self._json(response); output=data.get('output',data);task_id=output.get('task_id')
            if not task_id: raise WanError('Submission returned no task_id')
            atomic_json(job_path,{'fingerprint':fingerprint,'task_id':task_id,'state':'submitted','request_id':data.get('request_id')})
        output_path=directory/'generated.mp4'
        if output_path.exists(): return output_path
        deadline=time.monotonic()+self.c['timeout_seconds']
        while time.monotonic()<deadline:
            try:
                response=self.http.get(self.c['api_base']+'/tasks/'+task_id,headers={'Authorization':'Bearer '+self.key},timeout=30)
                if response.status_code==429 or response.status_code>=500:
                    time.sleep(self.c['poll_seconds']);continue
                data=self._json(response)
            except requests.RequestException: time.sleep(self.c['poll_seconds']);continue
            atomic_json(directory/'wan_response.json',data)
            out=data.get('output',data);status=out.get('task_status',out.get('status'))
            if status=='SUCCEEDED':
                result=self.http.get(out['video_url'],timeout=(20,180),stream=True);result.raise_for_status()
                tmp=output_path.with_suffix('.partial')
                with tmp.open('wb') as f:
                    for chunk in result.iter_content(1024*1024):f.write(chunk)
                probe(tmp);tmp.replace(output_path);return output_path
            if status in ('FAILED','CANCELED','UNKNOWN'): raise WanError(f'Wan task {status}: {out.get("code")} {out.get("message","")[:300]}')
            time.sleep(self.c['poll_seconds'])
        raise TimeoutError('Polling timed out; resume same attempt, do not resubmit')

def validate_references(refs,cfg,output_seconds,require_character=True,continuation=False,cross_scene=False):
    if len(refs)>min(cfg['reference_budget'],20): raise ValueError('Reference budget exceeded')
    counts={t:sum(r.media_type==t for r in refs) for t in ['reference_image','reference_video','reference_audio']}
    if counts['reference_image']>10 or counts['reference_video']>5 or counts['reference_audio']>5: raise ValueError('Provider reference count limit exceeded')
    import math
    if any(not math.isfinite(r.duration) or not 1<=r.duration<=15.05 for r in refs if r.media_type!='reference_image'):
        raise ValueError('Reference video/audio duration must be 1-15 seconds')
    audios=sum(r.duration for r in refs if r.media_type=='reference_audio')
    if audios>15+1e-6:raise ValueError('Reference audio duration budget exceeded (15 seconds total)')
    if counts['reference_audio'] and not cfg.get('audio',False):raise ValueError('Voice references require wan.audio: true')
    videos=sum(r.duration for r in refs if r.media_type=='reference_video')
    if videos>cfg['max_input_video_seconds']+1e-6 or videos+output_seconds>cfg['max_total_video_seconds']+1e-6: raise ValueError('Video duration budget exceeded')
    for kind,required in [('character',require_character),('continuation',continuation),('projection',cross_scene)]:
        n=sum(r.kind==kind for r in refs)
        if required and n!=1: raise ValueError(f'Exactly one {kind} reference required')
    for ref in refs:
        if ref.kind=='object_appearance' and ref.media_type!='reference_image':
            raise ValueError('Object appearance must be a reference_image')
        if (ref.kind=='voice') != (ref.media_type=='reference_audio'):
            raise ValueError('Voice references must use reference_audio; other kinds cannot use audio')
        if (ref.kind=='voice' and not ref.voice_character) or (ref.kind!='voice' and ref.voice_character is not None):
            raise ValueError('Only voice references must specify voice_character')
        if ref.kind in ('continuation','projection') and ref.media_type!='reference_video':
            raise ValueError(f'{ref.kind} must be a reference_video; a projection still image cannot replace camera-motion guidance')

def select_references(candidates,budget,continuation,cross_scene):
    required={'character'} | ({'continuation'} if continuation else set()) | ({'projection'} if cross_scene else set())
    selected=[]
    for kind in sorted(required):
        matches=[r for r in candidates if r.kind==kind]
        if len(matches)!=1: raise ValueError(f'Expected one {kind}')
        selected+=matches
    if len(selected)>budget:raise ValueError('Mandatory references exceed budget')
    # Brain provides priority; destination and transitions have sensible defaults.
    rest=[r for r in candidates if r.kind not in required]
    rest.sort(key=lambda r:r.priority,reverse=True)
    selected+=rest[:budget-len(selected)]
    return selected


def resolve_reference_tokens(prompt,refs):
    """Resolve stable artifact references only after the budget/ordering decision."""
    import re
    counts={'reference_image':0,'reference_video':0,'reference_audio':0};mapping={}
    for ref in refs:
        counts[ref.media_type]+=1
        label={'reference_image':'image ','reference_video':'video ','reference_audio':'audio '}[ref.media_type]
        mapping[ref.artifact_id]=label+str(counts[ref.media_type])
    def replace(match):
        sha=match.group(1)
        if sha not in mapping:raise ValueError('Prompt references an asset dropped by the reference budget')
        return mapping[sha]
    return re.sub(r'\[\[([a-f0-9]{64})\]\]',replace,prompt),mapping
