"""Replay-only overlap fusion for historical version-2 seam reports."""
from collections import deque
from itertools import islice
import cv2
import numpy as np

def blend_pair(a,b,alpha,cfg):
    """Warp both sources toward intermediate geometry; gate unreliable pixels."""
    from .stitch import flow_pair
    f,back,fb,inside,photo=flow_pair(a,b)
    _,_,rb,rinside,rphoto=flow_pair(b,a)
    y,x=np.indices(a.shape[:2],dtype=np.float32)
    # Backward maps approximate inverse displacement toward the intermediate view.
    ax=x-alpha*f[:,:,0];ay=y-alpha*f[:,:,1]
    bx=x-(1-alpha)*back[:,:,0];by=y-(1-alpha)*back[:,:,1]
    wa=cv2.remap(a,ax,ay,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    wb=cv2.remap(b,bx,by,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    limit=cfg['maximum_photometric_error']
    va=(inside&(fb<cfg['maximum_fb_error'])&(photo<limit)).astype(np.float32)
    vb=(rinside&(rb<cfg['maximum_fb_error'])&(rphoto<limit)).astype(np.float32)
    va=cv2.remap(va,ax,ay,cv2.INTER_LINEAR);vb=cv2.remap(vb,bx,by,cv2.INTER_LINEAR)
    reliable=cv2.GaussianBlur(np.minimum(va,vb),(5,5),0)[:,:,None]
    mixed=(1-alpha)*wa.astype(np.float32)+alpha*wb.astype(np.float32)
    # No averaging of conflicting silhouettes in occlusions: choose one source.
    fallback=a if alpha<.5 else b
    return np.clip(np.rint(reliable*mixed+(1-reliable)*fallback),0,255).astype(np.uint8)


def overlap_frames(previous,current,report,cfg):
    from .stitch import iter_rgb
    count=report['blend_frames'];nominal=report['trim_frame']
    a=list(deque(iter_rgb(previous),maxlen=count))
    b=list(islice(iter_rgb(current),nominal))
    if len(a)!=count or len(b)!=nominal:raise ValueError('Overlap frames are missing')
    delta=report['alignment_offset_frames']
    for k,frame in enumerate(a):
        t=k/(count-1);alpha=t*t*(3-2*t)
        # Local temporal correction fades to zero by the NEW-content boundary.
        j=int(np.clip(nominal-count+k+round(delta*(1-alpha)),0,nominal-1))
        if k==0:yield frame
        elif k==count-1:yield b[-1]
        else:yield blend_pair(frame,b[j],alpha,cfg)
