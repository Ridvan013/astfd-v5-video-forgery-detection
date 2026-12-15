"""ASTFD: contextual, peak-aware and motion-aligned evidence accumulation."""
import cv2
import numpy as np
from .features import box, warp, text_prior


def contextual(x, two_sided=False):
    """Compare inner square to surrounding annulus (non-overlapping)."""
    inner, outer = 15, 61
    n, m = inner**2, outer**2
    mu=box(x,inner)
    ref=(m*box(x,outer)-n*mu)/(m-n)
    second=(m*box(x*x,outer)-n*box(x*x,inner))/(m-n)
    sd=np.sqrt(np.maximum(second-ref*ref,0))
    delta=mu-ref
    if two_sided:
        delta=np.abs(delta)
    z=np.maximum(delta,0)/(sd+.025)
    return (z/(z+2)).astype(np.float32)


class ASTFD:
    def __init__(self, ablation='none'):
        self.ablation=ablation
        self.history=None
        self.location=None
        self.deviation=None

    def reset(self):
        self.history=self.location=self.deviation=None

    def step(self, curr, maps, matrix, valid, confidence, dt):
        e,d,s,n=(maps[k] for k in ('ela','stc','ssim','noise'))
        if self.ablation=='context':
            ce,cd,cs,cn=e,d,s,n
        else:
            # Absolute evidence is retained alongside local contrast. A persistent
            # sign may have almost no inter-frame structural residual.
            ce=.70*e+.30*contextual(e,True)
            cn=.70*n+.30*contextual(n,False)
            cd,cs=contextual(d,True),contextual(s,False)
        texture=text_prior(curr)
        re=1/(1+box(e,61))
        rt=float(np.clip(confidence,0,1))*valid.astype(np.float32)
        if self.ablation=='weights':
            re=np.ones_like(e); rt=valid.astype(np.float32)
        # Compression and noise are alternative spatial forensic cues.
        # Temporal support can strengthen spatial evidence, but its absence
        # cannot veto a static manipulation. Correlated temporal cues are pooled.
        a,b=re*ce,cn
        spatial=.80*np.maximum(a,b)+.20*np.minimum(a,b)
        temporal_support=np.maximum(cd,cs)*rt
        base=np.clip(spatial+.30*(1-spatial)*spatial*temporal_support,0,1)
        if self.ablation!='text':
            base*=.85+.15*texture
        # Past-only exponentially weighted robust location / absolute deviation.
        # Positive excursions over the tracked historical distribution are peaks.
        if self.history is None or confidence < .35:
            self.location=base.copy(); self.deviation=np.full_like(base,.04)
            self.history=base.copy()
            peak=np.zeros_like(base)
        else:
            loc=warp(self.location,matrix); dev=warp(self.deviation,matrix)
            prev=warp(self.history,matrix)
            z=np.maximum(base-loc,0)/(1.4826*dev+.03)
            peak=np.where(valid,z/(z+3),0)
            # clipped update prevents short peaks from instantly raising reference.
            alpha=1-np.exp(-dt/2.)
            delta=base-loc
            clip=3*(dev+.03)
            self.location=np.where(valid,loc+alpha*np.clip(delta,-clip,clip),base)
            self.deviation=np.where(valid,(1-alpha)*dev+alpha*np.minimum(np.abs(delta),clip),.04)
            decay=np.exp(-dt/.6)
            self.history=np.where(valid,decay*prev+(1-decay)*base,base)
        if self.ablation=='peak':
            peak=np.zeros_like(base)
        persistence=base if self.ablation=='persistence' else self.history
        # Continuous evidence remains possible even without temporal peaks.
        score=.55*base+.35*persistence+.10*peak
        return np.clip(score,0,1).astype(np.float32)


def binary(score, threshold, refine=False):
    mask=(score>=threshold).astype(np.uint8)*255
    if refine:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
        keep=stats[:,cv2.CC_STAT_AREA]>=24; keep[0]=False
        mask=keep[labels].astype(np.uint8)*255
    return mask
