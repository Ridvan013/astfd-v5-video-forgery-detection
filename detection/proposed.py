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


def complete_regions(curr, base, e, ablation):
    """Complete compact panel candidates only with contextual seed support."""
    if ablation=='text': return base
    h,w=curr.shape
    edges=cv2.Canny(cv2.GaussianBlur(curr,(3,3),0),35,100)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    out=base.copy()
    for c in contours:
        area=cv2.contourArea(c)
        if not .001*h*w <= area <= .12*h*w: continue
        hull=cv2.convexHull(c)
        poly=cv2.approxPolyDP(hull,.025*cv2.arcLength(hull,True),True)
        if not 4 <= len(poly) <= 6: continue
        a,b=cv2.minAreaRect(hull)[1]
        if min(a,b)<12 or max(a,b)/min(a,b)>8 or area/(a*b+1e-6)<.65: continue
        x,y,ww,hh=cv2.boundingRect(poly)
        if x<2 or y<2 or x+ww>=w-2 or y+hh>=h-2: continue
        mask=np.zeros((hh,ww),np.uint8)
        cv2.fillConvexPoly(mask,poly-np.array([[[x,y]]],np.int32),1)
        inside=mask.astype(bool)
        eroded=cv2.erode(mask,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        if not eroded.any(): continue
        density=float((e[y:y+hh,x:x+ww][eroded]>.30).mean())
        if density<.06: continue
        pad=8; x0=max(0,x-pad); y0=max(0,y-pad); x1=min(w,x+ww+pad); y1=min(h,y+hh+pad)
        ring=np.ones((y1-y0,x1-x0),bool)
        ring[y-y0:y-y0+hh,x-x0:x-x0+ww]=False
        context=e[y0:y1,x0:x1][ring]
        if context.size==0 or density<1.5*float((context>.30).mean())+.025: continue
        strength=min(.65,.22+1.2*density)
        region=out[y:y+hh,x:x+ww]
        region[inside]=np.maximum(region[inside],strength)
    return out


class ASTFD:
    """V5: retain V4 and add contextual temporal quietness evidence."""
    def __init__(self, ablation='none'):
        self.ablation=ablation
        self.reset()

    def reset(self):
        self.history=self.location=self.deviation=None

    def step(self, curr, maps, matrix, valid, confidence, dt):
        e,d,s,n=(maps[k] for k in ('ela','stc','ssim','noise'))
        # Default ELA .30 maps to ASTFD .24.
        anchor=.8*e
        seeds=(e>=.30).astype(np.float32)
        density=box(seeds,31)
        neighbourhood=np.clip(density/.12,0,1)
        ce=e if self.ablation=='context' else contextual(e)
        cd,cs=(d,s) if self.ablation=='context' else (contextual(d,True),contextual(s))
        texture=text_prior(curr)
        rt=valid.astype(np.float32)*float(np.clip(confidence,0,1))
        rn=1-.85*box(texture,31)
        if self.ablation=='weights':
            rt=valid.astype(np.float32); rn=np.ones_like(e)
        support=.10*ce+.04*rn*n+.05*rt*np.maximum(cd,cs)
        if self.ablation!='text':
            support*=.5+.5*texture
        extra=neighbourhood*np.clip((e-.12)/.18,0,1)*support
        weak=np.minimum(anchor+extra,1)
        panel=complete_regions(curr,np.zeros_like(e),e,self.ablation)
        proposed=np.maximum(weak,.85*panel)
        growth=np.maximum(proposed-anchor,0).astype(np.float32)
        if self.history is None or confidence<.35:
            self.history=growth.copy()
            self.location=growth.copy()
            self.deviation=np.full_like(growth,.04)
            peak=np.zeros_like(growth)
        else:
            prev=warp(self.history,matrix)
            loc=warp(self.location,matrix); dev=warp(self.deviation,matrix)
            delta=growth-loc
            z=np.maximum(delta,0)/(1.4826*dev+.03)
            peak=np.where(valid,z/(z+3),0)
            alpha=1-np.exp(-dt/2.)
            clip=3*(dev+.03)
            self.location=np.where(valid,loc+alpha*np.clip(delta,-clip,clip),growth)
            self.deviation=np.where(valid,(1-alpha)*dev+alpha*np.minimum(np.abs(delta),clip),.04)
            decay=np.exp(-dt/.6)
            self.history=np.where(valid,decay*prev+(1-decay)*growth,growth)
        persistence=np.ones_like(growth) if self.ablation=='persistence' else np.clip(self.history/.08,0,1)
        if self.ablation=='peak': peak=np.zeros_like(growth)
        # Current evidence is required: history cannot create a ghost.
        factor=np.clip(.65+.35*persistence+.10*peak,0,1)
        score=anchor+factor*growth
        # Independent low-change evidence can detect overlays missed by ELA.
        # Default ASTFD threshold .24 corresponds to quietness .22.
        if self.ablation != "quiet" and "quiet" in maps:
            score=np.maximum(score, (.24/.22)*maps["quiet"])
        return np.clip(score,0,1).astype(np.float32)


def binary(score, threshold, refine=False):
    mask=(score>=threshold).astype(np.uint8)*255
    if refine:
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
        keep=stats[:,cv2.CC_STAT_AREA]>=24; keep[0]=False
        mask=keep[labels].astype(np.uint8)*255
    return mask
