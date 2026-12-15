"""Blind frame features. No source video, manual ROI, or label access."""
import cv2
import numpy as np

EPS = 1e-6


def box(x, size):
    return cv2.blur(x.astype(np.float32), (size, size))


def haar_denoise(x):
    """One-level orthonormal Haar transform; universal soft threshold."""
    h, w = x.shape
    p = np.pad(x, ((0, h % 2), (0, w % 2)), mode='edge')
    a, b, c, d = p[::2, ::2], p[::2, 1::2], p[1::2, ::2], p[1::2, 1::2]
    ll = (a+b+c+d)/2
    lh, hl, hh = (a-b+c-d)/2, (a+b-c-d)/2, (a-b-c+d)/2
    sigma = np.median(np.abs(hh))/.6745
    lam = sigma*np.sqrt(2*np.log(max(x.size, 2)))
    lh, hl, hh = [np.sign(q)*np.maximum(np.abs(q)-lam, 0) for q in (lh, hl, hh)]
    out = np.empty_like(p)
    out[::2, ::2] = (ll+lh+hl+hh)/2
    out[::2, 1::2] = (ll-lh+hl-hh)/2
    out[1::2, ::2] = (ll+lh-hl-hh)/2
    out[1::2, 1::2] = (ll-lh-hl+hh)/2
    return np.maximum(out[:h, :w], 0)


def ela(frame, quality=90):
    """JPEG residual + Haar soft threshold (Jeronymo-inspired adaptation)."""
    ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if dec is None:
        raise RuntimeError('JPEG decoding failed')
    error = cv2.absdiff(frame, dec).mean(axis=2).astype(np.float32)/255
    return np.clip(box(haar_denoise(error), 9)/.06, 0, 1)


def gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def align(prev, curr):
    """Sparse LK + robust partial affine; matrix maps previous to current."""
    h, w = curr.shape
    identity = np.array([[1,0,0],[0,1,0]], dtype=np.float32)
    if prev is None:
        return curr, identity, np.zeros_like(curr, dtype=bool), 0.
    p = cv2.goodFeaturesToTrack(prev, 600, .01, 8)
    matrix, confidence = identity, 0.
    if p is not None and len(p) >= 8:
        q, status, _ = cv2.calcOpticalFlowPyrLK(prev, curr, p, None)
        if q is not None and status is not None:
            back, status2, _ = cv2.calcOpticalFlowPyrLK(curr, prev, q, None)
            if back is not None and status2 is not None:
                good = (status.ravel()==1) & (status2.ravel()==1) & (np.linalg.norm(back-p,axis=2).ravel()<1.5)
                if good.sum() >= 8:
                    m, inliers = cv2.estimateAffinePartial2D(p[good], q[good], method=cv2.RANSAC, ransacReprojThreshold=2.5)
                    if m is not None and inliers is not None and np.isfinite(m).all():
                        scale = np.linalg.norm(m[:,0])
                        if .8 < scale < 1.25 and np.linalg.norm(m[:,2]) < .4*max(w,h):
                            matrix = m.astype(np.float32)
                            confidence = float(inliers.mean()*min(1, good.sum()/60))
    warped = cv2.warpAffine(prev, matrix, (w,h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpAffine(np.ones_like(prev), matrix, (w,h), flags=cv2.INTER_NEAREST).astype(np.uint8)
    valid = cv2.erode(valid, np.ones((13,13),np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)>0
    return warped, matrix, valid, confidence


def warp(x, matrix):
    h,w=x.shape
    return cv2.warpAffine(x, matrix, (w,h), flags=cv2.INTER_LINEAR)


def temporal(curr, aligned, valid, dt):
    """Motion-compensated temporal derivative; local high residual baseline."""
    diff = np.abs(curr.astype(np.float32)-aligned.astype(np.float32))/255
    rate = box(diff, 9)/max(dt, 1e-3)
    return np.where(valid, np.clip(rate/.9,0,1),0).astype(np.float32)


def local_ssim(curr, aligned, valid):
    """Wang et al. SSIM formula, Gaussian windows at two scales."""
    a, b = curr.astype(np.float32)/255, aligned.astype(np.float32)/255
    maps=[]
    for k,sigma in [(11,1.5),(21,3.)]:
        g=lambda x: cv2.GaussianBlur(x,(k,k),sigma)
        ma,mb=g(a),g(b)
        va,vb=np.maximum(g(a*a)-ma*ma,0),np.maximum(g(b*b)-mb*mb,0)
        cov=g(a*b)-ma*mb
        ss=((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))
        maps.append(np.clip((1-ss)/2,0,1))
    valid = cv2.erode(valid.astype(np.uint8), np.ones((21,21),np.uint8), borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    return np.where(valid, np.mean(maps,axis=0),0).astype(np.float32)


def noise_inconsistency(curr, block=16):
    """Mahdian–Saic-inspired Haar HH block MAD, two-sided local contrast."""
    x=curr.astype(np.float32)/255
    h,w=x.shape
    ph=(-h)%(2*block); pw=(-w)%(2*block)
    p=np.pad(x,((0,ph),(0,pw)),mode='edge')
    hh=(p[::2,::2]-p[::2,1::2]-p[1::2,::2]+p[1::2,1::2])/2
    bh,bw=hh.shape[0]//block,hh.shape[1]//block
    blocks=hh.reshape(bh,block,bw,block).transpose(0,2,1,3)
    sig=np.median(np.abs(blocks),axis=(2,3)).astype(np.float32)/.6745
    ref=cv2.medianBlur(sig,5) if min(sig.shape)>=5 else np.full_like(sig,np.median(sig))
    score=np.clip(np.abs(np.log((sig+.003)/(ref+.003)))/2,0,1)
    return cv2.resize(score,(p.shape[1],p.shape[0]),interpolation=cv2.INTER_NEAREST)[:h,:w]


def text_prior(curr):
    """Soft text-likeness: local edge density and both gradient orientations.
    Not OCR or a learned text detector; textured objects may also respond.
    """
    x=curr.astype(np.float32)/255
    gx=np.abs(cv2.Sobel(x,cv2.CV_32F,1,0,ksize=3))/4
    gy=np.abs(cv2.Sobel(x,cv2.CV_32F,0,1,ksize=3))/4
    density=box(((gx+gy)>.12).astype(np.float32),21)
    ax,ay=box(gx,21),box(gy,21)
    balance=2*np.minimum(ax,ay)/(ax+ay+EPS)
    return np.clip(density/.25,0,1)*np.sqrt(balance)


#temporal bidirectional

def temporal_bidirectional(curr, aligned, valid, dt):
    """Two-sided contextual temporal residual baseline.

    Detects unusually high and low motion-compensated
    temporal variation relative to surrounding pixels.
    """
    diff = np.abs(
        curr.astype(np.float32) -
        aligned.astype(np.float32)
    ) / 255.0

    rate = diff / max(dt, 1e-3)

    inner, outer = 15, 61

    n = inner ** 2
    m = outer ** 2

    local = box(rate, inner)

    ring = (
        m * box(rate, outer) -
        n * local
    ) / (m - n)

    ring = np.maximum(ring, 0)

    second = (
        m * box(rate * rate, outer) -
        n * box(rate * rate, inner)
    ) / (m - n)

    sd = np.sqrt(
        np.maximum(second - ring * ring, 0)
    )

    high = np.maximum(local - ring, 0)
    low = np.maximum(ring - local, 0)

    anomaly = np.maximum(high, low)

    z = anomaly / (sd + 0.025)

    score = z / (z + 2.0)

    safe = cv2.erode(
        valid.astype(np.uint8),
        np.ones((outer, outer), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    ) > 0

    return np.where(
        safe, np.clip(score, 0, 1), 0
    ).astype(np.float32)