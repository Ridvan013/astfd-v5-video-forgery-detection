"""Pixel-level confusion counts; empty positive denominators are reported blank."""
import numpy as np


def counts(pred, truth):
    p=pred.astype(bool); t=truth.astype(bool)
    tp=int(np.count_nonzero(p&t)); fp=int(np.count_nonzero(p&~t)); fn=int(np.count_nonzero(~p&t))
    return np.array([tp,fp,fn,p.size-tp-fp-fn],dtype=np.int64)


def metrics(c):
    tp,fp,fn,tn=map(int,c)
    ratio=lambda a,b: a/b if b else None
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),iou=ratio(tp,tp+fp+fn),fpr=ratio(fp,fp+tn))
