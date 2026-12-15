"""CLI for blind detection, development evaluation and validation calibration."""
import argparse
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from .engine import Detector, METHODS, DEFAULTS
from .proposed import binary
from .utils import ROOT, discover_videos, open_video, metadata, check_set
from .evaluate import counts, metrics


def csv_write(path, rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f'Cannot write {path}')


def sample_stream(path, mask_path, stride, max_samples):
    """Masks only yielded for evaluation, never passed to Detector."""
    with ExitStack() as stack:
        cap=open_video(path);stack.callback(cap.release)
        mask=open_video(mask_path) if mask_path else None
        if mask is not None: stack.callback(mask.release)
        i=0; n=0
        while True:
            ok=cap.grab(); mk=mask.grab() if mask is not None else ok
            if ok != mk: raise RuntimeError('Video/mask decoding length mismatch')
            if not ok: break
            if i%stride==0:
                ok,frame=cap.retrieve()
                if not ok: raise RuntimeError(f'Frame decode failed at {i}')
                truth=None
                if mask is not None:
                    ok,k=mask.retrieve()
                    if not ok: raise RuntimeError(f'Mask decode failed at {i}')
                    k=cv2.cvtColor(k,cv2.COLOR_BGR2GRAY) if k.ndim==3 else k
                    if k.shape!=frame.shape[:2] or np.any((k!=0)&(k!=255)):
                        raise RuntimeError(f'Nonbinary or misaligned mask at {i}')
                    truth=k==255
                yield i,frame,truth
                n+=1
                if max_samples and n>=max_samples: break
            i+=1


def run_one(path, mask_path, out, args, thresholds, source, name, calibration=None):
    w,h,fps,n=metadata(path)
    if min(w,h,fps,n)<=0: raise ValueError(f'Invalid metadata: {path}')
    scale=min(1,args.max_side/max(w,h)) if args.max_side else 1.
    size=(max(1,round(w*scale)),max(1,round(h*scale)))
    detector=Detector(args.methods,args.ablation)
    totals={m:np.zeros(4,dtype=np.int64) for m in args.methods}
    frame_rows=[]; processed=0; inference_seconds=0.; last_preview=None
    out.mkdir(parents=True,exist_ok=True)
    preview_target=(min((n-1)//args.stride,args.max_samples-1) if args.max_samples else (n-1)//args.stride)//2
    with ExitStack() as stack:
        writers={}
        if args.save_masks and calibration is None:
            for m in args.methods:
                writer=cv2.VideoWriter(str(out/f'{m}_mask.mkv'),cv2.VideoWriter_fourcc(*'FFV1'),fps/args.stride,(w,h),False)
                if not writer.isOpened(): raise RuntimeError('FFV1 output unavailable; rerun without --save-masks')
                stack.callback(writer.release);writers[m]=writer
        for idx,frame,truth in sample_stream(path,mask_path,args.stride,args.max_samples):
            small=cv2.resize(frame,size,interpolation=cv2.INTER_AREA) if scale<1 else frame
            start=time.perf_counter()
            scores=detector.step(small,args.stride/fps)
            inference_seconds+=time.perf_counter()-start
            if truth is None and source=='original': truth=np.zeros((h,w),bool)
            selected=processed==preview_target
            if selected and calibration is None:
                write_png(out/'input.png',frame)
                if truth is not None: write_png(out/'ground_truth.png',truth.astype(np.uint8)*255)
            for method,score in scores.items():
                if score.shape!=(h,w): score=cv2.resize(score,(w,h),interpolation=cv2.INTER_LINEAR)
                if calibration is not None:
                    for j,t in enumerate(calibration['grid']):
                        # Exact threshold/morphology used in evaluation.
                        calibration['counts'][method][j]+=counts(binary(score,t,method=='astfd' and args.ablation!='refine'),truth)
                    continue
                pred=binary(score,thresholds[method],method=='astfd' and args.ablation!='refine')
                if truth is not None:
                    c=counts(pred,truth);totals[method]+=c
                    frame_rows.append(dict(frame=idx,time_s=idx/fps,method=method,**metrics(c)))
                if method in writers: writers[method].write(pred)
                if selected:
                    heat=cv2.applyColorMap(np.round(np.clip(score,0,1)*255).astype(np.uint8),cv2.COLORMAP_JET)
                    write_png(out/f'{method}_heatmap.png',heat)
                    write_png(out/f'{method}_predicted.png',pred)
                    write_png(out/f'{method}_overlay.png',cv2.addWeighted(frame,.7,heat,.3,0))
            if selected: last_preview=idx
            processed+=1
        if not processed: raise RuntimeError(f'No frames decoded: {path}')
        expected=(n-1)//args.stride+1
        if args.max_samples: expected=min(expected,args.max_samples)
        if processed!=expected: raise RuntimeError(f'Unexpected decoded sample count: {processed} != {expected}')
    info=dict(video=name,source=source,samples=processed,stride=args.stride,processing_size=list(size),native_size=[w,h],fps=fps,preview_frame=last_preview,inference_seconds=inference_seconds,thresholds=thresholds,ablation=args.ablation)
    if calibration is None:
        (out/'run.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        csv_write(out/'frame_metrics.csv',frame_rows)
    print(f'{name}/{source}: {processed} samples, {inference_seconds:.2f}s feature inference',flush=True)
    return [dict(video=name,source=source,method=m,samples=processed,**metrics(c)) for m,c in totals.items()] if source!='external' else []


def select_sets(dataset,names):
    if names==['all']: return list(dataset)
    unknown=set(names)-set(dataset)
    if unknown: raise ValueError(f'Unknown videos: {sorted(unknown)}')
    if len(set(names))!=len(names): raise ValueError('Duplicate video IDs')
    return names


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['inspect','evaluate','calibrate','detect','ablate'])
    p.add_argument('--video',nargs='+',default=['all'],help='Dataset stems, space separated')
    p.add_argument('--input',type=Path,help='Standalone video for blind detection')
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'detection_results')
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--stride',type=int,default=5,help='1 = every frame; 5 = every fifth frame')
    p.add_argument('--max-side',type=int,default=720,help='0 = native resolution; default 720 pixels on long side')
    p.add_argument('--max-samples',type=int,default=0,help='0 = whole video; positive = truncated smoke test')
    p.add_argument('--save-masks',action='store_true',help='Write lossless masks at sampled FPS')
    p.add_argument('--thresholds',type=Path,help='Calibration JSON')
    p.add_argument('--ablation',choices=['none','context','peak','weights','text','persistence','refine','quiet'],default='none')
    p.add_argument('--split',choices=['development','validation','test'],default='development')
    p.add_argument('--splits',type=Path,help='JSON with disjoint development/validation/test ID lists')
    args=p.parse_args()
    cv2.setNumThreads(2)
    if args.stride<1 or args.max_samples<0 or args.max_side<0 or 0<args.max_side<64: p.error('Invalid sampling or size')
    if len(set(args.methods))!=len(args.methods): p.error('Duplicate methods')
    args.out.mkdir(parents=True,exist_ok=True)
    thresholds=DEFAULTS.copy()
    if args.thresholds:
        config=json.loads(args.thresholds.read_text(encoding='utf-8'))
        if config['stride']!=args.stride or config['max_side']!=args.max_side: p.error('Calibration sampling/size must match evaluation')
        if not set(args.methods).issubset(config['thresholds']): p.error('Missing calibrated method thresholds')
        thresholds.update(config['thresholds'])
        if any(not 0<t<=1 for t in thresholds.values()): p.error('Invalid threshold')
    if args.action=='detect':
        if not args.input: p.error('--input required')
        run_one(args.input,None,args.out/args.input.stem,args,thresholds,'external',args.input.stem)
        return
    dataset=discover_videos(args.root)
    if not dataset: p.error('No complete dataset sets found')
    names=select_sets(dataset,args.video)
    if args.splits:
        splits=json.loads(args.splits.read_text(encoding='utf-8'))
        groups=[splits[k] for k in ['development','validation','test']]
        flat=[x for group in groups for x in group]
        if len(flat)!=len(set(flat)) or not set(flat).issubset(dataset): p.error('Overlapping or unknown split IDs')
        names=select_sets(dataset,splits[args.split] if args.video==['all'] else args.video)
        if not set(names).issubset(splits[args.split]): p.error('Requested videos outside selected split')
    if not names: p.error('Empty split')
    if args.action=='inspect':
        rows=[]
        for name in names:
            paths=dataset[name];w,h,fps,n=check_set(paths)
            active=0;decoded=0
            for _,_,truth in sample_stream(paths[1],paths[2],1,0):
                active+=int(truth.any());decoded+=1
            passed=min(w,h)>=512 and n/fps>=15 and active/fps>=5 and decoded==n
            row=dict(video=name,width=w,height=h,fps=fps,frames=n,duration_s=n/fps,active_s=active/fps,passed=passed)
            rows.append(row);print(row,flush=True)
        csv_write(args.out/'dataset_check.csv',rows)
        print(f'{len(names)} complete sets; required minimum 25')
        return
    if args.action=='calibrate':
        if args.split!='validation' or not args.splits or args.max_samples or args.ablation!='none': p.error('Calibration requires full validation split runs, --splits and no ablation')
        grid=[.06,.10,.14,.18,.22,.26,.30,.35,.40,.50,.60,.70,.80]
        cal=dict(grid=grid,counts={m:np.zeros((len(grid),4),dtype=np.int64) for m in args.methods})
        for name in names:
            o,m,k=dataset[name];check_set((o,m,k))
            for source,path,mask in [('original',o,None),('manipulated',m,k)]:
                run_one(path,mask,args.out/'calibration_tmp',args,thresholds,source,name,cal)
        result={}; rows=[]
        for method,arr in cal['counts'].items():
            vals=[metrics(c) for c in arr]; best=max(range(len(grid)),key=lambda j:((vals[j]['f1'] or 0),-(vals[j]['fpr'] or 0),grid[j]))
            result[method]=grid[best]
            rows.extend(dict(method=method,threshold=t,**v) for t,v in zip(grid,vals))
        csv_write(args.out/'calibration_grid.csv',rows)
        (args.out/'thresholds.json').write_text(json.dumps(dict(thresholds=result,validation_ids=names,stride=args.stride,max_side=args.max_side),indent=2),encoding='utf-8')
        print('Calibrated thresholds:',result);return
    if args.split=='test':
        if not args.splits or not args.thresholds or args.max_samples: p.error('Test requires disjoint splits, calibrated thresholds and no truncation')
        if set(config['validation_ids'])!=set(splits['validation']) or set(names)&set(config['validation_ids']): p.error('Calibration must cover exactly the declared validation split')
    ablations=['none','context','peak','weights','text','persistence','refine','quiet'] if args.action=='ablate' else [args.ablation]
    if args.action=='ablate': args.methods=['astfd']
    all_rows=[]; macro=[]
    for ablation in ablations:
        args.ablation=ablation; rows=[]
        for name in names:
            o,m,k=dataset[name];check_set((o,m,k))
            for source,path,mask in [('original',o,None),('manipulated',m,k)]:
                rows.extend(run_one(path,mask,args.out/ablation/name/source,args,thresholds,source,name))
        all_rows.extend(dict(ablation=ablation,**r) for r in rows)
        for method in args.methods:
            subset=[r for r in rows if r['method']==method]
            for scope in ['all','original','manipulated']:
                rs=[r for r in subset if scope=='all' or r['source']==scope]
                c=[sum(r[key] for r in rs) for key in ['tp','fp','fn','tn']]
                macro.append(dict(ablation=ablation,method=method,scope=scope,**metrics(c)))
    csv_write(args.out/'per_video_metrics.csv',all_rows);csv_write(args.out/'summary_metrics.csv',macro)
    (args.out/'experiment.json').write_text(json.dumps(dict(split=args.split,ids=names,stride=args.stride,max_side=args.max_side,max_samples=args.max_samples,thresholds=thresholds,methods=args.methods,calibrated=bool(args.thresholds)),indent=2),encoding='utf-8')
    print(f'Results: {args.out}')


if __name__=='__main__':
    main()
