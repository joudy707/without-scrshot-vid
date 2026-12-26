"""Diagnostic only: synthetic 25% cell occlusion and changing lighting, no camera claims.
Run python tests/tracker_conditions.py (formerly t45_conditions.py). Results are written to results/T4/tracker_conditions.{json,csv}.
"""
import csv
import json
import os
import sys
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.tracker import Tracker
from ar_wordsearch import pipeline as pl
from tracker_compare import Original
from experiments.t4_limits import corner_errors


def occluded_cells(n, condition):
    if 'left' in condition:
        return [(r, c) for c in range(n) for r in range(n)][:n*n//4]
    start = (n-n//2)//2
    return [(r,c) for r in range(start,start+n//2) for c in range(start,start+n//2)]

PAPERS = {8: ('1798052388680', 'data/words/words_8.txt'),
          10: ('1798050037411', 'data/words/words_10.txt'), 16: ('1798052645810', 'data/words/words_16.txt')}
CONDITIONS = ('control', 'occlude_left25', 'occlude_center25',
              'shadow_soft35', 'shadow_hard35', 'global_dim35')


def disturbance(im, grid, condition, step):
    h, w = im.shape[:2]
    strength = min(1., max(0., (step - 10)/15)) if step < 55 else max(0., (75-step)/20)
    frame = im.copy()
    side = grid.rows * 48
    if condition.startswith('occlude'):
        # Cover exactly n*n/4 complete cells, including for the 10x10 grid.
        n = grid.rows
        gridmask = np.zeros((side, side), np.uint8)
        cells = occluded_cells(n, condition)
        assert len(cells) == n*n//4
        for r,c in cells:
            gridmask[r*48:(r+1)*48,c*48:(c+1)*48] = 255
        mask=cv2.warpPerspective(gridmask,grid.Hinv,(w,h),flags=cv2.INTER_NEAREST)
        # Fade models progressively covering an area; the held part is fully opaque.
        alpha = (mask.astype(np.float32)/255*strength)[...,None]
        frame = np.clip(frame*(1-alpha)+np.array([115,155,190])*alpha,0,255).astype(np.uint8)
    elif condition == 'shadow_soft35':
        xx = np.arange(w, dtype=np.float32)[None,:]
        center = w*(.2+.6*step/80)
        dark = np.exp(-.5*((xx-center)/(.18*w))**2)
        factor = 1-.65*strength*dark
        frame = np.clip(frame.astype(np.float32)*factor[...,None],0,255).astype(np.uint8)
    elif condition == 'shadow_hard35':
        xx = np.arange(w,dtype=np.float32)[None,:]
        center = w*(.2+.6*step/80)
        dark = (np.abs(xx-center)<.17*w).astype(np.float32)
        frame = np.clip(frame.astype(np.float32)*(1-.65*strength*dark[...,None]),0,255).astype(np.uint8)
    elif condition == 'global_dim35':
        frame = np.clip(frame.astype(np.float32)*(1-.65*strength),0,255).astype(np.uint8)
    return frame


def frames(im, grid, condition):
    h,w=im.shape[:2]
    for step in range(80):
        H=np.array([[1.,0,step*.2],[0,1,step*.08],[0,0,1.]])
        disturbed=disturbance(im,grid,condition,step)
        frame=cv2.warpPerspective(disturbed,H,(w,h),borderValue=(120,120,120))
        gt=cv2.perspectiveTransform(grid.quad[:,None],H).reshape(4,2)
        yield step,frame,gt


def main():
    cv2.setNumThreads(1)  # reproducible diagnostic scheduling; production is unaffected
    out=os.path.join(ROOT,'results','T4','tracker_conditions')
    rows=[]
    for size,(snapshot,wordfile) in PAPERS.items():
        im=cv2.imread(os.path.join(ROOT,'data','photos','snap_'+snapshot+'.png'))
        grid=detect_grid(im)
        assert grid.found and grid.rows == size and grid.cols == size
        words=[s.strip() for s in open(os.path.join(ROOT,wordfile)) if s.strip()]
        for condition in CONDITIONS:
            for name,cls in [('original',Original),('current',Tracker)]:
                t=cls(); assert t.start(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),grid.quad)
                fail=None; errors=[]; held=0; reason=''
                for step,frame,gt in frames(im,grid,condition):
                    q=t.update(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
                    if q is None:
                        fail=step;reason=t.reject_reason or 'optical flow/recovery lost';break
                    errors.append(corner_errors(q,gt)[0]);held+=int(t.misses>0)
                row=dict(size=size,condition=condition,mode='tracker_'+name,frames_returned=len(errors),
                         first_loss=fail,max_corner_rmse_px=max(errors,default=None),
                         frames_rmse_gt5=sum(e>5 for e in errors),held_frames=held,reason=reason,
                         last_quality=dict(t.quality))
                rows.append(row);print(row,flush=True)
            # Run the live pipeline: warm up reading on the clean paper, then perturb it.
            pipe=pl.Pipeline(LetterReader(),words)
            for _ in range(200):
                pipe.process(im.copy())
                if pipe.state=='TRACK':break
            assert pipe.state=='TRACK', (size,condition,'warmup failed')
            count=[0];real=pl.detect_grid
            def counted(*a,**kw):count[0]+=1;return real(*a,**kw)
            pl.detect_grid=counted
            states=Counter();errors=[];first_loss=None;reason='';hidden=[]
            try:
                for step,frame,gt in frames(im,grid,condition):
                    pipe.process(frame);states[pipe.state]+=1
                    if pipe.state=='LOST' and first_loss is None:
                        first_loss=step;reason=pipe.tracker.reject_reason or 'pipeline/optical flow loss'
                    if pipe.state=='TRACK':
                        errors.append(corner_errors(pipe.quad,gt)[0])
                        pipe.free_cells();hidden.append(pipe.hidden_cells)
            finally:pl.detect_grid=real
            row=dict(size=size,condition=condition,mode='pipeline_current',frames_returned=states['TRACK'],
                     first_loss=first_loss,max_corner_rmse_px=max(errors,default=None),
                     frames_rmse_gt5=sum(e>5 for e in errors),reason=reason,
                     detection_calls=count[0],states=dict(states),max_hidden_cells=max(hidden,default=0))
            rows.append(row);print(row,flush=True)
    with open(out+'.json','w',encoding='utf-8') as f:
        json.dump({'synthetic':True,'frames_per_sequence':80,'shadow_min_multiplier':.35,
                   'occlusion_area_fraction':.25,'rows':rows},f,indent=2)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with open(out+'.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    print('saved',out,flush=True)


if __name__=='__main__':main()
