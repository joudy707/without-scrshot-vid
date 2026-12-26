"""Before/after T4.4 regression and 1280x720 processing benchmark for T4.5.
Baseline source is frozen as a test artifact under tests/fixtures.
"""
import copy
import csv
import importlib.util
import json
import os
import runpy
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ar_wordsearch.grid import detect_grid
from ar_wordsearch.tracker import Tracker
from ar_wordsearch.pipeline import Pipeline
from ar_wordsearch.reader import LetterReader
from ar_wordsearch.overlay import Overlay, status_bar
from ar_wordsearch.app import put_text, draw_hud
from ar_wordsearch.timing import StageTimer
from tracker_conditions import disturbance, PAPERS, CONDITIONS, frames, occluded_cells
import tracker_compare as comparison

OUT = ROOT / 'results' / 'T4' / 'tracker_regression'
FIXTURES = ROOT / 'tests' / 'fixtures'
OUT.mkdir(parents=True, exist_ok=True)


def load_baseline(stem):
    name = 'ar_wordsearch._tracker_baseline_' + stem
    spec = importlib.util.spec_from_file_location(name, FIXTURES / ('baseline_' + stem + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def regression():
    before = load_baseline('tracker').Tracker
    class Oracle(before):
        _supported_pose = comparison.Original._supported_pose
        _valid_quad = comparison.Original._valid_quad
        _fit = comparison.Original._fit
    comparison.Original = Oracle
    comparison.POLICIES = {'before': before, 'after': Tracker}
    rows = []
    for size, snap in comparison.PAPERS.items():
        im = cv2.imread(str(ROOT / 'data' / 'photos' / ('snap_' + snap + '.png')))
        b = detect_grid(im)
        h, w = im.shape[:2]
        center = b.quad.mean(axis=0)
        for policy in comparison.POLICIES:
            rows.extend(comparison.run_sequence('old_tilt', im, b.quad,
                [(a, comparison.tilt_homography(w, *center, a)) for a in range(1,71)], policy, size))
        H0 = comparison.affine(center, .65, dx=w/2-center[0], dy=h/2-center[1])
        im = cv2.warpPerspective(im, H0, (w,h), borderValue=(120,120,120))
        q = cv2.perspectiveTransform(b.quad[:,None], H0).reshape(4,2)
        center = q.mean(axis=0)
        seq = {
            'rotate_inside': [(a, comparison.affine(center, angle=a)) for a in range(1,181,2)],
            'zoom_in': [(a, comparison.affine(center, scale=1+a*.01)) for a in range(1,31)],
            'zoom_out': [(a, comparison.affine(center, scale=1-a*.01)) for a in range(1,31)],
            'partial_exit': [(a, comparison.affine(center, dx=a*3)) for a in range(1,151)],
        }
        xy = q.astype(np.float64)-center
        tilts = []
        for a in range(1,66):
            r=np.radians(a);depth=1-xy[:,0]*np.sin(r)/w
            dst=center+np.c_[xy[:,0]*np.cos(r),xy[:,1]]/depth[:,None]
            tilts.append((a,cv2.getPerspectiveTransform(q,dst.astype(np.float32))))
        seq['plane_tilt_inside']=tilts
        for name, transforms in seq.items():
            for policy in comparison.POLICIES:
                rows.extend(comparison.run_sequence(name, im, q, transforms, policy, size))
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with open(OUT/'tracker_before_after.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    summary=[]
    for size in comparison.PAPERS:
        for name in sorted({r['sequence'] for r in rows}):
            for policy in comparison.POLICIES:
                a=[r for r in rows if r['size']==size and r['sequence']==name and r['policy']==policy]
                summary.append(dict(size=size,sequence=name,policy=policy,last_step=a[-1]['step'],
                    last_returned=a[-1]['returned'],max_rmse=max((r['rmse_px'] for r in a if r['returned']),default=None),
                    largest_acceptable_step=max((r['step'] for r in a if r['acceptable']),default=None),
                    inside_rejections=sum(not r['returned'] and r['inside'] for r in a)))
    json.dump(summary,open(OUT/'tracker_before_after.json','w'),indent=2)
    for s in summary:print(s,flush=True)


def benchmark():
    baseline = load_baseline('pipeline')
    baseline.Tracker = load_baseline('tracker').Tracker
    im = cv2.imread(str(ROOT/'data'/'photos'/'snap_1798050037411.png'))
    h,w=im.shape[:2]
    frame=np.full((720,1280,3),120,np.uint8)
    frame[:h,(1280-w)//2:(1280-w)//2+w]=im
    grid=detect_grid(frame)
    words=[s.strip() for s in open(ROOT/'data'/'words'/'words_10.txt') if s.strip()]
    after_only = '--after-only' in sys.argv
    result = ([r for r in json.load(open(ROOT/'results'/'archive'/'t45_fix'/'stage2_fullres_benchmark_720p.json'))['rows']
               if r['policy']=='before'] if after_only else [])
    policies = [('after',Pipeline)] if after_only else [('before',baseline.Pipeline),('after',Pipeline)]
    for policy,cls in policies:
        for condition in ('control','shadow_soft35','shadow_hard35','occlude_center25'):
            p=cls(LetterReader(),words);ov=Overlay();timer=StageTimer()
            count=[0];real=detect_grid
            # Patch the global belonging to the selected Pipeline class, and restore it.
            # Baseline loaded with importlib is not registered, so use function globals.
            namespace=cls._find.__globals__;old=namespace['detect_grid']
            def counted(*a,**kw):count[0]+=1;return real(*a,**kw)
            namespace['detect_grid']=counted
            try:
                for warm in range(240):
                    p.process(frame.copy())
                    if p.state=='TRACK':break
                assert p.state=='TRACK'
                original_matrix=copy.deepcopy(p.matrix);original_found=p.found
                ref=p.ref_warp.copy();states=Counter();times=[];fallback=0
                warmup_detections=count[0]
                for step in range(150):
                    # Preserve the same spatial disturbance trajectory for both policies.
                    f=disturbance(frame,grid,condition,step%80)
                    start=time.perf_counter();p.process(f)
                    shown=f.copy()
                    if p.state=='TRACK':
                        free=p.free_cells();ov.build(p.found,words,*p.size,p.k);ov.render(shown,p.draw_quad,free)
                    draw_hud(shown,0,timer,p.stage_ms,False)
                    status_bar(shown,words,p.found,p.status(),0,put_text)
                    times.append((time.perf_counter()-start)*1000);states[p.state]+=1
                    fallback+=int(p.tracker.last_path=='normalized') if hasattr(p.tracker,'last_path') else 0
                result.append(dict(policy=policy,condition=condition,resolution=[1280,720],frames=150,
                    median_ms=float(np.median(times)),median_fps=float(1000/np.median(times)),
                    p95_ms=float(np.percentile(times,95)),detection_calls=count[0],
                    warmup_frames=warm+1,total_detection_percent=100*count[0]/(150+warm+1),
                    warmup_detections=warmup_detections,
                    measured_detection_percent=100*(count[0]-warmup_detections)/150,
                    states=dict(states),normalized_frames=fallback,
                    matrix_unchanged=p.matrix==original_matrix,found_unchanged=p.found is original_found,
                    reference_unchanged=p.ref_warp is not None and np.array_equal(ref,p.ref_warp)))
                print(result[-1],flush=True)
            finally:namespace['detect_grid']=old
    json.dump(dict(opencv_threads=cv2.getNumThreads(),capture_and_display_excluded=True,rows=result),
              open(OUT/'benchmark_720p.json','w'),indent=2)


def conditions():
    summary, trace = [], []
    for n,(snap,wf) in PAPERS.items():
        im=cv2.imread(str(ROOT/'data'/'photos'/('snap_'+snap+'.png')))
        grid=detect_grid(im)
        words=[s.strip() for s in open(ROOT/'data'/'words'/wf) if s.strip()]
        for condition in CONDITIONS:
            p=Pipeline(LetterReader(),words)
            for _ in range(240):
                p.process(im)
                if p.state=='TRACK':break
            assert p.state=='TRACK'
            matrix=copy.deepcopy(p.matrix);found=p.found;ref=p.ref_warp.copy()
            states=Counter();errors=[];tp=fn=fp=tn=0;release=[];intact=True
            truth=np.zeros((n*2,n*2),bool)
            if condition.startswith('occlude'):
                for r,c in occluded_cells(n,condition):truth[r*2:r*2+2,c*2:c*2+2]=True
            for step,frame,gt in frames(im,grid,condition):
                p.process(frame);states[p.state]+=1
                row=dict(size=n,condition=condition,step=step,state=p.state,
                         attempts=copy.deepcopy(p.tracker.attempts),path=p.tracker.last_path,
                         rejection=p.tracker.reject_reason)
                if p.state=='TRACK':
                    error=comparison.corner_errors(p.quad,gt)[0];errors.append(error)
                    free=p.free_cells()
                    row.update(rmse_px=error,masked_fraction=float((~free).mean()))
                    if 25<=step<55:
                        tp+=int(((~free)&truth).sum());fn+=int((free&truth).sum())
                        fp+=int(((~free)&(~truth)).sum());tn+=int((free&(~truth)).sum())
                    if step>=76:release.append(float((~free).mean()))
                intact &= p.matrix==matrix and p.found is found and p.ref_warp is not None and np.array_equal(ref,p.ref_warp)
                trace.append(row)
            row=dict(size=n,condition=condition,states=dict(states),max_rmse_px=max(errors,default=None),
                     frames_over5=sum(e>5 for e in errors),recall=tp/(tp+fn) if tp+fn else None,
                     false_mask_fraction=fp/(fp+tn) if fp+tn else None,
                     release_mask_fraction=float(np.mean(release)) if release else None,
                     recognition_and_reference_unchanged=bool(intact))
            summary.append(row);print(row,flush=True)
    json.dump(summary,open(OUT/'conditions_after.json','w'),indent=2)
    json.dump(trace,open(OUT/'conditions_after_trace.json','w'),indent=2)


def paired_benchmark():
    """Alternate before/after order per frame to control CPU load/temperature drift."""
    baseline=load_baseline('pipeline');baseline.Tracker=load_baseline('tracker').Tracker
    im=cv2.imread(str(ROOT/'data'/'photos'/'snap_1798050037411.png'))
    frame=np.full((720,1280,3),120,np.uint8);h,w=im.shape[:2]
    frame[:h,(1280-w)//2:(1280-w)//2+w]=im
    grid=detect_grid(frame);words=[s.strip() for s in open(ROOT/'data'/'words'/'words_10.txt') if s.strip()]
    result=[]
    for condition in ('control','shadow_soft35','shadow_hard35','occlude_center25'):
        contexts={}
        for policy,cls in [('before',baseline.Pipeline),('after',Pipeline)]:
            p=cls(LetterReader(),words);ov=Overlay();timer=StageTimer()
            count=[0];namespace=cls._find.__globals__;old=namespace['detect_grid']
            def counted(*a,_count=count,**kw):_count[0]+=1;return detect_grid(*a,**kw)
            namespace['detect_grid']=counted
            for warm in range(240):
                p.process(frame.copy())
                if p.state=='TRACK':break
            assert p.state=='TRACK'
            contexts[policy]=dict(p=p,ov=ov,timer=timer,count=count,namespace=namespace,old=old,
                warm=warm+1,warm_count=count[0],times=[],track=[],read=[],render=[],states=Counter(),
                matrix=copy.deepcopy(p.matrix),found=p.found,ref=p.ref_warp.copy(),intact=True)
        try:
            for step in range(150):
                fr=disturbance(frame,grid,condition,step%80)
                order=('before','after') if step%2==0 else ('after','before')
                for policy in order:
                    c=contexts[policy];p=c['p'];shown=fr.copy()
                    start=time.perf_counter();p.process(fr)
                    b=time.perf_counter()
                    if p.state=='TRACK':
                        free=p.free_cells();c['ov'].build(p.found,words,*p.size,p.k)
                        c['ov'].render(shown,p.draw_quad,free)
                    draw_hud(shown,0,c['timer'],p.stage_ms,False)
                    status_bar(shown,words,p.found,p.status(),0,put_text)
                    end=time.perf_counter()
                    c['times'].append((end-start)*1000);c['render'].append((end-b)*1000)
                    c['track'].append(p.stage_ms['track']);c['read'].append(p.stage_ms['read'])
                    c['states'][p.state]+=1
                    c['intact'] &= p.matrix==c['matrix'] and p.found is c['found'] and p.ref_warp is not None and np.array_equal(c['ref'],p.ref_warp)
            for policy,c in contexts.items():
                row=dict(policy=policy,condition=condition,frames=150,resolution=[1280,720],
                    median_fps=float(1000/np.median(c['times'])),median_ms=float(np.median(c['times'])),
                    p95_ms=float(np.percentile(c['times'],95)),median_track_ms=float(np.median(c['track'])),
                    median_render_ms=float(np.median(c['render'])),states=dict(c['states']),
                    total_detections=c['count'][0],warmup_frames=c['warm'],
                    full_detection_percent=100*c['count'][0]/(150+c['warm']),
                    measured_detection_percent=100*(c['count'][0]-c['warm_count'])/150,
                    recognition_reference_unchanged=bool(c['intact']))
                result.append(row);print(row,flush=True)
        finally:
            for c in contexts.values():c['namespace']['detect_grid']=c['old']
    filename = 'production_benchmark_720p.json' if '--production-threads' in sys.argv else 'paired_benchmark_720p.json'
    json.dump(dict(alternating_order=True,opencv_threads=cv2.getNumThreads(),
                   capture_display_excluded=True,rows=result),open(OUT/filename,'w'),indent=2)


def previous_experiments():
    # Run existing scripts into isolated result directories, retaining their original outputs.
    spec=importlib.util.spec_from_file_location('t1_filters',ROOT/'experiments'/'t1_filters.py')
    t1=importlib.util.module_from_spec(spec);spec.loader.exec_module(t1)
    original_cwd=Path.cwd()
    try:
        for n,(snap,_) in PAPERS.items():
            folder=OUT/('t1_'+str(n));folder.mkdir(exist_ok=True)
            truth='truth_10.txt' if n==10 else 'truth_'+str(n)+'.txt'
            os.chdir(folder)
            t1.main(str(ROOT/'results'/'T2'/('t2_warp_snap_'+snap+'.png')),
                    str(ROOT/'data'/'truth'/truth), out_dir=str(folder/'results'))
    finally:os.chdir(original_cwd)
    # Exercise the unchanged T5 script with a deterministic synthetic frame source.
    from ar_wordsearch import video_source, pipeline
    original_source,original_pipeline=video_source.VideoSource,pipeline.Pipeline
    baseline=load_baseline('pipeline');baseline.Tracker=load_baseline('tracker').Tracker
    im=cv2.imread(str(ROOT/'data'/'photos'/'snap_1798050037411.png'))
    h,w=im.shape[:2]
    class SyntheticSource:
        def __init__(self,*args):self.step=0
        def read(self):
            if self.step>=150:return False,None
            a=self.step*.01
            H=comparison.affine(im.shape[:2][::-1],angle=a,dx=self.step*.03)
            fr=cv2.warpPerspective(im,H,(w,h),borderValue=(120,120,120));self.step+=1
            return True,fr
    try:
        video_source.VideoSource=SyntheticSource
        for name,cls in [('before',baseline.Pipeline),('after',Pipeline)]:
            folder=OUT/('t5_'+name);folder.mkdir(exist_ok=True);os.chdir(folder)
            pipeline.Pipeline=cls
            argv=sys.argv
            try:
                sys.argv=[str(ROOT/'experiments'/'t5_reproj.py'),'synthetic',str(ROOT/'data'/'words'/'words_10.txt'),str(folder/'results'/'t5_reproj.json')]
                runpy.run_path(str(ROOT/'experiments'/'t5_reproj.py'),run_name='__main__')
            finally:sys.argv=argv
    finally:
        os.chdir(original_cwd);video_source.VideoSource=original_source;pipeline.Pipeline=original_pipeline


if __name__=='__main__':
    if '--production-threads' not in sys.argv:
        cv2.setNumThreads(1)
    if '--paired' in sys.argv:paired_benchmark()
    elif '--benchmark' in sys.argv:benchmark()
    elif '--conditions' in sys.argv:conditions()
    elif '--previous' in sys.argv:previous_experiments()
    else:regression()
