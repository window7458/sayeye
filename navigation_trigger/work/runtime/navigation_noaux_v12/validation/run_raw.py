"""Recompute all observations from the allowed original videos, team PT only."""
import argparse,json,sys,time,hashlib,copy
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'trigger'))
from single_model import Pipeline
from evaluate_feedback import evaluate

def main(a):
    specs=json.loads((ROOT/'validation/feedback.json').read_text())['videos']
    model=Pipeline(str(ROOT/'trigger/models/final_10class_best.pt'),device=a.device,imgsz=a.imgsz,crop=not a.no_crop)
    for name in a.videos or specs:
        spec=specs[name];src=a.media/spec['split']/(name+'.mp4');out=a.out/spec['split']/name
        out.mkdir(parents=True,exist_ok=True)
        reused=False;original_predict=model.predict;observations={}
        old=a.reuse_base/spec['split']/name if a.reuse_base else None
        if old is not None and (old/'run.json').exists():
            meta=json.loads((old/'run.json').read_text())
            if meta['source_sha256']!=hashlib.sha256(src.read_bytes()).hexdigest() or meta['imgsz']!=a.imgsz:raise ValueError('Wrong source/model cache')
            observations={r['frame']:[d for d in r['detections'] if d['source']=='custom'] for r in map(json.loads,(old/'observations.jsonl').open())}
            def cached_predict(img,size,offset=(0,0),source='custom'):
                if source=='custom':return copy.deepcopy(observations[fi])
                return original_predict(img,size,offset,source)
            model.predict=cached_predict;reused=True
        cap=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps<=0:raise RuntimeError(str(src))
        stride=max(1,round(fps/5));model.reset();fi=count=0;events=[];times=[];stages={};wall=time.perf_counter()
        with (out/'debug.jsonl').open('w') as debug,(out/'observations.jsonl').open('w') as obs:
            while cap.grab():
                fi+=1
                if (fi-1)%stride:continue
                t=(fi-1)/fps
                if a.max_seconds is not None and t>a.max_seconds:break
                ok,img=cap.retrieve()
                if not ok:raise RuntimeError('Decode failure')
                es,d=model.step(img,fi,t);events+=es;times.append(d['processing_s']);count+=1
                for key,val in d['stage_ms'].items():stages.setdefault(key,[]).append(val)
                obs.write(json.dumps(d.pop('raw_observations'))+'\n');debug.write(json.dumps(d)+'\n')
                if count%100==0:print(name,count,round(t,1),'source seconds',len(events),'events',flush=True)
        cap.release()
        (out/'events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2))
        summary=dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),fps=fps,stride=stride,frames=count,
            elapsed_wall_s=time.perf_counter()-wall,processing_s=sum(times),device=a.device,imgsz=a.imgsz,crop=not a.no_crop,
            base_detector_reused=reused,timing_includes_full_inference=not reused,
            cold_first_frame_ms=1000*times[0],warm_mean_ms=1000*float(np.mean(times[1:])),warm_p95_ms=1000*float(np.percentile(times[1:],95)),
            stages_mean_ms={k:float(np.mean(v[1:])) for k,v in stages.items()},real_gpu_measured=a.device!='cpu',end_to_end_measured=False)
        (out/'run.json').write_text(json.dumps(summary,indent=2))
        model.predict=original_predict
        r=evaluate(events,spec)
        print('DONE',name,'requests',sum(x['matched'] for x in r['desired']),'keep',sum(x['matched'] for x in r['keep']),
              'unmatched',len(r['unmatched_events']),'mean_ms',round(summary['warm_mean_ms'],1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('videos',nargs='*');p.add_argument('--media',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--imgsz',type=int,default=960);p.add_argument('--no-crop',action='store_true');p.add_argument('--max-seconds',type=float)
    p.add_argument('--reuse-base',type=Path)
    main(p.parse_args())
