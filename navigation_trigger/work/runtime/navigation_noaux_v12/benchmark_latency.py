"""Measure complete single-model processing, never infer GPU speed from its name."""
import argparse,json,sys,time,statistics,hashlib,gc
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'trigger'))
from single_model import Pipeline

def main(a):
    if a.device!='cpu' and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
    cap=cv2.VideoCapture(a.source,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps<=0:raise RuntimeError('Cannot open source')
    frames=[];i=0;stride=max(1,round(fps/5))
    while cap.grab() and len(frames)<a.samples:
        i+=1
        if (i-1)%stride:continue
        ok,img=cap.retrieve()
        if not ok:raise RuntimeError('Decode failed')
        frames.append((i,(i-1)/fps,img))
    cap.release()
    if len(frames)<5:raise RuntimeError('Need at least five source frames')
    results=[];model=Pipeline(str(ROOT/'trigger/models/final_10class_best.pt'),device=a.device)
    for size,crop in [(640,False),(960,False),(960,True),(1280,False)]:
        model.imgsz=size;model.crop_enabled=crop;model.reset()
        for j in range(3):model.step(frames[j][2],j+1,j*.2)
        model.reset()
        if a.device!='cpu':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        times=[];stages={};crop_frames=0;total=time.perf_counter()
        for fi,t,img in frames:
            start=time.perf_counter();_,d=model.step(img,fi,t)
            if a.device!='cpu':torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000)
            crop_frames+=d['crop'] is not None
            for k,v in d['stage_ms'].items():stages.setdefault(k,[]).append(v)
        elapsed=time.perf_counter()-total
        r=dict(imgsz=size,crop=crop,frames=len(times),crop_frames=crop_frames,mean_ms=float(np.mean(times)),
            p50_ms=float(np.percentile(times,50)),p95_ms=float(np.percentile(times,95)),max_ms=max(times),
            measured_processing_fps=len(times)/elapsed,stages_mean_ms={k:float(np.mean(v)) for k,v in stages.items()},
            gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if a.device!='cpu' else None)
        results.append(r);print(json.dumps(r),flush=True)
    info=dict(device=torch.cuda.get_device_name() if a.device!='cpu' else 'CPU',source=a.source,torch=torch.__version__,
        weights_sha256=hashlib.sha256((ROOT/'trigger/models/final_10class_best.pt').read_bytes()).hexdigest(),
        end_to_end_measured=False,excludes=['video decode','network','VLM','TTS'],results=results)
    Path(a.output).write_text(json.dumps(info,ensure_ascii=False,indent=2));print('Saved',a.output)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--device',default='0')
    p.add_argument('--samples',type=int,default=80);p.add_argument('--output',default='latency.json');main(p.parse_args())
