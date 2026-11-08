"""OFFLINE export-only privacy detector. Never imported by the warning runtime.

Independent COCO person detection + YOLO face detection + team person boxes.
The detector results only define mosaic regions; they cannot create alerts.
"""
import argparse,json,os,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import cv2,numpy as np,torch
from ultralytics import YOLO
from prepare_events import KEYS,ROOT,RUNTIME

def head_region(box,w,h):
    x1,y1,x2,y2=box;bw=x2-x1;bh=y2-y1
    if bw<=0 or bh<=0:return None
    # Crouched/truncated people get a broader area. Back/profile heads are
    # covered even when a frontal-face detector finds nothing.
    bottom=y2 if bw>bh*.9 else min(y2,y1+max(.44*bh,.95*bw,24.))
    return [max(0,x1-.25*bw-8),max(0,y1-.12*bh-10),min(w,x2+.25*bw+8),min(h,bottom+8)]

def face_region(face,w,h):
    x,y,bw,bh=map(float,face[:4])
    return [max(0,x-.4*bw-8),max(0,y-.4*bh-8),min(w,x+1.4*bw+8),min(h,y+1.4*bh+8)]

def run(key):
    cv2.setNumThreads(1);torch.set_num_threads(2)
    model=YOLO(str(ROOT/'privacy_v12/models/yolo11s.pt'))
    cap=cv2.VideoCapture(str(ROOT/'video_work/media'/(key+'.mp4')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    fps=cap.get(cv2.CAP_PROP_FPS);w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));nf=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride=max(1,round(fps/10));person_stride=2
    face=YOLO(str(ROOT/'privacy_v12/models/yolov11n-face.pt'))
    # Reuse completed person observations from the first privacy pass only.
    # Its face model's results are deliberately excluded.
    cached_persons={}
    cache=ROOT/'privacy_v12/masks_final'/key/'detections.jsonl'
    if not cache.exists():cache=cache.with_name('detections.jsonl.tmp')
    if cache.exists():
        for line in cache.read_text().splitlines():
            try:
                r=json.loads(line);cached_persons[r['frame']]=r['persons']
            except json.JSONDecodeError:pass
    previous=RUNTIME/'validation/observations'/key/'observations.jsonl'
    team={}
    if previous.exists():
        for f in map(json.loads,previous.open()):
            if (ps:=[d for d in f['detections'] if d['class_id']==0 and d['confidence']>=.15]):team[f['frame']]=ps
    dest=ROOT/'privacy_v12/masks_v2'/key;dest.mkdir(parents=True,exist_ok=True)
    partial=dest/'detections.jsonl.tmp';fi=0;count=0;totals={'faces':0,'persons':0,'team_persons':0};started=time.time()
    with partial.open('w') as output:
        while cap.grab():
            fi+=1
            if (fi-1)%stride and fi!=nf:continue
            ok,img=cap.retrieve();assert ok
            masks=[];persons=[];faces=[]
            if count%person_stride==0 or fi==nf:
                if fi in cached_persons:persons=cached_persons[fi]
                else:
                    torch.set_num_threads(2)
                    pred=model.predict(img,imgsz=1280,conf=.10,iou=.55,classes=[0],device='cpu',verbose=False)[0]
                    torch.set_num_threads(2)
                    persons=[dict(box=item[:4],confidence=item[4]) for item in pred.boxes.data.cpu().tolist()]
                for person in persons:
                    r=head_region(person['box'],w,h)
                    if r:masks.append(dict(box=r,source='public_person',confidence=person['confidence']))
            torch.set_num_threads(2)
            ff=face.predict(img,imgsz=1280,conf=.15,iou=.4,device='cpu',verbose=False)[0]
            torch.set_num_threads(2)
            for x1,y1,x2,y2,confidence,cid in ff.boxes.data.cpu().tolist():
                fb=[x1,y1,x2-x1,y2-y1];r=face_region(fb,w,h)
                faces.append(dict(box=fb,confidence=confidence));masks.append(dict(box=r,source='face_yolo',confidence=confidence))
            for ix in range(fi-2,fi+3):
                for d in team.get(ix,[]):
                    r=head_region(d['box'],w,h)
                    if r:masks.append(dict(box=r,source='team_person',confidence=d['confidence']));totals['team_persons']+=1
            totals['faces']+=len(faces);totals['persons']+=len(persons)
            row=dict(frame=fi,time_s=(fi-1)/fps,masks=masks,persons=persons,faces=faces)
            output.write(json.dumps(row)+'\n');count+=1
            if count%150==0:
                output.flush();print(key,'privacy frames',count,'source',round((fi-1)/fps,1),'elapsed',round(time.time()-started),flush=True)
    cap.release();assert fi==nf
    partial.replace(dest/'detections.jsonl')
    meta=dict(video=key,fps=fps,width=w,height=h,frames=nf,sampled_frames=count,face_stride=stride,person_stride=stride*person_stride,
        face_threshold=.15,face_model='yolov11n-face.pt',face_imgsz=1280,person_threshold=.10,person_imgsz=1280,source_sha256=hashlib.sha256((ROOT/'video_work/media'/(key+'.mp4')).read_bytes()).hexdigest(),
        warning_runtime_uses_auxiliary_models=False,elapsed_s=time.time()-started,**totals)
    (dest/'run.json').write_text(json.dumps(meta,indent=2));print('DONE',json.dumps(meta),flush=True);return meta

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--keys',nargs='*');p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs=[pool.submit(run,k) for k in a.keys or KEYS]
        results=[f.result() for f in as_completed(fs)]
    (ROOT/'privacy_v12/masks_v2/summary.json').write_text(json.dumps(results,indent=2))
