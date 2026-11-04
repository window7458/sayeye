"""One 640-pixel detector + ByteTrack. All rule comparisons consume this cache."""
import argparse, hashlib, json, time
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ego_motion import FlowRecorder, EgoMotion
from vision_features import color_features
from camera import estimate_camera

def collect(video, weights, output, max_frames=0):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'complete.json').exists():return
    torch.set_num_threads(2);cv2.setNumThreads(1)
    model=YOLO(str(weights))
    cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps<=0:raise ValueError(video)
    width=int(cap.get(3));height=int(cap.get(4));stride=max(1,round(fps/10))
    flow=FlowRecorder();ego=EgoMotion();i=0;n=0;started=time.monotonic();durations=[]
    with (output/'observations.jsonl').open('w') as dst:
        while cap.grab():
            i+=1
            if (i-1)%stride:continue
            ok,img=cap.retrieve()
            if not ok:raise RuntimeError(f'Decode failed: {video}:{i}')
            tic=time.monotonic();t=(i-1)/fps
            result=model.track(img,imgsz=640,conf=.5,tracker='bytetrack.yaml',persist=True,verbose=False,device='cpu')[0]
            torch.set_num_threads(2)  # Ultralytics resets this during first CPU setup.
            detections=[]
            if result.boxes is not None:
                for order,b in enumerate(result.boxes):
                    if b.id is None:continue
                    cid=int(b.cls[0]);box=list(map(float,b.xyxy[0].tolist()))
                    d=dict(box=box,class_id=cid,**{'class':model.names[cid]},confidence=float(b.conf[0]),track_id=int(b.id[0]),order=order)
                    if cid==9:d['color_features']=color_features(img,box)
                    detections.append(d)
            pairs=flow.step(img,[d['box'] for d in detections])
            matrix,camera=estimate_camera(pairs,width,height)
            frame=dict(frame=i,time_s=t,width=width,height=height,detections=detections,matrix=matrix.tolist() if matrix is not None else None,camera=camera)
            frame['ego']=ego.step(frame,pairs)
            dst.write(json.dumps(frame)+'\n');n+=1;durations.append(time.monotonic()-tic)
            if n%300==0:print(json.dumps(dict(video=Path(video).stem,frames=n,source_s=round(t,1),wall_s=round(time.monotonic()-started))),flush=True)
            if max_frames and n>=max_frames:break
    cap.release()
    summary=dict(video=str(video),fps=fps,stride=stride,sample_hz=fps/stride,width=width,height=height,frames=n,
                 weight_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest(),detector={'imgsz':640,'conf':.5,'tracker':'bytetrack.yaml','detectors':1},
                 wall_s=time.monotonic()-started,processing_ms_median=float(np.median(durations)*1000),partial=bool(max_frames),camera_version=2)
    (output/('partial.json' if max_frames else 'complete.json')).write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--videos',required=True);p.add_argument('--weights',required=True);p.add_argument('--out',required=True);p.add_argument('--max-frames',type=int,default=0);a=p.parse_args()
    for split in ['test','train']:
        for video in sorted((Path(a.videos)/split).glob('*.mp4')):
            collect(video,a.weights,Path(a.out)/split/video.stem,a.max_frames)
