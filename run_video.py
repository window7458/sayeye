"""Raw video -> one detector -> Park path box -> simplified bbox trigger.

Offline runner; source-time causality is preserved. This is not a live-FPS claim.
The public API SimpleTrigger.step also accepts an existing stream's observations.
"""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from camera import estimate_camera
from ego_motion import FlowRecorder,EgoMotion,PathEstimator
from surface_model import SurfaceModel
from simple_trigger import SimpleTrigger,Config,path_polygon,clock_direction
from replay import SurfaceCache
from vendor.light_online import LightRule
from vision_features import color_features

def main(a):
    cv2.setNumThreads(1);torch.set_num_threads(2)
    model=YOLO(a.weights);surface=SurfaceModel(a.surface_model,device='cpu' if a.device=='cpu' else 'cuda:'+a.device,threads=2)
    cfg=Config(**json.loads(Path(a.config).read_text())) if a.config else Config()
    trigger=SimpleTrigger(cfg);flow=FlowRecorder();ego=EgoMotion();path=PathEstimator();cache=SurfaceCache()
    light_cfg=json.loads((Path(__file__).parent/'vendor/source_final.json').read_text())['base']['light'];lights=LightRule(**light_cfg)
    cap=cv2.VideoCapture(a.source,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps<=0:raise ValueError('Cannot open source video')
    stride=max(1,round(fps/10));fi=0;last_surface=-1e9;writer=None
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    try:
        with dest.open('w') as output:
            while cap.grab():
                fi+=1
                if (fi-1)%stride:continue
                ok,img=cap.retrieve()
                if not ok:raise RuntimeError('decode failed')
                t=(fi-1)/fps;start=time.monotonic();h,w=img.shape[:2]
                result=model.track(img,imgsz=640,conf=.5,tracker='bytetrack.yaml',persist=True,verbose=False,device=a.device)[0];torch.set_num_threads(2)
                ds=[]
                if result.boxes is not None:
                    for order,b in enumerate(result.boxes):
                        if b.id is None:continue
                        cid=int(b.cls[0]);box=list(map(float,b.xyxy[0].tolist()));d=dict(box=box,class_id=cid,**{'class':model.names[cid]},track_id=int(b.id[0]),confidence=float(b.conf[0]),order=order)
                        if cid==9:d['color_features']=color_features(img,box)
                        ds.append(d)
                pairs=flow.step(img,[d['box'] for d in ds]);m,camera=estimate_camera(pairs,w,h)
                f=dict(frame=fi,time_s=t,width=w,height=h,detections=ds,matrix=None if m is None else m.tolist(),camera=camera)
                f['ego']=ego.step(f,pairs);new=None
                if t-last_surface>=2.-1e-8:new=surface(img);last_surface=t
                labels,age=cache.step(f,new);context=path.step(f,f['ego'],labels,age)
                events,_=trigger.step(f,context);events+=lights.step(f);lights.prune(t)
                for e in events:
                    e.setdefault('clock',clock_direction(e['box'],w,context['focal_px']))
                    category={0:'사람',1:'자전거',2:'킥보드',3:'오토바이',7:'장애물',8:'장애물',9:'신호 변화'}.get(e['class_id'],'차량')
                    if e.get('notice_category')=='object':category='물체'
                    e.update(message=f"{e['clock']}시 방향, {category}에 유의하세요.",processing_s=time.monotonic()-start)
                    output.write(json.dumps(e,ensure_ascii=False)+'\n');print(json.dumps(e,ensure_ascii=False),flush=True)
                if a.preview:
                    scale=min(1.,720/max(w,h));shape=(round(w*scale),round(h*scale))
                    preview=cv2.resize(img,shape);poly=(path_polygon(context,cfg,w,h)*scale).astype(np.int32)
                    cv2.polylines(preview,[poly],True,(50,220,80),2)
                    alerted={e['track_id'] for e in events}
                    for d in ds:
                        b=np.rint(np.asarray(d['box'])*scale).astype(int);color=(20,20,240) if d['track_id'] in alerted else (230,180,20)
                        cv2.rectangle(preview,tuple(b[:2]),tuple(b[2:]),color,2)
                        cv2.putText(preview,d['class'],(b[0],max(12,b[1]-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
                    if writer is None:
                        writer=cv2.VideoWriter(a.preview,cv2.VideoWriter_fourcc(*'mp4v'),fps/stride,shape)
                        if not writer.isOpened():raise RuntimeError('Cannot write preview')
                    writer.write(preview)
    finally:
        cap.release()
        if writer:writer.release()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--weights',required=True);p.add_argument('--surface-model',required=True);p.add_argument('--device',default='cpu');p.add_argument('--config');p.add_argument('--output',default='events.jsonl');p.add_argument('--preview');main(p.parse_args())
