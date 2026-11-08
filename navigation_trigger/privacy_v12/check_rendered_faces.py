"""Post-export spot checks at 2 Hz for visible high-confidence face candidates."""
import argparse,json,hashlib
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from prepare_events import ROOT
from privacy_mask import PrivacyMask

def check(path,model):
 meta=json.loads(path.with_suffix('.json').read_text());key=meta['video']
 masker=PrivacyMask(ROOT/'privacy_v12/masks_review'/key,ROOT/'privacy_v12/manual_privacy.json',key)
 sw,sh=masker.meta['width'],masker.meta['height'];w,h=meta['output_size'];h-=250
 cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);stride=max(1,round(meta['fps']/2));fi=0;count=0;uncovered=[]
 while cap.grab():
  fi+=1
  if (fi-1-stride//2)%stride:continue
  ok,img=cap.retrieve();assert ok;roi=img[86:86+h]
  torch.set_num_threads(1)
  pred=model.predict(roi,imgsz=960,conf=.60,verbose=False,device='cpu')[0]
  torch.set_num_threads(1);count+=1;t=(fi-1)/meta['fps'];masks=masker.boxes(t)
  for x1,y1,x2,y2,conf,cid in pred.boxes.data.cpu().tolist():
   box=[x1*sw/w,y1*sh/h,x2*sw/w,y2*sh/h];a,b,c,d=box;area=max(1,(c-a)*(d-b));overlap=0
   for e,f,g,j in masks:overlap=max(overlap,max(0,min(c,g)-max(a,e))*max(0,min(d,j)-max(b,f))/area)
   if overlap>=.70:continue
   uncovered.append(dict(frame=fi,time_s=t,box=box,confidence=conf,mask_overlap=overlap))
   if len(uncovered)<=24:
    dst=ROOT/'privacy_v12/qa/residual_faces';dst.mkdir(parents=True,exist_ok=True)
    cv2.rectangle(roi,(round(x1),round(y1)),(round(x2),round(y2)),(0,0,255),2)
    cv2.imwrite(str(dst/(key.replace('/','_')+'_'+str(fi)+'.jpg')),roi)
 cap.release()
 result=dict(video=key,video_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),checked_frames=count,sampling_hz=2,face_confidence=.60,imgsz=960,uncovered_candidates=uncovered)
 dest=ROOT/'privacy_v12/qa/post_export';dest.mkdir(parents=True,exist_ok=True);(dest/(key.replace('/','_')+'.json')).write_text(json.dumps(result,indent=2))
 print(key,'checked',count,'uncovered',len(uncovered),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--files',nargs='*');a=p.parse_args();cv2.setNumThreads(1);torch.set_num_threads(1)
 model=YOLO(str(ROOT/'privacy_v12/models/yolov11n-face.pt'))
 paths=list(map(Path,a.files)) if a.files else sorted((ROOT/'privacy_v12/outputs').glob('*.mp4'))
 for path in paths:
  meta=json.loads(path.with_suffix('.json').read_text());done=ROOT/'privacy_v12/qa/post_export'/(meta['video'].replace('/','_')+'.json')
  digest=hashlib.sha256(path.read_bytes()).hexdigest()
  if not done.exists() or json.loads(done.read_text()).get('video_sha256')!=digest:check(path,model)
