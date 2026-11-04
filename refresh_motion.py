"""Recompute geometry from existing boxes; never rerun or change detections."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from camera import estimate_camera
from ego_motion import EgoMotion,FlowRecorder

def refresh(path,force=False):
    path=Path(path);meta=json.loads((path/'complete.json').read_text())
    if meta.get('camera_version')==2 and not force:return
    rows=[json.loads(x) for x in (path/'observations.jsonl').open()];byframe={f['frame']:f for f in rows}
    cap=cv2.VideoCapture(meta['video'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);flow=FlowRecorder();ego=EgoMotion();i=0;n=0
    with (path/'motion_refresh.jsonl').open('w') as dst:
        while cap.grab():
            i+=1
            if i not in byframe:continue
            ok,img=cap.retrieve()
            if not ok:raise RuntimeError('decode failed')
            f=byframe[i];pairs=flow.step(img,[d['box'] for d in f['detections']]);m,camera=estimate_camera(pairs,f['width'],f['height'])
            f.update(matrix=m.tolist() if m is not None else None,camera=camera);f['ego']=ego.step(f,pairs)
            dst.write(json.dumps(f)+'\n');n+=1
    cap.release()
    if n!=len(rows):raise RuntimeError('incomplete motion refresh')
    (path/'motion_refresh.jsonl').replace(path/'observations.jsonl');meta['camera_version']=2
    (path/'complete.json').write_text(json.dumps(meta,indent=2));print(path,'refreshed',n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--force',action='store_true');a=p.parse_args()
    cv2.setNumThreads(1)
    for f in Path(a.cache).glob('*/*/complete.json'):refresh(f.parent,a.force)
