"""Existing Park/ZIP ground model only; it does not add object detections."""
import argparse,json,time
from pathlib import Path
import cv2,numpy as np
from surface_model import SurfaceModel

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--videos',required=True);p.add_argument('--model',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    model=SurfaceModel(a.model,device='cpu',threads=2)
    for split in ['test','train']:
        for video in sorted((Path(a.videos)/split).glob('*.mp4')):
            dest=Path(a.out)/split/video.stem;dest.mkdir(parents=True,exist_ok=True)
            if (dest/'complete.json').exists():continue
            cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);fps=cap.get(cv2.CAP_PROP_FPS);stride=max(1,round(fps/10));fi=0;last=-1e9;selected=[];started=time.monotonic()
            while cap.grab():
                fi+=1;t=(fi-1)/fps
                if (fi-1)%stride or t-last<2.-1e-8:continue
                if (dest/f'{fi:06d}.npz').exists():
                    selected.append(fi);last=t;continue
                ok,img=cap.retrieve()
                if not ok:raise RuntimeError(f'Decode failed {video}:{fi}')
                labels=model(img);np.savez_compressed(dest/f'{fi:06d}.npz',labels=labels,time_s=t,frame=fi)
                selected.append(fi);last=t
                if len(selected)%60==0:print(json.dumps(dict(video=video.stem,samples=len(selected),source_s=round(t,1),wall_s=round(time.monotonic()-started))),flush=True)
            cap.release();report=dict(video=str(video),period_s=2.,selected_frames=selected,wall_s=time.monotonic()-started)
            (dest/'complete.json').write_text(json.dumps(report));print(json.dumps(dict(video=video.stem,samples=len(selected),wall_s=report['wall_s'])),flush=True)
