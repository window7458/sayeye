"""Rebuild image-only backflow for an observations replay; no model or labels.

Example: python validation/rebuild_flow.py --media media --observations evidence/observations --out flow_cache
"""
import argparse,sys,json,hashlib
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'trigger'))
from scene_context import SurfaceFlow

def main(a):
 cv2.setNumThreads(1)
 for path in a.observations.glob('*/*/observations.jsonl'):
  split,name=path.parent.parent.name,path.parent.name
  src=a.media/split/(name+'.mp4');meta=json.loads((path.parent/'run.json').read_text())
  if hashlib.sha256(src.read_bytes()).hexdigest()!=meta['source_sha256']:raise ValueError(f'Wrong source: {name}')
  targets={json.loads(line)['frame'] for line in path.open()};last=max(targets)
  dest=a.out/split/name/'flow';dest.mkdir(parents=True,exist_ok=True)
  cap=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);flow=SurfaceFlow();frame=0;seen=0
  while frame<last and cap.grab():
   frame+=1
   if frame not in targets:continue
   ok,img=cap.retrieve()
   if not ok:raise RuntimeError(f'Decode failed: {name}:{frame}')
   dense=flow.step(img);seen+=1
   if dense is not None:np.savez_compressed(dest/f'{frame:06d}.npz',backflow=dense.astype(np.float16))
  cap.release()
  if seen!=len(targets):raise RuntimeError(f'Missing frames: {name}')
  print(name,seen,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--media',type=Path,required=True);p.add_argument('--observations',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 main(p.parse_args())
