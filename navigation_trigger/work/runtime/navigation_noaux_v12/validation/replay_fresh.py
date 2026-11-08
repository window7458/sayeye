"""Final core over fresh team-PT/motion observations and image-only optical flow."""
import sys,json,argparse,hashlib,os
from pathlib import Path
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'trigger'))
from single_model import SingleModelCore

def run(source,out,flow_root,keys=None):
    for p in source.glob('*/*/observations.jsonl'):
        if not (p.parent/'run.json').exists():continue
        split,name=p.parent.parent.name,p.parent.name
        if keys and f'{split}/{name}' not in keys:continue
        dest=out/split/name;dest.mkdir(parents=True,exist_ok=True)
        core=SingleModelCore();events=[]
        lines=[]
        for f in map(json.loads,p.open()):
            assert all(d.get('source') in ('custom','custom_crop') for d in f['detections'])
            fp=flow_root/split/name/'flow'/f"{f['frame']:06d}.npz"
            if not fp.exists() and f['frame']!=1:raise FileNotFoundError(str(fp))
            dense=np.load(fp)['backflow'].astype(np.float32) if fp.exists() else None
            es,d=core.step_observations(f,dense);events+=es;lines.append(json.dumps(d)+'\n')
        temp=dest/'debug.jsonl.tmp'
        with temp.open('w') as output:
            output.write(''.join(lines));output.flush();os.fsync(output.fileno())
        temp.replace(dest/'debug.jsonl')
        (dest/'events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2))
        (dest/'replay_integrity.json').write_text(json.dumps(dict(frames=len(lines),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),debug_sha256=hashlib.sha256((dest/'debug.jsonl').read_bytes()).hexdigest())))
        print(name,len(events),'frames',len(lines),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--flow-root',type=Path,required=True);p.add_argument('--keys',nargs='*');a=p.parse_args()
    cv2.setNumThreads(1);run(a.source,a.out,a.flow_root,a.keys)
