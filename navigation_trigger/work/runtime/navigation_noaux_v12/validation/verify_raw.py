"""Direct raw-image pipeline check against the observation replay. No renders."""
import argparse,json,sys,hashlib,time
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'trigger'))
from single_model import Pipeline

def main(a):
    cv2.setNumThreads(1);summary=[]
    for key in a.videos:
        obs=a.observations/key/'observations.jsonl';meta=json.loads((obs.parent/'run.json').read_text())
        source=a.media/(key+'.mp4');assert hashlib.sha256(source.read_bytes()).hexdigest()==meta['source_sha256']
        fs=list(map(json.loads,obs.open()));by_frame={f['frame']:f for f in fs}
        p=Pipeline(str(ROOT/'trigger/models/final_10class_best.pt'),device='cpu',threads=2)
        cap=cv2.VideoCapture(str(source),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);fi=0;es=[];times=[]
        dest=a.out/key;dest.mkdir(parents=True,exist_ok=True)
        with (dest/'debug.jsonl').open('w') as out:
            while fi<max(by_frame) and cap.grab():
                fi+=1
                if fi not in by_frame:continue
                ok,img=cap.retrieve();assert ok
                f=by_frame[fi];ee,d=p.step(img,fi,f['time_s']);es+=ee;times.append(d['processing_s'])
                out.write(json.dumps(d)+'\n')
        cap.release();(dest/'events.json').write_text(json.dumps(es,ensure_ascii=False,indent=2))
        expected=json.loads((a.replay/key/'events.json').read_text())
        signature=lambda xs:[(e['frame'],e['class_id'],e['event'],e.get('rule_group')) for e in xs]
        r=dict(video=key,frames=len(times),source_sha256=meta['source_sha256'],events=len(es),expected_events=len(expected),event_signatures_equal=signature(es)==signature(expected),
               signature=signature(es),expected_signature=signature(expected),processing_mean_ms=1000*float(np.mean(times)),processing_p95_ms=1000*float(np.percentile(times,95)),device='cpu',gpu_measured=False,end_to_end_measured=False)
        (dest/'run.json').write_text(json.dumps(r,indent=2));summary.append(r);print(json.dumps(r),flush=True)
        (a.out/'summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--media',type=Path,required=True);p.add_argument('--observations',type=Path,required=True);p.add_argument('--replay',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('videos',nargs='+');main(p.parse_args())
