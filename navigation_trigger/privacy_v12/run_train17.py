import cv2,json,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'work/runtime/navigation_noaux_v12/trigger'))
from single_model import Pipeline

def main():
    src=ROOT/'video_work/media/train/17.mp4';out=ROOT/'privacy_v12/results/train/17';out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);fps=cap.get(cv2.CAP_PROP_FPS);stride=round(fps/5)
    p=Pipeline(str(ROOT/'work/runtime/navigation_noaux_v12/trigger/models/final_10class_best.pt'),device='cpu',threads=2)
    fi=0;events=[];n=0;start=time.time()
    with (out/'debug.jsonl').open('w') as debug:
        while cap.grab():
            fi+=1
            if (fi-1)%stride:continue
            ok,img=cap.retrieve();assert ok
            es,d=p.step(img,fi,(fi-1)/fps);events+=es;n+=1
            d.pop('raw_observations',None);debug.write(json.dumps(d,ensure_ascii=False)+'\n')
            if n%50==0:print('Train17',n,'source sec',round((fi-1)/fps,1),'elapsed',round(time.time()-start),flush=True)
    cap.release();(out/'events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2))
    (out/'run.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),fps=fps,stride=stride,frames=n,events=len(events),raw_inference=True),indent=2))
    print('DONE Train17',len(events),'events',flush=True)
if __name__=='__main__':main()
