import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'work/runtime/navigation_noaux_v12'
sys.path.insert(0,str(RUNTIME/'trigger'))
from mobility_state import MobilityEstimator,annotate_mobility
from risk_message import describe_risk

KEYS=['train/'+str(n) for n in [1,2,10,11,12,13,14,15,16,17,19,20]]+['test/test_'+str(n) for n in [1,2,3]]

def prepare():
    for key in KEYS:
        if key=='train/17':continue
        src=RUNTIME/'validation/v10_final'/key
        dst=ROOT/'privacy_v12/results'/key;dst.mkdir(parents=True,exist_ok=True)
        events=json.loads((src/'events.json').read_text());byframe={}
        for e in events:byframe.setdefault(e['frame'],[]).append(e)
        estimator=MobilityEstimator();count=0
        with (dst/'debug.jsonl').open('w') as out:
            for f in map(json.loads,(src/'debug.jsonl').open()):
                current=byframe.get(f['frame'],[]);annotate_mobility(estimator,f,current)
                for e in current:describe_risk(e)
                out.write(json.dumps(f,ensure_ascii=False)+'\n');count+=1
        (dst/'events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2))
        print(key,count,'frames',len(events),'events',flush=True)

if __name__=='__main__':prepare()
