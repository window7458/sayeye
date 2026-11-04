"""Identical input for the latest ZIP bbox reference and the simplified merge."""
import argparse,json,math
from pathlib import Path
import cv2,numpy as np
from ego_motion import PathEstimator
from simple_trigger import SimpleTrigger,Config
from vendor.online_rules import ApproachRule
from vendor.spatial_rule import SpatialRule
from vendor.light_online import LightRule
from evaluation import evaluate_events

ROOT=Path(__file__).resolve().parent

class SurfaceCache:
    def __init__(self):self.labels=None;self.time=-math.inf
    def step(self,frame,new=None):
        t=frame['time_s']
        if frame['ego']['camera_shock']:self.labels=None
        if new is not None:self.labels=new.copy();self.time=t
        elif self.labels is not None:
            if frame.get('matrix') is None:self.labels=None
            else:
                sh,sw=self.labels.shape;s=np.diag([sw/frame['width'],sh/frame['height'],1.]);m=np.eye(3);m[:2]=frame['matrix']
                self.labels=cv2.warpAffine(self.labels,(s@m@np.linalg.inv(s))[:2],(sw,sh),flags=cv2.INTER_NEAREST)
        if t-self.time>1.2:self.labels=None
        return self.labels,t-self.time if self.labels is not None else None

class BboxReference:
    """The selected ZIP's rules, applied solely to the primary detector's boxes.
    The bicycle/motorcycle spatial rule now receives those existing classes;
    no public detections or class corrections are available in this ablation.
    """
    def __init__(self,base):
        self.approach=ApproachRule(base['groups'])
        self.spatial=[SpatialRule(base['spatial_obstacle'],classes=(7,)),
                      SpatialRule(base['spatial_person'],classes=(0,)),
                      SpatialRule(base['spatial_two_wheel'],classes=(1,3))]
    def step(self,frame):
        events=self.approach.step(frame)
        for rule in self.spatial:events+=rule.step(frame)
        return events

def contexts(observations,surface_dir):
    cache=SurfaceCache();path=PathEstimator();surface_dir=Path(surface_dir);j=0
    manifest=surface_dir/'complete.json'
    surfaces=[surface_dir/f'{i:06d}.npz' for i in json.loads(manifest.read_text())['selected_frames']] if manifest.exists() else sorted(surface_dir.glob('*.npz'))
    # A map may only be used at/after its actual source frame; never nearest future.
    for f in observations:
        new=None;new_frame=None;new_time=None
        while j<len(surfaces) and int(surfaces[j].stem)<=f['frame']:
            blob=np.load(surfaces[j]);new=blob['labels'];new_frame=int(blob['frame']);new_time=float(blob['time_s']);j+=1
        # Sampling boundaries are aligned here. Reject nonaligned maps rather than
        # applying a later frame's transform as if it spanned the whole map age.
        if new_frame is not None and new_frame!=f['frame']:new=None
        labels,age=cache.step(f,new)
        yield path.step(f,f['ego'],labels,age)

def process(data_dir,surface_dir,config):
    observations=[json.loads(line) for line in (Path(data_dir)/'observations.jsonl').open()]
    context_list=list(contexts(observations,surface_dir))
    baseline=BboxReference(json.loads((ROOT/'vendor/source_final.json').read_text())['base'])
    lights=LightRule(**json.loads((ROOT/'vendor/source_final.json').read_text())['base']['light'])
    simple=SimpleTrigger(config);old=[];new=[];debug=[]
    for f,ctx in zip(observations,context_list):
        le=lights.step(f);lights.prune(f['time_s'])
        old+=baseline.step(f)+le
        events,decisions=simple.step(f,ctx);new+=events+le
        debug.append(dict(frame=f['frame'],time_s=f['time_s'],context=ctx,decisions=decisions))
    return old,new,debug

def evaluate_all(cache,surface,config,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True);reports={};all_people={}
    for split in ['train','test']:
        labels=json.loads((ROOT/f'labels/{split}.json').read_text());events={'bbox_reference':{},'simple':{}};people={}
        for video in labels:
            data=Path(cache)/split/video;floor=Path(surface)/split/video
            if not (data/'complete.json').exists() or not (floor/'complete.json').exists():raise RuntimeError(f'Incomplete input: {split}/{video}')
            old,new,debug=process(data,floor,config);dest=out/split/video;dest.mkdir(parents=True,exist_ok=True)
            for name,items in [('bbox_reference',old),('simple',new)]:
                people.setdefault(name,0);people[name]+=sum(e['class']=='person' for e in items)
                events[name][video]=[e for e in items if e['class']!='person']
                (dest/f'{name}.json').write_text(json.dumps(items,ensure_ascii=False,indent=2))
            (dest/'debug.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in debug))
        reports[split]={name:evaluate_events(labels,videos,split) for name,videos in events.items()};all_people[split]=people
    result=dict(config=config.__dict__,evaluation_usage='Train and Test both authorized for development; no held-out generalization estimate.',reports=reports,person_alerts_unscored=all_people)
    (out/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--surface',required=True);p.add_argument('--out',required=True);p.add_argument('--config');a=p.parse_args()
    result=evaluate_all(a.cache,a.surface,Config(**json.loads(Path(a.config).read_text())) if a.config else Config(),a.out)
    print(json.dumps({s:{k:v['summary'] for k,v in r.items()} for s,r in result['reports'].items()},indent=2))
