"""Independent streaming implementation; no labels, video IDs or absolute-time rules."""
from collections import defaultdict,deque
from copy import deepcopy
import numpy as np

class ApproachRule:
 def __init__(self,groups):
  self.groups=deepcopy(groups);self.window=max(p['w'] for p in groups.values())
  self.history=defaultdict(lambda:deque(maxlen=self.window));self.last={};self.first={};self.peak={};self.fired=set()
  self.votes={name:defaultdict(lambda p=p:deque(maxlen=p['vote'])) for name,p in groups.items()}
  self.vote_times={name:defaultdict(lambda p=p:deque(maxlen=p['vote'])) for name,p in groups.items()}
 def step(self,f):
  t=f['time_s'];m=np.asarray(f['matrix']) if f['matrix'] is not None else np.eye(2,3)
  for tid in list(self.last):
   if t-self.last[tid]>30:
    self.last.pop(tid);self.first.pop(tid,None);self.peak.pop(tid,None);self.history.pop(tid,None);self.fired.discard(tid)
    for name in self.groups:self.votes[name].pop(tid,None);self.vote_times[name].pop(tid,None)
  gaps={p.get('gap',.5) for p in self.groups.values()};assert len(gaps)==1
  for tid in list(self.history):
   if tid in self.fired or t-self.last.get(tid,t)>next(iter(gaps))+1e-9:
    del self.history[tid];continue
   hist=self.history[tid]
   for obs in hist:obs['center']=m[:,:2]@obs['center']+m[:,2]
  events=[]
  for d in f['detections']:
   if d['class_id']==9:continue
   tid=d['track_id'];self.first.setdefault(tid,t);self.peak[tid]=max(self.peak.get(tid,0),d['confidence'])
   previous=self.last.get(tid);self.last[tid]=t
   if tid in self.fired:continue
   x1,y1,x2,y2=d['box'];iw,ih=f['width'],f['height'];hist=self.history[tid]
   # Search configurations use one shared gap. Preserve the same rule in streaming replay.
   if previous is not None and t-previous>next(iter(gaps))+1e-9:hist.clear()
   hist.append(dict(time=t,area=max(0,x2-x1)*max(0,y2-y1),center=np.array([(x1+x2)/2,(y1+y2)/2]),width=(x2-x1)/iw,height=(y2-y1)/ih))
   for name,p in self.groups.items():
    q=self.votes[name][tid]
    qt=self.vote_times[name][tid]
    if previous is not None and t-previous>p.get('vote_gap',.25)+1e-9:q.clear();qt.clear()
    passed=False;growth=speed=None
    if d['class_id'] in p['include_class'] and len(hist)>=p['w']:
     seq=list(hist)[-p['w']:];old,new=seq[:p['a']],seq[-p['a']:]
     dt=max(np.mean([o['time'] for o in new])-np.mean([o['time'] for o in old]),1e-6)
     growth=np.mean([o['area'] for o in new])/max(np.mean([o['area'] for o in old]),1.)
     mode=p.get('mode',0)
     if mode==1:growth=np.log(max(growth,1e-12))/dt
     elif mode in [2,3]:
      key='width' if mode==2 else 'height';growth=np.mean([o[key] for o in new])/max(np.mean([o[key] for o in old]),1e-12)
     delta=np.mean([o['center'] for o in new],axis=0)-np.mean([o['center'] for o in old],axis=0)
     speed=np.linalg.norm(delta/[iw,ih])/dt
     passed=bool((y2-y1)/max(1.,x2-x1)>=p.get('min_hw_ratio',0) and (y2-y1)/max(1.,x2-x1)<=p.get('max_hw_ratio',1e9) and d.get('event_eligible',True) and (p.get('family') is None or p['family']==d.get('family')) and growth>=p['growth'] and speed<=p['speed'] and (y2-y1)/ih>=p['minheight'] and y2/ih>=p['minbottom'] and x2/iw>=.5-p['corridor'] and x1/iw<=.5+p['corridor'] and (x2-x1)/iw>=p.get('minwidth',0) and self.peak[tid]>=p.get('minconf',0) and t-self.first[tid]>=p.get('minage',0))
    q.append(passed);qt.append(t)
    if passed and sum(q)>=p['streak']:
     positive_times=[stamp for stamp,good in zip(qt,q) if good]
     events.append(dict(d,event='approach',frame=f['frame'],time_s=t,rule_group=name,growth=float(growth),center_speed=float(speed),
                        confirmation_span_s=t-positive_times[-p['streak']],history_span_s=seq[-1]['time']-seq[0]['time'],track_age_s=t-self.first[tid]))
     self.fired.add(tid);break
  return events
