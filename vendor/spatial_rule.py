"""Causal, elapsed-time geometry with short-side normalization.

No video names, labels, absolute-time gates, or future observations enter this
module. Projection uses measured past velocity; it does not backdate alerts.
"""
from collections import deque
import math
import json
from collections import Counter
import numpy as np

class SpatialRule:
 def __init__(self, params, classes=(7,)):
  self.p=dict(params.get('history',params));self.classes=set(classes);self.states={};self.recent=[]
  pool=params.get('params',[params]);counts=Counter(json.dumps(x,sort_keys=True) for x in pool)
  unique=[json.loads(x) for x in counts];self.weights=np.array(list(counts.values()),dtype=int)
  keys=['minheight','minbottom','corridor','minconf','minage','expansion','maxspeed','minaspect','maxwidth','confirm_s','lookahead_s','velocity_mode']
  self.rules={k:np.array([x.get(k,0.) for x in unique],dtype=float) for k in keys}
  self.needed=max(1,math.ceil(params.get('vote_fraction',1.)*len(pool)-1e-9));self.count=len(unique)
 def step(self, f):
  t=f['time_s'];w=f['width'];h=f['height'];p=self.p;out=[]
  short=min(w,h);sx=w/short if p.get('focal',True) else 1.;sy=h/short if p.get('focal',True) else 1.
  mat=np.asarray(f['matrix']) if f['matrix'] is not None else np.eye(2,3)
  for tid,s in list(self.states.items()):
   if t-s['last']>5.:del self.states[tid];continue
   for o in s['q']:o[2]=mat[:,:2]@o[2]+mat[:,2]
  self.recent=[e for e in self.recent if t-e['time_s']<1.5]
  for d in f['detections']:
   if d['class_id'] not in self.classes:continue
   tid=d['track_id'];x1,y1,x2,y2=d['box'];bw=(x2-x1)/w;bh=(y2-y1)/h
   s=self.states.setdefault(tid,dict(first=t,last=t,peak=0.,q=deque(),since=np.full(self.count,np.nan),votes=np.zeros(self.count,dtype=bool),fired=False))
   gap=t-s['last'];s['last']=t;s['peak']=max(s['peak'],d['confidence'])
   if gap>p.get('max_gap_s',.4):s['q'].clear()
   # Confirmation reset matches the frozen calibration evaluator.
   if gap>.4:s['since'].fill(np.nan)
   if s['fired']:continue
   center=np.array([(x1+x2)/2,(y1+y2)/2])
   q=s['q'];q.append([t,math.log(max(bw*bh,1e-9)),center.copy(),center.copy()])
   while q and t-q[0][0]>p.get('history_s',.65):q.popleft()
   if len(q)<p.get('min_observations',3) or t-q[0][0]<p.get('min_span_s',.3)-1e-8:
    s['since'].fill(np.nan);continue
   times=np.array([o[0] for o in q]);dt=times-times.mean();den=max(float(dt@dt),1e-9)
   growth=float(dt@np.array([o[1] for o in q])/den)
   residual=dt@np.array([o[2] for o in q])/[w,h]/den*[sx,sy]
   raw=dt@np.array([o[3] for o in q])/[w,h]/den*[sx,sy]
   r=self.rules;velocity=np.where(r['velocity_mode']==0,raw[0],residual[0])
   speed=float(np.linalg.norm(residual));shift=r['lookahead_s']*velocity
   left=.5+(x1/w-.5)*sx;right=.5+(x2/w-.5)*sx;bottom=.5+(y2/h-.5)*sy
   good=((bh*sy>=r['minheight']) & (bw*sx<=r['maxwidth']) & (bottom>=r['minbottom'])
         & (right+shift>=.5-r['corridor']) & (left+shift<=.5+r['corridor'])
         & (s['peak']>=r['minconf']) & (t-s['first']>=r['minage'])
         & (growth>=r['expansion']) & (speed<=r['maxspeed'])
         & ((y2-y1)/max(1.,x2-x1)>=r['minaspect']))
   s['since'][~good]=np.nan;s['since'][good & np.isnan(s['since'])]=t
   s['votes'] |= good & (t-s['since']>=r['confirm_s']-1e-8)
   support=int(self.weights@s['votes'])
   if support<self.needed:continue
   s['fired']=True
   event=dict(d,event='approach',frame=f['frame'],time_s=t,rule_group='projected_spatial',
              growth_per_second=growth,center_speed=speed,
              voter_support=support,voters_total=int(self.weights.sum()),voters_needed=self.needed)
   duplicate=False
   for old in self.recent:
    a=np.asarray(old['box']);b=np.asarray(d['box'])
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    if inter/max(1.,min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2])))>.6:
     duplicate=True;break
   if not duplicate:out.append(event);self.recent.append(event)
  return out
