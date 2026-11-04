"""Streaming counterpart of lights.light_events; current/past frames only."""
from collections import defaultdict,deque

class LightRule:
 def __init__(self,mode='hsv_100_0.1',fraction=.002,floor=2,dominance=1.2,stable=2,minconf=.15,maxaspect=1.5,maxgap=.5,global_cooldown=2.,ignore_unknown=False,stable_red=None,max_known_gap=.3):
  self.max_known_gap=max_known_gap;self.last_known={};self.mode=mode;self.fraction=fraction;self.floor=floor;self.dominance=dominance;self.stable=stable;self.stable_red=stable if stable_red is None else stable_red
  self.minconf=minconf;self.maxaspect=maxaspect;self.maxgap=maxgap;self.cooldown=global_cooldown;self.ignore_unknown=ignore_unknown
  self.queues=defaultdict(lambda:deque(maxlen=max(stable,self.stable_red)));self.times=defaultdict(lambda:deque(maxlen=max(stable,self.stable_red)));self.state={};self.last={};self.fired=set();self.global_last={}
 def step(self,f):
  events=[]
  for d in f['detections']:
   if d['class_id']!=9:continue
   tid=d['track_id'];t=f['time_s'];x1,y1,x2,y2=d['box']
   if d.get('peak_confidence',d['confidence'])<self.minconf or (x2-x1)/max(1,y2-y1)>self.maxaspect:continue
   r,g,area=d['color_features'][self.mode];mn=max(self.floor,int(area*self.fraction))
   color='red' if r>=mn and r>self.dominance*g else ('green' if g>=mn and g>self.dominance*r else 'unknown')
   if (tid in self.last and t-self.last[tid]>self.maxgap) or (self.ignore_unknown and t-self.last_known.get(tid,-1e20)>self.max_known_gap+1e-9):self.queues[tid].clear();self.times[tid].clear()
   self.last[tid]=t
   if color=='unknown' and self.ignore_unknown:continue
   if color!='unknown':self.last_known[tid]=t
   q=self.queues[tid];q.append(color);self.times[tid].append(t)
   required=self.stable_red if color=='red' and self.state.get(tid)=='green' else self.stable
   if len(q)<required or color=='unknown' or any(c!=color for c in list(q)[-required:]):continue
   prev=self.state.get(tid);self.state[tid]=color
   if prev is None or prev==color:continue
   kind=f'light_{prev}_to_{color}';key=(tid,kind)
   # A later real signal cycle must be eligible again for the same track.
   # Stable-state changes and the time cooldown still suppress duplicates.
   self.fired.discard((tid,f'light_{color}_to_{prev}'))
   if key in self.fired:continue
   self.fired.add(key)
   if t-self.global_last.get(kind,-1e20)<self.cooldown:continue
   self.global_last[kind]=t
   events.append(dict(d,event=kind,color=color,frame=f['frame'],time_s=t,confirmation_span_s=t-list(self.times[tid])[-required],confirmation_observations=required))
  return events
 def prune(self,t,ttl=30.):
  expired={tid for tid,last in self.last.items() if t-last>ttl}
  for tid in expired:
   self.last_known.pop(tid,None);self.last.pop(tid,None);self.queues.pop(tid,None);self.times.pop(tid,None);self.state.pop(tid,None)
  self.fired={key for key in self.fired if key[0] not in expired}
