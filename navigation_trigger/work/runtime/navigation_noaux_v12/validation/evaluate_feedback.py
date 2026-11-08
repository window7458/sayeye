"""Event-window agreement with the user's feedback, not object-level AP."""
import argparse,json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]

def family(e):
 if e['event'].startswith('light_'):return e['event'].removeprefix('light_')
 c=e['class_id']
 return 'person' if c==0 else 'two_wheel' if c in (1,2,3) else 'vehicle' if c in (4,5,6) else 'obstacle'

def evaluate(events,spec):
 used=set();desired=[];keep=[]
 for x in spec['desired']:
  hits=[(i,e) for i,e in enumerate(events) if i not in used and family(e)==x['family'] and x['start']-2<=e['time_s']<=x['end']+.5]
  hits=sorted(hits,key=lambda ie:abs(ie[1]['time_s']-(x['start']+x['end'])/2))[:x['count']]
  used.update(i for i,e in hits)
  desired.append(dict(x,hits=[round(e['time_s'],3) for _,e in hits],matched=len(hits)))
 for x in spec['keep']:
  hits=[(i,e) for i,e in enumerate(events) if i not in used and family(e)==x['family'] and abs(e['time_s']-x['time'])<=3]
  hits=sorted(hits,key=lambda ie:abs(ie[1]['time_s']-x['time']))[:1];used.update(i for i,e in hits)
  keep.append(dict(x,hits=[round(e['time_s'],3) for _,e in hits],matched=len(hits)))
 reject=[]
 for x in spec['suppress']:
  hits=[round(e['time_s'],3) for e in events if (x['family']=='any' or family(e)==x['family']) and abs(e['time_s']-x['time'])<=1.]
  reject.append(dict(x,hits=hits))
 return dict(desired=desired,keep=keep,suppress=reject,
             unmatched_events=[dict(time=round(e['time_s'],3),family=family(e),class_name=e['class'],event=e['event']) for i,e in enumerate(events) if i not in used])

def main(a):
 data=json.loads((ROOT/'validation/feedback.json').read_text());report={};count=Counter()
 for name,spec in data['videos'].items():
  p=ROOT/a.run/spec['split']/name/'events.json'
  if not p.exists():continue
  es=json.loads(p.read_text());r=evaluate(es,spec);report[name]=r
  ds=sum(d['matched'] for d in r['desired']);n=sum(d['count'] for d in r['desired']);ks=sum(d['matched'] for d in r['keep']);nk=len(r['keep'])
  count.update(desired_hit=ds,desired=n,keep_hit=ks,keep=nk,suppress_windows=len(r['suppress']),suppress_failed=sum(bool(d['hits']) for d in r['suppress']),unmatched=len(r['unmatched_events']),events=len(es),videos=1)
  print(name,f'desired {ds}/{n}, keep {ks}/{nk}, unmatched {len(r["unmatched_events"])}')
 result=dict(summary=dict(count),videos=report,limitations=['Train and Test both used for development.','Matching is family/time-only; visual identity review is necessary.','Desired tolerance: 2s early, 0.5s late. Keep tolerance: +/-3s.','Unmatched does not imply false alarm; feedback is not exhaustive.'])
 (ROOT/a.run/'feedback_evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(dict(count))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',default='validation/replay');main(p.parse_args())
