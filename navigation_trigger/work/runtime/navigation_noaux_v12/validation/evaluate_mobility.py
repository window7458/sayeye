"""Run the production annotation layer on frozen v10 causal tracking outputs.

Detector, tracker and hazard inputs are not rerun or tuned by this evaluation.
The original event payload must survive verbatim after stripping motion_*.
"""
import argparse, json, sys, copy
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'trigger'))
from mobility_state import MobilityEstimator,annotate_mobility


def main(source,out):
    out.mkdir(parents=True,exist_ok=True);summary=[]
    for p in sorted(source.glob('*/*/debug.jsonl')):
        key=p.parent.relative_to(source);dest=out/key;dest.mkdir(parents=True,exist_ok=True)
        events=json.loads((p.parent/'events.json').read_text());original=copy.deepcopy(events)
        byframe={}
        for e in events:byframe.setdefault(e['frame'],[]).append(e)
        estimator=MobilityEstimator();counts=Counter();n=0;tracks={}
        with (dest/'motion.jsonl').open('w') as output:
            for f in map(json.loads,p.open()):
                n+=1;annotate_mobility(estimator,f,byframe.get(f['frame'],[]));rows=[]
                for d in f['decisions']:
                    if d['class_id'] not in (1,2,3,4,5,6):continue
                    row={k:v for k,v in d.items() if k in ('track_id','class','class_id','box','confidence','reason') or k.startswith('motion_')}
                    rows.append(row);counts[d['motion_state']]+=1
                    tracks.setdefault(d['track_id'],[]).append(dict(time_s=f['time_s'],frame=f['frame'],**row))
                output.write(json.dumps(dict(time_s=f['time_s'],frame=f['frame'],width=f['width'],height=f['height'],objects=rows),ensure_ascii=False)+'\n')
        stripped=[{k:v for k,v in e.items() if not k.startswith('motion_')} for e in events]
        assert stripped==original, str(key)
        (dest/'events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2))
        # Intervals refer to a single tracker ID; never equate counts with unique objects.
        intervals=[]
        for tid,rows in tracks.items():
            segment=[]
            def flush():
                if not segment:return
                best=max(segment,key=lambda r:r['confidence'])
                intervals.append(dict(track_id=tid,start_s=segment[0]['time_s'],end_s=segment[-1]['time_s'],
                    state=segment[0]['motion_state'],observations=len(segment),class_name=best['class'],class_id=best['class_id'],
                    sample_time_s=best['time_s'],sample_frame=best['frame'],sample_box=best['box'],sample_confidence=best['confidence'],
                    sample_reason=best['motion_reason'],sample_evidence=best['motion_evidence']))
            for row in rows:
                if segment and (row['motion_state']!=segment[-1]['motion_state'] or row['time_s']-segment[-1]['time_s']>.45):
                    flush();segment=[]
                segment.append(row)
            flush()
        intervals.sort(key=lambda r:(r['start_s'],r['track_id']))
        (dest/'intervals.json').write_text(json.dumps(intervals,ensure_ascii=False,indent=2))
        item=dict(video=str(key),frames=n,vehicle_track_ids=len(tracks),observation_states=dict(counts),
                  alerts=len(events),vehicle_alerts=sum(e.get('class_id') in (1,2,3,4,5,6) for e in events),original_events_unchanged=True)
        summary.append(item);print(json.dumps(item),flush=True)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=ROOT/'validation/v10_final')
    parser.add_argument('--out',type=Path,default=ROOT/'validation/v11_mobility');a=parser.parse_args();main(a.source,a.out)
