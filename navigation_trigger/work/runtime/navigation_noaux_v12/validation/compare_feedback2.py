"""Report requested windows and changed warning identities without scoring unlabeled events as false positives."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'trigger'))
from object_tracks import iou

def main(a):
    spec=json.loads((ROOT/'validation/feedback2.json').read_text());report={}
    old={};new={};baseline_debug={}
    for p in a.old.glob('*/*/events.json'):
        key=str(p.parent.relative_to(a.old));old[key]=json.loads(p.read_text())
        new[key]=json.loads((a.new/key/'events.json').read_text())
        baseline_debug[key]={f['frame']:f for f in map(json.loads,(p.parent/'debug.jsonl').open())}
    for group in ['suppress','single_warning','desired']:
        rows=[]
        for item in spec[group]:
            key=item['video'];lo=item['start'];hi=item['end']
            get=lambda es:[dict(time_s=e['time_s'],class_name=e['class'],class_id=e['class_id'],track_id=e['track_id']) for e in es if lo<=e['time_s']<=hi]
            rows.append(dict(item,before=get(old.get(key,[])),after=get(new.get(key,[]))))
        report[group]=rows
    # Same-frame overlap maps new events to baseline identities. Identity changes
    # and part boxes mean this is diagnostic, not an object-level accuracy score.
    pairs=[]
    for key,es in new.items():
        old_times={}
        for e in old[key]:old_times.setdefault(e['track_id'],[]).append(e['time_s'])
        for e in es:
            if e['class_id']==9:continue
            f=baseline_debug[key][e['frame']]
            choices=[(iou(e['box'],d['box']),d) for d in f['detections'] if d['class_id']!=9]
            if not choices:continue
            ov,d=max(choices,key=lambda x:x[0])
            pairs.append(dict(video=key,new_time=e['time_s'],new_class=e['class'],new_track=e['track_id'],baseline_track=d['track_id'],box_iou=ov,baseline_warning_times=old_times.get(d['track_id'],[])))
    report['identity_diagnostics']=pairs
    report['summary']=dict(videos=len(new),old_events=sum(map(len,old.values())),new_events=sum(map(len,new.values())),
        old_lights=sum(e['class_id']==9 for es in old.values() for e in es),new_lights=sum(e['class_id']==9 for es in new.values() for e in es),
        suppress_windows_with_baseline_alerts=sum(bool(x['before']) for x in report['suppress'] if not x.get('unresolvable')),
        those_windows_now_empty=sum(bool(x['before']) and not x['after'] for x in report['suppress'] if not x.get('unresolvable')),
        repeated_scenes_with_exactly_one_warning=sum(len(x['after'])==1 for x in report['single_warning']),repeated_scenes=len(report['single_warning']))
    report['limitations']=['Window counts alone do not prove suppression: inspect later alarms for the same identity.',
        'Train11 23/33-second vehicles reappear later and are not fully suppressed.',
        'Desired target identity requires visual review; a nearby pole is not a detected bench/barrier arm.',
        'These videos were used for development, not independent holdout evaluation.']
    (a.new/'feedback2_evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report['summary']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);main(p.parse_args())
