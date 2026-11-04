"""Optimistic bbox opportunity, not trigger recall: any correct-class box in GT."""
import json
from pathlib import Path

def coverage(cache,labels):
    output={}
    for split in ['train','test']:
        rows=[]
        for video,gt in json.loads((Path(labels)/f'{split}.json').read_text()).items():
            p=Path(cache)/split/video
            if not (p/'complete.json').exists():continue
            frames=[json.loads(x) for x in (p/'observations.jsonl').open()]
            for label in gt:
                matches=[(f['time_s'],d['class'],d['confidence']) for f in frames if label['start_s']<=f['time_s']<=label['end_s'] for d in f['detections'] if d['class'] in label['classes']]
                rows.append(dict(video=video,label=label['id'],event=label['event'],interval=[label['start_s'],label['end_s']],classes=label['classes'],observations=len(matches),matched=bool(matches)))
        output[split]=dict(covered=sum(r['matched'] for r in rows),total=len(rows),rows=rows)
    return output

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--labels',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    out=coverage(a.cache,a.labels);Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(json.dumps(out,ensure_ascii=False,indent=2))
