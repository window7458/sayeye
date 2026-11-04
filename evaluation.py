"""Original inclusive-window maximum one-to-one evaluator. Labels are scoring-only."""
from copy import deepcopy
import numpy as np

def match_one_to_one(labels,events):
    edges=[]
    for l in labels:
        edges.append([j for j,e in enumerate(events) if l['start_s']<=e['time_s']<=l['end_s']
                      and l['event']==e['event'] and e['class'] in l['classes']
                      and (l.get('track_id') is None or l['track_id']==e['track_id'])])
    owners={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owners or augment(owners[j],seen):owners[j]=i;return True
        return False
    for i in range(len(labels)):augment(i,set())
    return {i:j for j,i in owners.items()},edges

def evaluate_events(labels_by_video,events_by_video,split='Train'):
    rows=[];details={}
    for vid,labels in labels_by_video.items():
        labels=deepcopy(labels)
        events=sorted(deepcopy(events_by_video.get(vid,[])),key=lambda e:(e['frame'],e['order']))
        pairs,edges=match_one_to_one(labels,events)
        inverse={j:i for i,j in pairs.items()}
        for j,e in enumerate(events):
            e.update(id=f'{vid}_trigger_{j+1:04d}',video=vid,status='TP' if j in inverse else 'FP',matched_label_id=labels[inverse[j]]['id'] if j in inverse else None)
        for i,l in enumerate(labels):
            l.update(status='TP' if i in pairs else 'FN',matched_event_id=events[pairs[i]]['id'] if i in pairs else None,candidate_event_ids=[events[j]['id'] for j in edges[i]])
        tp=len(pairs);fp=len(events)-tp;fn=len(labels)-tp
        row=dict(split=split,video=vid,TP=tp,FP=fp,FN=fn,
                 Precision=tp/(tp+fp) if tp+fp else None,Recall=tp/(tp+fn) if tp+fn else None,
                 F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
        rows.append(row);details[vid]=dict(labels=labels,events=events)
    tp=sum(r['TP'] for r in rows);fp=sum(r['FP'] for r in rows);fn=sum(r['FN'] for r in rows)
    summary=dict(split=split,TP=tp,FP=fp,FN=fn,Precision_total=tp/(tp+fp) if tp+fp else None,
                 Recall_total=tp/(tp+fn) if tp+fn else None,F1_total=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)
    for metric in ('Precision','Recall'):
        values=[r[metric] for r in rows if r[metric] is not None]
        summary[metric+'_mean']=float(np.mean(values)) if values else None
    return dict(summary=summary,by_video=rows,details=details)
