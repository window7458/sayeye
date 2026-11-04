"""Evaluate all three rule systems on the frozen 23-video observation stream."""
import argparse,json,time
from pathlib import Path
from simple_trigger import Config,SimpleTrigger,path_geometry,clock_direction
from replay import BboxReference
from vendor.light_online import LightRule
from evaluation import evaluate_events

ROOT=Path(__file__).resolve().parent

def compare(inputs,park,config,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    base=json.loads((ROOT/'vendor/source_final.json').read_text())['base']
    reports={};approach_reports={};people={};timings=[];gate_audit={};suppression={}
    for split in ['train','test']:
        labels=json.loads((ROOT/f'labels/{split}.json').read_text())
        streams={k:{} for k in ['park_B','bbox_reference','simple']}
        people[split]={k:0 for k in streams};gate_audit[split]={};suppression[split]={}
        for video in labels:
            src=Path(inputs)/split/video;original=Path(park)/split/video
            if not (src/'complete.json').exists() or not (original/'complete.json').exists():
                raise RuntimeError(f'Incomplete comparison: {split}/{video}')
            records=[json.loads(x) for x in (src/'frames.jsonl').open()]
            engine=SimpleTrigger(config);reference=BboxReference(base)
            light=LightRule(**base['light']);simple=[];bbox=[];signal=[]
            for r in records:
                f=r['observation'];started=time.perf_counter()
                simple+=engine.step(f,r['context'])[0];timings.append(time.perf_counter()-started)
                bbox+=reference.step(f)
                lights=light.step(f)
                for e in lights:
                    if 'box' in e:e['clock']=clock_direction(e['box'],f['width'],r['context']['focal_px'])
                signal+=lights;light.prune(f['time_s'])
            outside=[]
            by_frame={r['observation']['frame']:r for r in records}
            for e in simple:
                r=by_frame[e['frame']];f=r['observation']
                if not path_geometry(e['box'],r['context'],f['width'],f['height'],config)['in_path']:outside.append(e)
            gate_audit[split][video]=dict(approach_events=len(simple),outside_events=len(outside))
            assert not outside, f'Outside-box warning: {split}/{video}'
            suppression[split][video]=engine.suppressed
            park_events=[]
            for i,line in enumerate((original/'events_B.jsonl').read_text().splitlines()):
                event=json.loads(line);f=records[event['frame']-1]['observation']
                event.update(park_native_time_s=event['time_s'],park_sample_frame=event['frame'],
                             frame=f['frame'],time_s=f['time_s'],event='approach',order=i)
                park_events.append(event)
            for name,events in [('park_B',park_events),('bbox_reference',bbox),('simple',simple)]:
                people[split][name]+=sum(e['class']=='person' for e in events)
                streams[name][video]=[e for e in events if e['class']!='person']+signal
                dest=output/split/video;dest.mkdir(parents=True,exist_ok=True)
                (dest/f'{name}.json').write_text(json.dumps(events+signal,ensure_ascii=False,indent=2))
        reports[split]={k:evaluate_events(labels,v,split) for k,v in streams.items()}
        approach_labels={v:[e for e in ls if e['event']=='approach'] for v,ls in labels.items()}
        approach_reports[split]={k:evaluate_events(approach_labels,{v:[e for e in es if e['event']=='approach'] for v,es in streams[k].items()},split) for k in streams}
    import numpy as np
    result=dict(config=config.__dict__,scope='all 20 Train + 3 Test videos; both used for development',
                matching='original inclusive interval, same class and event, maximum one-to-one; no tolerance',
                incomplete_labels_note='FP means unmatched to the supplied labels; it is not a verified false hazard. Supplemental visual review is separate; labels are unchanged.',
                park_scope='unchanged B approach events, not voice postprocessing; common ZIP signal rule',
                reports=reports,approach_reports=approach_reports,person_alerts_unscored=people,strict_box_audit=gate_audit,suppressed_by_cooldown=suppression,
                rule_only_processing_ms=dict(median=float(np.median(timings))*1000,p95=float(np.percentile(timings,95))*1000,
                                            excludes='detector, tracking, optical flow, surface model, decoding, rendering'))
    (output/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',required=True);p.add_argument('--park',required=True)
    p.add_argument('--config',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    result=compare(a.inputs,a.park,Config(**json.loads(Path(a.config).read_text())),a.out)
    print(json.dumps({s:{k:v['summary'] for k,v in rs.items()} for s,rs in result['reports'].items()},indent=2))
