"""Optional trapezoid sensitivity report; does not pick a config from partial GT.

Unmatched detections may be real, unlabeled hazards. Inspect the output events
visually before choosing parameters. This tool is not used by the trigger.
"""
import argparse,itertools,json,time
from pathlib import Path
from simple_trigger import Config,SimpleTrigger
from vendor.light_online import LightRule
from evaluation import evaluate_events
ROOT=Path(__file__).resolve().parent

def tune(inputs,base_config,out):
 labels=json.loads((ROOT/'labels/test.json').read_text())
 data={v:[json.loads(x) for x in (Path(inputs)/'test'/v/'frames.jsonl').open()] for v in labels}
 light_cfg=json.loads((ROOT/'vendor/source_final.json').read_text())['base']['light']
 fixed_light={}
 for v,rows in data.items():
  light=LightRule(**light_cfg);ev=[]
  for r in rows:ev+=light.step(r['observation']);light.prune(r['observation']['time_s'])
  fixed_light[v]=ev
 results=[]
 for near,far in itertools.product([.16,.20,.24],[.04,.06,.08]):
  cfg=dict(base_config,roi=dict(base_config['roi'],near_half=near,far_half=far));events={};crossings={}
  for v,rows in data.items():
   engine=SimpleTrigger(Config(**cfg));ev=[]
   for r in rows:ev+=engine.step(r['observation'],r['context'])[0]
   crossings[v]=[e for e in ev if e['rule_group']=='sudden_entry']
   events[v]=[e for e in ev if e['class']!='person']+fixed_light[v]
  report=evaluate_events(labels,events,'test');results.append(dict(config=cfg,summary=report['summary'],crossings=crossings,events=events))
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 (out/'candidates.json').write_text(json.dumps(results,indent=2))
 return dict(candidates=len(results),note='No automatic winner: labels are incomplete. config.json is not overwritten.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',required=True);p.add_argument('--config',default=str(ROOT/'config.json'));p.add_argument('--out',required=True);a=p.parse_args()
 print(json.dumps(tune(a.inputs,json.loads(Path(a.config).read_text()),a.out),indent=2))
