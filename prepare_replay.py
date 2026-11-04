"""Freeze the input/geometry pair once, with source hashes, for rule-only tuning."""
import argparse,json,hashlib
from pathlib import Path
from replay import contexts

def prepare(cache,surface,out,allow_partial=False):
    reports=[]
    for split in ['train','test']:
        for p in sorted((Path(cache)/split).glob('*/complete.json')):
            src=p.parent;floor=Path(surface)/split/src.name
            if not (floor/'complete.json').exists():
                if allow_partial:continue
                raise RuntimeError(f'Incomplete ground data: {split}/{src.name}')
            metadata=json.loads(p.read_text())
            if metadata.get('camera_version')!=2:
                if allow_partial:continue
                raise RuntimeError(f'Camera cache needs refresh: {split}/{src.name}')
            dst=Path(out)/split/src.name;dst.mkdir(parents=True,exist_ok=True)
            if (dst/'complete.json').exists():continue
            fs=[json.loads(x) for x in (src/'observations.jsonl').open()]
            cs=list(contexts(fs,floor))
            with (dst/'frames.jsonl').open('w') as file:
                for f,c in zip(fs,cs):file.write(json.dumps(dict(observation=f,context=c))+'\n')
            report=dict(video=src.name,split=split,frames=len(fs),detector=metadata['detector'],weight_sha256=metadata['weight_sha256'],
                        source_sha256=hashlib.sha256((src/'observations.jsonl').read_bytes()).hexdigest(),
                        path_valid_fraction=sum(c['path_valid'] for c in cs)/len(cs),walk_valid_fraction=sum(c['walk_valid'] for c in cs)/len(cs),camera_valid_fraction=sum(f['camera']['camera_ok'] for f in fs)/len(fs))
            (dst/'complete.json').write_text(json.dumps(report,indent=2));reports.append(report);print(json.dumps(report),flush=True)
    return reports

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--surface',required=True);p.add_argument('--out',required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
    prepare(a.cache,a.surface,a.out,a.allow_partial)
