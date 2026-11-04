"""Run Park's unchanged B warning code on exactly the same detector observations.

Only I/O coordinates are adapted: original source frame IDs become consecutive
sample IDs; original video timestamps are retained. Supplemental detection and
signal classifiers are absent. Shared ZIP signal events are added at scoring.
"""
import argparse,json,os,sys,time
from pathlib import Path
import cv2,numpy as np
from ego_motion import FlowRecorder

NAMES={0:'person',1:'bicycle',2:'scooter',3:'motorcycle',4:'car',5:'bus',6:'other_vehicle',7:'obstacle',8:'stairs',9:'traffic_light'}

def prepare(src,floor,dest):
    src=Path(src);floor=Path(floor);dest=Path(dest)
    if (dest/'prepared.json').exists():return
    source=json.loads((src/'complete.json').read_text());rows=[json.loads(x) for x in (src/'observations.jsonl').open()]
    dest.mkdir(parents=True,exist_ok=True);mapping={f['frame']:i+1 for i,f in enumerate(rows)}
    meta=dict(video=source['video'],fps=source['sample_hz'],n=len(rows),w=source['width'],h=source['height'],names=NAMES,sec=source['wall_s'])
    frames=[dict(f=i+1,t=f['time_s'],dets=[dict(box=d['box'],cls=d['class_id'],tid=d['track_id'],conf=d['confidence']) for d in f['detections']]) for i,f in enumerate(rows)]
    cap=cv2.VideoCapture(source['video'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);flow=FlowRecorder();pairs={};fi=0
    while cap.grab():
        fi+=1
        if fi not in mapping:continue
        ok,img=cap.retrieve()
        if not ok:raise RuntimeError('decode failed')
        k=mapping[fi];f=rows[k-1];a=flow.step(img,[d['box'] for d in f['detections']])
        if len(a):pairs[f'f{k}']=a
    cap.release();np.savez_compressed(dest/'flows.npz',**pairs)
    (dest/'dets.json').write_text(json.dumps(dict(meta=meta,frames=frames)));(dest/'events_B0.jsonl').write_text('')
    manifest=json.loads((floor/'complete.json').read_text());maps=[];ids=[]
    for i in manifest['selected_frames']:
        if i>rows[-1]['frame']:continue  # A trailing map beyond the sampled stream is unused.
        if i not in mapping:raise ValueError('Surface sampling is not aligned')
        maps.append(np.load(floor/f'{i:06d}.npz')['labels']);ids.append(mapping[i])
    np.savez_compressed(dest/'surface2.npz',frames=np.array(ids),labels=np.stack(maps))
    (dest/'prepared.json').write_text(json.dumps(dict(source=str(src),source_frames=[f['frame'] for f in rows],timestamps_preserved=True)))

def process(src,floor,dest):
    dest=Path(dest)
    if (dest/'complete.json').exists():return
    prepare(src,floor,dest)
    os.environ['LOWCONF']='0';os.environ['SURFACE']='1'
    from vendor import park_original
    park_original.run(str(dest),make_video=False)
    (dest/'complete.json').write_text(json.dumps(dict(implementation='unchanged detection:74b4a054 B events',detector='same 640/.5/ByteTrack observations',scope='approach events_B; shared ZIP light rule at evaluation')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--surface',required=True);p.add_argument('--out',required=True);a=p.parse_args();cv2.setNumThreads(1)
    for src in sorted(Path(a.cache).glob('*/*/complete.json')):
        floor=Path(a.surface)/src.parent.parent.name/src.parent.name
        if not (floor/'complete.json').exists():continue
        process(src.parent,floor,Path(a.out)/src.parent.parent.name/src.parent.name)
