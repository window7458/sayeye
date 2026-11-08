"""Rebuild conservative head/face masks from measured boxes, without inference."""
import json,sys,bisect
from pathlib import Path
from prepare_events import ROOT,KEYS,RUNTIME

def head(box,w,h):
    x1,y1,x2,y2=box;bw=x2-x1;bh=y2-y1
    # Include head and neck; retain extra margin above the person box.
    end=min(y2,y1+max(.30*bh,.65*bw,20.))
    return [max(0,x1-.15*bw-8),max(0,y1-.08*bh-8),min(w,x2+.15*bw+8),min(h,end+8)]

def face(box,w,h):
    x,y,bw,bh=box
    return [max(0,x-.35*bw-6),max(0,y-.35*bh-6),min(w,x+1.35*bw+6),min(h,y+1.35*bh+6)]

def plausible_face(f,heads,w,h):
    x,y,bw,bh=f['box']
    if bw*bh<=.015*w*h or f['confidence']>=.70:return True
    # A giant low-confidence isolated road/foliage hypothesis is not a head.
    # Preserve it if independently detected person heads support its location.
    for x1,y1,x2,y2 in heads:
        overlap=max(0,min(x+bw,x2)-max(x,x1))*max(0,min(y+bh,y2)-max(y,y1))
        if overlap/max(1,bw*bh)>=.3:return True
    return False

def finalize(key):
    src=ROOT/'privacy_v12/masks_v2'/key
    if not (src/'run.json').exists():return False
    dst=ROOT/'privacy_v12/masks_review'/key
    if (dst/'run.json').exists() and json.loads((dst/'run.json').read_text()).get('mask_style')=='head_neck_margin_v3':return True
    dst.mkdir(parents=True,exist_ok=True)
    meta=json.loads((src/'run.json').read_text());w,h=meta['width'],meta['height'];team={}
    old=RUNTIME/'validation/observations'/key/'observations.jsonl'
    if old.exists():
        for row in map(json.loads,old.open()):
            team[row['frame']]=[d for d in row['detections'] if d['class_id']==0 and d['confidence']>=.15]
    rows=list(map(json.loads,(src/'detections.jsonl').open()));times=[r['time_s'] for r in rows]
    count=0;discarded=[];rejected_count=0
    manual_file=ROOT/'privacy_v12/manual_background_rejections.json'
    manual=json.loads(manual_file.read_text()).get(key,[]) if manual_file.exists() else []
    with (dst/'detections.jsonl').open('w') as output:
        for row in rows:
            persons=[]
            for p in row['persons']:
                reject=any(m['frame']==row['frame'] and m['box']==p['box'] and m['source_sha256']==meta['source_sha256'] for m in manual)
                if reject:rejected_count+=1
                else:persons.append(p)
            masks=[dict(box=head(p['box'],w,h),source='public_person',confidence=p['confidence']) for p in persons]
            a=bisect.bisect_left(times,row['time_s']-.35);b=bisect.bisect_right(times,row['time_s']+.35)
            heads=[head(p['box'],w,h) for r in rows[a:b] for p in r['persons']]
            for f in row['faces']:
                if plausible_face(f,heads,w,h):masks.append(dict(box=face(f['box'],w,h),source='face_yolo',confidence=f['confidence']))
                else:discarded.append(dict(frame=row['frame'],time_s=row['time_s'],**f))
            for fi in range(row['frame']-2,row['frame']+3):
                masks.extend(dict(box=head(d['box'],w,h),source='team_person',confidence=d['confidence']) for d in team.get(fi,[]))
            row['masks']=masks;output.write(json.dumps(row)+'\n');count+=1
    assert count==meta['sampled_frames']
    meta['mask_style']='head_neck_margin_v3';meta['temporal_union_seconds']=.32
    meta['discarded_large_isolated_low_confidence_faces']=len(discarded)
    meta['manually_rejected_background_regions']=rejected_count
    (dst/'discarded_large_faces.json').write_text(json.dumps(discarded,indent=2))
    (dst/'run.json').write_text(json.dumps(meta,indent=2));print('privacy finalized',key,flush=True);return True

if __name__=='__main__':
    for key in sys.argv[1:] or KEYS:finalize(key)
