"""Conservative temporal union for offline anonymization, not for inference."""
import bisect,json
from pathlib import Path
import cv2,numpy as np

class PrivacyMask:
    def __init__(self,folder,manual_path=None,key=None):
        self.meta=json.loads((Path(folder)/'run.json').read_text())
        self.rows=list(map(json.loads,(Path(folder)/'detections.jsonl').open()))
        self.times=[r['time_s'] for r in self.rows]
        self.manual=[]
        if manual_path and Path(manual_path).exists():
            self.manual=json.loads(Path(manual_path).read_text()).get(key,[])

    def boxes(self,t):
        # Expand in time in both directions to cover detector gaps and entry/exit.
        a=bisect.bisect_left(self.times,t-.32);b=bisect.bisect_right(self.times,t+.32)
        boxes=[m['box'] for r in self.rows[a:b] for m in r['masks']]
        for r in self.manual:
            if r['start']<=t<=r['end']:boxes.append(r['box'])
        return boxes

    def apply(self,img,t):
        h,w=img.shape[:2];mask=np.zeros((h,w),np.uint8)
        for b in self.boxes(t):
            x1,y1,x2,y2=np.rint(b).astype(int)
            x1=max(0,x1);y1=max(0,y1);x2=min(w,x2);y2=min(h,y2)
            if x2>x1 and y2>y1:mask[y1:y2,x1:x2]=255
        if not mask.any():return 0
        # Merge overlapping masks so repeatedly resizing overlapping regions
        # cannot reintroduce a recognizable face texture.
        n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
        for x,y,bw,bh,area in stats[1:]:
            patch=img[y:y+bh,x:x+bw]
            coarse=cv2.resize(patch,(min(6,bw),min(6,bh)),interpolation=cv2.INTER_AREA)
            img[y:y+bh,x:x+bw]=cv2.resize(coarse,(bw,bh),interpolation=cv2.INTER_NEAREST)
        return n-1

    def verify_detector_coverage(self):
        # Every independent detector region is included at its source time.
        n=0
        for row in self.rows:
            boxes=self.boxes(row['time_s'])
            for m in row['masks']:
                assert m['box'] in boxes
                n+=1
        return n
