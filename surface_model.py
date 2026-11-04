"""Existing Mapillary surface inference. Replay owns the causal cache lifetime.

The label grouping is from detection/trigger_hitbox/code/pass1_surface.py.
Output geometry follows the actual video aspect ratio; no portrait-only resize.
"""
from pathlib import Path
from collections import deque
import os,time
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
import cv2,numpy as np,torch
from transformers import AutoImageProcessor,Mask2FormerForUniversalSegmentation

MODEL='facebook/mask2former-swin-large-mapillary-vistas-semantic'
REVISION='4772b6bf101d91f2534c106dc524d906aeb3c68a'
GROUPS={1:('Sidewalk','Pedestrian Area','Curb Cut'),
        2:('Road','Parking','Bike Lane','Service Lane','Rail Track'),
        3:('Crosswalk - Plain','Lane Marking - Crosswalk'),4:('Curb',),
        5:('Pole','Utility Pole','Street Light','Traffic Sign Frame','Bench','Bike Rack','Fire Hydrant',
           'Junction Box','Mailbox','Phone Booth','Trash Can','Barrier','Fence','Guard Rail','Pothole','Vegetation','Terrain'),
        6:('Wall','Building')}

class SurfaceModel:
    def __init__(self,path=None,device='cpu',threads=2):
        torch.set_num_threads(threads);cv2.setNumThreads(1)
        options={'local_files_only':True} if path else {'revision':REVISION}
        src=str(path) if path else MODEL
        self.proc=AutoImageProcessor.from_pretrained(src,use_fast=False,**options)
        self.net=Mask2FormerForUniversalSegmentation.from_pretrained(src,**options).to(device).eval()
        self.device=device;self.threads=threads;self.lut=np.zeros(len(self.net.config.id2label),np.uint8)
        for g,names in GROUPS.items():
            for k,v in self.net.config.id2label.items():
                if v in names:self.lut[int(k)]=g
        self.calls=0;self.times=deque(maxlen=2048)
    def __call__(self,image):
        torch.set_num_threads(self.threads)
        h,w=image.shape[:2];factor=240/max(h,w);shape=(round(h*factor),round(w*factor))
        start=time.perf_counter()
        x=self.proc(images=cv2.cvtColor(image,cv2.COLOR_BGR2RGB),return_tensors='pt',size={'height':384,'width':384}).to(self.device)
        with torch.inference_mode():out=self.net(**x)
        raw=self.proc.post_process_semantic_segmentation(out,target_sizes=[shape])[0].cpu().numpy()
        self.calls+=1;self.times.append(time.perf_counter()-start)
        return self.lut[raw]
