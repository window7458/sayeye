"""v7 webcam adapter with explicit camera geometry and bounded stream timing."""
import base64
from collections import Counter,deque
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
import zipfile
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'trigger'))
RUNTIME_VERSION='team-pt-only-4.2-risk-message'


def live_policy_config(camera_mode):
    from single_model import noaux_config
    if camera_mode not in ('fixed','egocentric'):raise ValueError('잘못된 카메라 모드입니다.')
    return noaux_config(camera_mode,
        evidence_history_s=4.2,evidence_max_gap_s=1.8,evidence_stale_s=5.)


def live_light_config():
    from navigation_config import LIGHT_CONFIG
    return dict(LIGHT_CONFIG,maxgap=1.8,max_known_gap=1.8,max_state_gap=3.6,max_confirmation_span=4.2)


def reset_pipeline(p):
    if hasattr(p,'reset'):
        p.reset();return
    from image_motion import ImageMotion
    from walking_direction import WalkingDirection
    from ego_motion import EgoMotion
    from scene_context import SceneContext,SurfaceFlow
    from object_tracks import DetectorFusion,ObjectTracker
    from hazard_policy import HazardPolicy
    from vendor.light_online import LightRule
    from navigation_config import LIGHT_CONFIG
    p.motion=ImageMotion();p.direction=WalkingDirection();p.ego=EgoMotion()
    p.surfaceflow=SurfaceFlow();p.scene=SceneContext()
    p.fusion=DetectorFusion(suppress_wearer=p.policy.config.suppress_wearer)
    p.tracker=ObjectTracker();p.policy=HazardPolicy(p.policy.config)
    p.lights=LightRule(**getattr(p,'light_config',LIGHT_CONFIG));p.count=0


def decode_frame(uri):
    if not isinstance(uri,str) or not uri.startswith('data:image/jpeg;base64,'):
        raise ValueError('JPEG 카메라 프레임 형식이 아닙니다.')
    if len(uri)>8_000_000:raise ValueError('프레임이 너무 큽니다.')
    raw=base64.b64decode(uri.split(',',1)[1],validate=True)
    img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if img is None:raise ValueError('카메라 프레임을 해독하지 못했습니다.')
    h,w=img.shape[:2]
    if min(h,w)<32 or max(h,w)>2560:raise ValueError('지원하지 않는 카메라 해상도입니다.')
    return img


def preview_jpeg(img,debug,events):
    h,w=img.shape[:2];scale=min(1.,720/w,540/h)
    out=cv2.resize(img,(round(w*scale),round(h*scale)))
    decisions=debug.get('decisions',[])
    if decisions and 'polygon' in decisions[0]:
        points=np.rint(np.asarray(decisions[0]['polygon'])*scale).astype(np.int32)
        cv2.polylines(out,[points],True,(50,200,50),2,cv2.LINE_AA)
    warned={e.get('track_id') for e in events}
    for d in debug.get('detections',[]):
        if d.get('confidence',0)<(.15 if d.get('class_id')==9 else .25):continue
        b=np.rint(np.asarray(d['box'])*scale).astype(int)
        color=(30,40,245) if d.get('track_id') in warned else (30,190,240)
        cv2.rectangle(out,tuple(b[:2]),tuple(b[2:]),color,3 if d.get('track_id') in warned else 1)
        label=f"{d.get('class','object')} {d.get('confidence',0):.2f}"
        if 'motion_state' in d:label+=f" [{d['motion_state']}]"
        cv2.putText(out,label,(max(0,b[0]),max(14,b[1]-4)),cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
    ok,jpg=cv2.imencode('.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,78])
    if not ok:raise RuntimeError('분석 결과 이미지를 만들지 못했습니다.')
    return 'data:image/jpeg;base64,'+base64.b64encode(jpg).decode('ascii')


class LiveRunner:
    def __init__(self,pipeline,device_name,log_root=None,sync=None,resetter=reset_pipeline):
        self.p=pipeline;self.device_name=device_name;self.sync=sync or (lambda:None)
        self.resetter=resetter;self.lock=threading.RLock()
        self.log_root=Path(log_root or ROOT/'live_logs');self.log_root.mkdir(parents=True,exist_ok=True)
        self.session=None;self.folder=None

    def reset(self,request):
        with self.lock:
            session=str(request.get('session',''))
            if not re.fullmatch(r'[A-Za-z0-9_-]{8,100}',session):return {'ok':False,'error':'잘못된 카메라 세션입니다.'}
            self.resetter(self.p);self.session=session;self.last_seq=0;self.last_t=-1.
            self.last_surface=-math.inf;self.last_grounding=-math.inf;self.count=0;self.event_count=0
            self.capture_gaps=deque(maxlen=8)
            self.folder=self.log_root/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+session[:8])
            self.folder.mkdir(parents=True,exist_ok=True)
            config=dict(device=self.device_name,session=session,grounding_enabled=self.p.grounding is not None,
                images_saved=False,source='laptop_browser_camera',clock='browser_capture_time',
                surface_enabled=False,public_enabled=False,model_count=1,runtime_rules=RUNTIME_VERSION,
                camera_mode=getattr(self.p,'camera_mode','egocentric'),public_every=getattr(self.p,'public_every',2),
                model_input_sizes={'custom':getattr(self.p,'imgsz',960),'crop':640},crop_enabled=self.p.crop_enabled,
                evidence_max_gap_s=getattr(getattr(self.p,'policy',None),'config',None).evidence_max_gap_s if hasattr(self.p,'policy') else None)
            (self.folder/'session.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
            return {'ok':True,'device':self.device_name,'grounding_enabled':self.p.grounding is not None,
                    'camera_mode':config['camera_mode'],'runtime_version':RUNTIME_VERSION}

    def infer(self,request):
        with self.lock:
            start=time.perf_counter()
            try:
                if self.session is None or request.get('session')!=self.session:
                    return {'ok':False,'stale':True,'error':'카메라 세션이 바뀌었습니다. 다시 시작하세요.'}
                seq=int(request['sequence']);t=float(request['capture_s'])
                if not math.isfinite(t) or t<0 or seq<=self.last_seq or t<=self.last_t:
                    raise ValueError('오래되거나 중복된 카메라 프레임입니다.')
                img=decode_frame(request['jpeg'])
                capture_gap=None if self.last_t<0 else t-self.last_t
                if getattr(self.p,'live_stream_timing',False):
                    if capture_gap is not None:self.capture_gaps.append(capture_gap)
                    # Preserve real timestamps and three observations. A slower
                    # stream needs a longer bounded window, not invented frames.
                    history=max(.85,min(4.2,2.2*max(self.capture_gaps,default=.2)))
                    self.p.policy.evidence.history=history
                    self.p.lights.max_confirmation_span=max(.9,history)
                client=request.get('previous_client_result')
                if isinstance(client,dict) and client.get('sequence')==self.last_seq and self.last_seq>0:
                    ms=client.get('response_ms')
                    if isinstance(ms,(int,float)) and math.isfinite(ms) and 0<=ms<=60000:
                        with (self.folder/'client_timing.jsonl').open('a',encoding='utf-8') as f:
                            f.write(json.dumps(dict(sequence=self.last_seq,response_ms=ms))+'\n')
                surface_due=False
                grounding_due=self.p.grounding is not None and t-self.last_grounding>=2.-1e-8
                self.sync();begin=time.perf_counter()
                events,debug=self.p.step(img,seq,t,surface_due,grounding_due)
                self.sync();infer_ms=(time.perf_counter()-begin)*1000
                self.last_seq=seq;self.last_t=t;self.count+=1
                if surface_due:self.last_surface=t
                if grounding_due:self.last_grounding=t
                self.event_count+=len(events)
                rendered=preview_jpeg(img,debug,events)
                reasons=dict(Counter(d['reason'] for d in debug.get('decisions',[])))
                row=dict(sequence=seq,capture_s=t,infer_ms=infer_ms,surface_due=surface_due,
                    grounding_due=grounding_due,detections=len(debug.get('detections',[])),
                    path_valid=debug.get('context',{}).get('path_valid',False),reasons=reasons,
                    decisions=debug.get('decisions',[]),light_decisions=debug.get('light_decisions',[]),
                    stage_ms=debug.get('stage_ms',{}),capture_gap_s=capture_gap,
                    context=debug.get('context',{}),frame_size=[img.shape[1],img.shape[0]],
                    sources=dict(Counter(d.get('source','unknown') for d in debug.get('detections',[]))),
                    history_window_s=self.p.policy.evidence.history if getattr(self.p,'live_stream_timing',False) else None)
                with (self.folder/'frames.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                with (self.folder/'events.jsonl').open('a',encoding='utf-8') as f:
                    for e in events:f.write(json.dumps(e,ensure_ascii=False)+'\n')
                return dict(ok=True,session=self.session,sequence=seq,capture_s=t,image=rendered,
                    events=[{k:e.get(k) for k in ['class','class_id','event','time_s','message','track_id','motion_state','motion_label','motion_reason','risk_type']} for e in events],
                    event_count=self.event_count,frames=self.count,infer_ms=infer_ms,
                    server_ms=(time.perf_counter()-start)*1000,detections=row['detections'],
                    reasons=reasons,light_decisions=row['light_decisions'],path_valid=row['path_valid'],
                    stage_ms=row['stage_ms'],capture_gap_s=capture_gap,sources=row['sources'],
                    history_window_s=row['history_window_s'],camera_mode=getattr(self.p,'camera_mode','egocentric'),
                    history=[{k:d.get(k) for k in ('track_id','class','observations','history_span_s','history_ready','reason','motion_state','motion_label','motion_reason')} for d in row['decisions']])
            except Exception as exc:
                if self.folder is not None:
                    with (self.folder/'errors.jsonl').open('a',encoding='utf-8') as f:
                        f.write(json.dumps({'error':type(exc).__name__+': '+str(exc)},ensure_ascii=False)+'\n')
                return {'ok':False,'error':type(exc).__name__+': '+str(exc)}

    def export_logs(self):
        with self.lock:
            if self.folder is None:raise RuntimeError('먼저 카메라를 시작해서 분석해 주세요.')
            dest=self.log_root/(self.folder.name+'_logs.zip')
            with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
                for f in self.folder.iterdir():
                    if f.is_file():z.write(f,f.name)
            return dest


def create_runner(warmup=True,camera_mode='fixed',imgsz=960,crop=True):
    import torch
    from single_model import Pipeline
    if not torch.cuda.is_available():raise RuntimeError('GPU를 사용할 수 없습니다. Colab에서 T4 GPU 런타임을 선택하세요.')
    torch.cuda.set_device(0)
    config=live_policy_config(camera_mode)
    p=Pipeline(str(ROOT/'trigger/models/final_10class_best.pt'),device='0',threads=2,
        config=config,camera_mode=camera_mode,imgsz=imgsz,crop=crop,profile_stages=True,light_config=live_light_config())
    p.live_stream_timing=True
    if warmup:
        print('첫 추론 준비 중입니다. 카메라는 아직 사용하지 않습니다.')
        p.step(np.zeros((720,1280,3),np.uint8),1,0.)
        torch.cuda.synchronize(0);reset_pipeline(p)
    return LiveRunner(p,torch.cuda.get_device_name(0),sync=lambda:torch.cuda.synchronize(0))
