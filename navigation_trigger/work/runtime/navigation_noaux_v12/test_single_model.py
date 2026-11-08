import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'trigger'))
import numpy as np
import pytest
from single_model import CropScheduler,SingleModelCore,Pipeline,noaux_config,team_candidates
from hazard_policy import HazardPolicy

def detection(box,cid=0,confidence=.9,source='custom'):
    return dict(box=box,class_id=cid,**{'class':{0:'person',4:'car',9:'traffic_light'}.get(cid,'obstacle')},confidence=confidence,source=source)

def frame(t,ds):
    return dict(frame=int(t*100)+1,time_s=t,width=640,height=480,detections=ds,matrix=[[1.,0.,0.],[0.,1.,0.]],
        camera={'camera_ok':True},ego=dict(focal_px=460.,horizon=200.,camera_cx=320.,walk_mps=0.,walk_valid=True,camera_shock=False),
        direction=dict(valid=False,stationary=True),image_quality=dict(valid=True))

def test_auxiliary_observations_are_rejected():
    for source in ('public','surface','grounding','grounding_scooter'):
        with pytest.raises(ValueError):team_candidates(frame(0,[detection([200,100,400,450],source=source)]))

def test_old_semantic_cache_fields_cannot_leak_into_single_model_rules():
    d=detection([200,100,400,450]);d.update(road_fraction=1.,body_flat_fraction=1.,public_support=.9,identity_box=[1,2,3,4])
    out=team_candidates(frame(0,[d]))[0]
    assert not out['surface_known']
    assert all(k not in out for k in ('road_fraction','body_flat_fraction','public_support','identity_box'))

def test_crop_budget_coordinates_and_same_model_candidate_search():
    s=CropScheduler();ds=[detection([250,20,270,70],9,.3)]
    for t,expected in [(0,True),(.1,False),(.2,False),(.4,True),(.5,False),(.8,True)]:
        roi=s.choose(ds,640,480,t)
        assert (roi is not None)==expected
        if roi:
            x1,y1,x2,y2=roi['box'];assert 0<=x1<x2<=640 and 0<=y1<y2<=480

def test_same_frame_full_and_crop_do_not_invent_two_observations():
    c=SingleModelCore(noaux_config('fixed'))
    a=detection([220,100,420,440]);b=detection([222,100,419,442],source='custom_crop')
    es,d=c.step_observations(frame(0,[a,b]))
    assert not es and len(d['decisions'])==1 and d['decisions'][0]['observations']==1

def test_crop_only_candidate_gets_two_real_followup_frames_then_returns_to_budget():
    s=CropScheduler();roi=s.choose([],640,480,0)
    d=detection([200,200,250,330],7,.6,'custom_crop');s.observe([d],[],roi,0)
    assert s.choose([],640,480,.2)['kind']=='confirm_current_detection'
    assert s.choose([],640,480,.2) is None
    assert s.choose([],640,480,.4)['kind']=='confirm_current_detection'
    assert s.choose([],640,480,.6) is None

def test_camera_mode_does_not_disable_wearer_filter_for_walking():
    d=detection([120,300,520,479])
    assert team_candidates(frame(0,[d]),True)[0]['veto']=='wearer_body_fragment'
    assert 'veto' not in team_candidates(frame(0,[d]),False)[0]

def test_growing_person_warns_once_static_person_never_warns():
    for moving in (False,True):
        c=SingleModelCore(noaux_config('fixed'));events=[]
        for i in range(12):
            j=i if moving else 0
            es,debug=c.step_observations(frame(i*.2,[detection([220-3*j,180-4*j,420+3*j,440+2*j])]))
            events+=es
        assert len(events)==(1 if moving else 0)

def test_predicted_track_without_current_detection_never_warns():
    c=SingleModelCore(noaux_config('fixed'))
    c.step_observations(frame(0,[detection([220,150,420,440])]))
    for t in (.2,.4,.6):
        es,d=c.step_observations(frame(t,[]));assert not es and not d['detections']

def test_light_initial_color_is_not_transition_and_three_current_frames_required():
    c=SingleModelCore(noaux_config('fixed'));events=[]
    for i,color in enumerate(['red']*4+['green']*5):
        d=detection([310,50,340,150],9);r,g=(100,0) if color=='red' else (0,100)
        d['color_features']={'strict_100':[r,g,3000],'strict_140':[r,g,3000]}
        es,_=c.step_observations(frame(i*.2,[d]));events+=es
        if i<6:assert not events
    assert len(events)==1 and events[0]['event']=='light_red_to_green'

def test_long_gap_drops_old_approach_history():
    c=SingleModelCore(noaux_config('fixed',evidence_max_gap_s=1.8,evidence_history_s=4.2))
    for t in (0,.7,1.4):c.step_observations(frame(t,[detection([220,150,420,440])]))
    es,d=c.step_observations(frame(4.,[detection([200,100,440,460])]))
    assert not es and d['decisions'][0]['observations']==1

def test_boundary_gap_roundoff_does_not_erase_real_observations():
    c=SingleModelCore(noaux_config('fixed'))
    c.step_observations(frame(.2,[detection([220,150,420,440])]))
    c.step_observations(frame(.4,[]))
    _,d=c.step_observations(frame(.6000000000000001,[detection([220,150,420,440])]))
    assert d['decisions'][0]['observations']==2

def test_model_constructor_loads_one_local_pt_and_no_download(monkeypatch):
    import ultralytics
    calls=[]
    monkeypatch.setattr(ultralytics,'YOLO',lambda weights:calls.append(weights) or object())
    p=Pipeline('team.pt');assert calls==['team.pt'] and p.public is None and p.surface is None and p.grounding is None
    assert not any(name in sys.modules for name in ('grounded_obstacles','surface_model'))

def test_invalid_time_rejected_before_inference(monkeypatch):
    import ultralytics
    monkeypatch.setattr(ultralytics,'YOLO',lambda weights:object())
    p=Pipeline('team.pt')
    for t in (-1,float('nan'),float('inf')):
        with pytest.raises(ValueError):p.step(np.zeros((480,640,3),np.uint8),1,t)

def test_stationary_passing_car_gate_preserves_head_on_growth():
    # Use real evidence over several observations, without road semantics.
    def run(lateral):
        p=HazardPolicy(noaux_config('fixed'));events=[];reasons=[]
        for i in range(6):
            if lateral:b=[120+30*i,210,300+30*i,360]
            else:b=[230-9*i,200-6*i,410+9*i,350+6*i]
            f=frame(i*.2,[dict(detection(b,4),track_id=1,order=0)])
            ctx=dict(f['ego'],path_heading_rad=0.,path_valid=False,stationary=True)
            es,ds=p.step(f,ctx);events+=es;reasons += [d['reason'] for d in ds]
        return events,reasons
    e,r=run(True);assert not e and 'stationary_lateral_traffic' in r
    e,_=run(False);assert len(e)==1

def test_side_clipping_width_growth_is_not_depth_approach():
    p=HazardPolicy(noaux_config('fixed'));events=[]
    for i in range(5):
        f=frame(i*.2,[dict(detection([0,210,100+85*i,360],4),track_id=1,order=0)])
        ctx=dict(f['ego'],path_heading_rad=0.,path_valid=False,stationary=True)
        es,ds=p.step(f,ctx);events+=es
    assert not events
    assert ds[0]['raw_area_growth']>.5 and abs(ds[0]['growth'])<1e-8

@pytest.mark.parametrize('late',[False,True])
def test_already_visible_different_object_does_not_inherit_old_warning(late):
    p=HazardPolicy(noaux_config('fixed'));events=[]
    for i in range(10):
        t=i*.2;ds=[]
        if i<4:ds.append(dict(detection([220-2*i,150-3*i,420+2*i,420+3*i]),track_id=1,order=0,track_age=t))
        j=max(0,i-3)
        if not late or i>=3:
            ds.append(dict(detection([270-8*j,180-4*j,370+8*j,270+25*j]),track_id=2,order=1,
                           track_age=t-.6 if late else t,track_count=i-2 if late else i+1))
        f=frame(t,ds);ctx=dict(f['ego'],path_heading_rad=0.,path_valid=False,stationary=True)
        es,_=p.step(f,ctx);events+=es
    assert {e['track_id'] for e in events}=={1,2}
