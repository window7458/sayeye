"""Regression cases for slow webcam delivery; no camera or GPU is required."""
import numpy as np
from live_colab import live_policy_config,live_light_config,reset_pipeline
from hazard_policy import HazardPolicy,HazardConfig
from bbox_evidence import Evidence
from object_tracks import DetectorFusion
from scene_context import SceneContext
from vendor.light_online import LightRule
from types import SimpleNamespace


def context(**extra):
    return dict(dict(focal_px=500.,horizon=200.,camera_cx=320.,walk_mps=0.,walk_valid=True,
                     path_heading_rad=0.,path_valid=False,camera_shock=False,user_surface=1,surface_confidence=1.),**extra)


def frame(t,box,tid=1):
    return dict(time_s=t,frame=round(t*100)+1,width=640,height=480,
                matrix=[[1,0,0],[0,1,0]],camera={'camera_ok':True},
                detections=[dict(box=box,class_id=0,**{'class':'person'},track_id=tid,confidence=.9,order=0)])


def test_slow_stream_preserves_three_real_observations_and_warns_once():
    old=HazardPolicy();new=HazardPolicy(live_policy_config('fixed'));old_events=[];new_events=[]
    for i,t in enumerate([0.,.7,1.4,2.1,2.8,3.5]):
        f=frame(t,[280-8*i,250-8*i,360+8*i,410+3*i])
        a,_=old.step(f,context());b,ds=new.step(f,context());old_events+=a;new_events+=b
    assert not old_events
    assert len(new_events)==1 and new_events[0]['time_s']>=1.4
    assert ds[0]['observations']>=3


def test_static_near_person_does_not_warn_just_because_history_is_longer():
    new=HazardPolicy(live_policy_config('fixed'));events=[]
    for t in np.arange(0,7,.7):
        a,ds=new.step(frame(float(t),[220,100,420,450]),context());events+=a
    assert not events and ds[0]['reason']=='no_approach_evidence'


def test_same_large_person_is_exempt_from_wearer_filter_only_in_fixed_mode():
    scene=SceneContext();scene.raw=np.full((100,100),19,np.uint8)
    f=frame(0,[100,2,530,470]);f['public']=None
    assert DetectorFusion().step(f,scene)[0]['veto']=='wearer_body_fragment'
    assert not DetectorFusion(suppress_wearer=False).step(f,scene)[0].get('veto')
    assert live_policy_config('egocentric').suppress_wearer


def test_long_disconnect_or_camera_shock_discards_preceding_evidence():
    for shock in (False,True):
        e=Evidence(history=4.2,max_gap_s=1.8,stale_s=5.)
        for t in (0.,.7,1.4):e.step(frame(t,[220,100,420,450]),context())
        t=2.1 if shock else 4.
        row=e.step(frame(t,[150,60,490,470]),context(camera_shock=shock))[0]
        assert row['n']==1 and not row['observed']


def light(t,color):
    r,g=(200,0) if color=='red' else (0,200)
    return dict(time_s=t,frame=round(t*100)+1,detections=[dict(track_id=1,class_id=9,
        confidence=.9,box=[100,50,140,180],color_features={'strict_100':[r,g,3000],'strict_140':[r,g,3000]})])


def test_sparse_signal_transition_needs_three_new_color_observations():
    rule=LightRule(**live_light_config());events=[]
    for i,color in enumerate(['red']*3+['green']*3+['green']*3):
        got=rule.step(light(i*.7,color));events+=got
        if i<5:assert not got
    assert [e['event'] for e in events]==['light_red_to_green']
    assert events[0]['confirmation_observations']==3


def test_signal_after_a_long_gap_is_initial_state_not_a_known_transition():
    rule=LightRule(**live_light_config())
    for t in (0,.7,1.4):assert not rule.step(light(t,'red'))
    for t in (6,6.7,7.4):assert not rule.step(light(t,'green'))


def test_reset_preserves_fixed_camera_and_slow_stream_settings():
    p=SimpleNamespace(policy=HazardPolicy(live_policy_config('fixed')),light_config=live_light_config())
    reset_pipeline(p)
    assert not p.fusion.suppress_wearer
    assert p.policy.evidence.max_gap_s==1.8
    assert p.lights.maxgap==1.8
