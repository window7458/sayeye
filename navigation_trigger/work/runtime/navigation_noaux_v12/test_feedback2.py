"""Causal behaviour checks; no video names or feedback times in runtime rules."""
from test_single_model import frame,detection
from single_model import SingleModelCore,noaux_config,team_candidates
from hazard_policy import HazardPolicy
import math


def test_person_and_almost_identical_scooter_warn_as_person_only():
    c=SingleModelCore(noaux_config('fixed'));events=[]
    for i in range(8):
        b=[240-i*3,100-i*3,360+i*3,400+i*5]
        ds=[detection(b,0,.7),detection([b[0]+5,b[1]+5,b[2]-5,b[3]-5],2,.8)]
        es,debug=c.step_observations(frame(i*.2,ds));events+=es
    assert len(events)==1 and events[0]['class_id']==0
    assert any(d.get('veto')=='overlapping_person_hypothesis' for d in debug['detections'])


def test_rider_above_a_separate_bicycle_is_not_suppressed():
    ds=team_candidates(frame(0,[detection([240,50,340,300],0,.8),detection([180,260,420,430],1,.8)]))
    assert len(ds)==2 and all(not d.get('veto') for d in ds)


def test_bottom_clipped_car_body_does_not_warn_after_class_changes():
    c=SingleModelCore();events=[]
    for i in range(12):
        b=[40-i,280-i*2,600+i,480]
        es,_=c.step_observations(frame(i*.2,[detection(b,4 if i<6 else 3,.9)]));events+=es
    assert not events


def test_bottom_only_obstacle_needs_observed_full_extent_or_expansion():
    c=SingleModelCore();events=[]
    for i in range(8):
        f=frame(i*.2,[detection([280-i,270,360+i,480],7,.8)])
        f['ego']['walk_mps']=1.
        es,_=c.step_observations(f);events+=es
    assert not events


def test_large_path_side_post_does_not_bypass_path_membership():
    c=SingleModelCore(noaux_config('fixed'));events=[]
    for i in range(8):
        es,_=c.step_observations(frame(i*.2,[detection([535-i,100-i*3,560+i,340+i*5],7,.8)]));events+=es
    assert not events


def test_front_approach_fallback_requires_forward_camera_and_both_dimensions():
    def run(heading,width_only=False):
        p=HazardPolicy(noaux_config('fixed'));events=[]
        for i in range(8):
            scale=math.exp(.4*i*.2)
            bh=65 if width_only else 65*scale;bw=80*scale
            d=dict(detection([320-bw/2,200-bh/2,320+bw/2,200+bh/2],4,.9),track_id=1)
            f=frame(i*.2,[d]);ctx=dict(f['ego'],path_heading_rad=heading,path_valid=True,horizon=230.,stationary=False)
            es,_=p.step(f,ctx);events+=es
        return events
    assert len(run(0))==1
    assert not run(math.radians(40))
    assert not run(0,True)


def test_same_frame_wheel_and_bicycle_frame_provide_one_observation():
    c=SingleModelCore(noaux_config('fixed'))
    ds=[detection([100,180,330,390],1,.7),detection([280,200,390,400],1,.8)]
    _,d=c.step_observations(frame(0,ds))
    assert len(d['detections'])==1 and d['decisions'][0]['observations']==1
    assert len(d['detections'][0]['component_boxes'])==2
