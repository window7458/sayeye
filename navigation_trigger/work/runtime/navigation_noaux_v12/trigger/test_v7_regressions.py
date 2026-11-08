import numpy as np
from object_tracks import DetectorFusion
from scene_context import SceneContext
from vendor.light_online import LightRule
from navigation_config import LIGHT_CONFIG
from test_navigation import frame, context
from hazard_policy import HazardPolicy

def light_public(t):
    return dict(box=[280,80,305,150],confidence=.6,coco_class=9,
                color_features={'strict_100':[0,80,500],'strict_140':[0,80,500]},color_time_s=t)

def test_public_light_uses_only_current_pixels():
    fusion=DetectorFusion();scene=SceneContext()
    f=frame(0,[10,10,20,20]);f['detections']=[];f['public']=[light_public(0)]
    first=fusion.step(f,scene)
    assert len(first)==1 and first[0]['class_id']==9 and 'color_features' in first[0]
    f['time_s']=.2;f['public']=None
    assert fusion.step(f,scene)==[]

def test_public_and_custom_light_do_not_create_two_color_tracks():
    f=frame(0,[280,80,305,150]);f['detections'][0].update(class_id=9,color_features=light_public(0)['color_features'])
    f['public']=[light_public(0)]
    assert len(DetectorFusion().step(f,SceneContext()))==1

def test_light_diagnostics_distinguish_no_detection_and_unstable_color():
    rule=LightRule(**LIGHT_CONFIG)
    assert rule.step(dict(time_s=0,frame=1,detections=[]))==[]
    assert rule.diagnostics[0]['reason']=='no_light_detection'
    d=dict(light_public(.2),class_id=9,track_id=1)
    assert rule.step(dict(time_s=.2,frame=7,detections=[d]))==[]
    assert rule.diagnostics[0]['reason']=='awaiting_stable_color'

def test_missing_signal_does_not_emit_delayed_transition_after_reappearance():
    rule=LightRule(**LIGHT_CONFIG);events=[]
    for t,color in [(0,'red'),(.2,'red'),(.4,'red'),(3,'green'),(3.2,'green'),(3.4,'green')]:
        d=dict(light_public(t),class_id=9,track_id=1)
        if color=='red':d['color_features']={'strict_100':[80,0,500],'strict_140':[80,0,500]}
        events+=rule.step(dict(time_s=t,frame=round(t*30)+1,detections=[d]))
    assert events==[] and rule.state[1]=='green'

def test_sparse_color_samples_do_not_count_as_stable_confirmation():
    rule=LightRule(**LIGHT_CONFIG);events=[]
    for t,color in [(0,'red'),(.2,'red'),(.4,'red'),(1,'green'),(1.8,'green'),(2.6,'green')]:
        d=dict(light_public(t),class_id=9,track_id=1)
        if color=='red':d['color_features']={'strict_100':[80,0,500],'strict_140':[80,0,500]}
        events+=rule.step(dict(time_s=t,frame=round(t*30)+1,detections=[d]))
    assert events==[] and rule.diagnostics[0]['reason']=='sparse_color_observations'

def test_old_confidence_peak_cannot_validate_current_weak_object():
    from object_tracks import ObjectTracker
    tracker=ObjectTracker()
    for i in range(12):
        f=frame(i*.2,[250,170,350,410],cid=7)
        f['detections'][0]['confidence']=.9 if i==0 else .2
        d=tracker.step(f,f['detections'])[0]
    assert d['peak_confidence']==.9 and d['recent_peak_confidence']==.2

def test_two_parts_of_one_pole_share_identity_but_adjacent_poles_do_not():
    scene=SceneContext();scene.raw=np.full((200,120),15,np.uint8)
    scene.raw[60:180,30:40]=45;scene.raw[60:180,60:70]=45
    a=scene.sample([30,60,40,150],120,200)
    b=scene.sample([30,130,40,180],120,200)
    c=scene.sample([60,60,70,180],120,200)
    assert a['identity_component']==b['identity_component']
    assert a['identity_component']!=c['identity_component']

def test_surface_shadow_fragment_cannot_become_tree_warning():
    policy=HazardPolicy();events=[]
    for i in range(8):
        f=frame(i*.2,[280-i,170-i,330+i,390+i],cid=7,
                source='surface',semantic_kind='vegetation',body_flat_fraction=.75,body_vegetation_fraction=.25)
        es,ds=policy.step(f,context());events+=es
    assert not events and ds[0]['reason']=='sparse_vegetation_on_ground'
