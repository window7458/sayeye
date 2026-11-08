import numpy as np
from hazard_policy import HazardPolicy,HazardConfig
from scene_context import SceneContext
from test_navigation import context,frame

def test_two_visible_people_keep_separate_warning_histories():
    p=HazardPolicy();events=[]
    for i in range(8):
        t=i*.2;f=frame(t,[250-i,180-i,350+i,400+i],cid=0)
        if i>=4:
            f['detections'].append(dict(f['detections'][0],track_id=2,box=[285-i,180-i,385+i,400+i]))
        es,_=p.step(f,context());events+=es
    assert {e['track_id'] for e in events}=={1,2}

def test_new_id_inherits_warning_before_reentering_risk_zone():
    p=HazardPolicy(HazardConfig(memory_s=1.));events=[]
    for i in range(30):
        t=i*.2
        f=frame(t,[270-i*2,180-i,370+i*2,410+i*2],cid=7,tid=1 if i<5 else 2)
        # Identity changes during a temporary path exclusion; overlap alone
        # must preserve the previously sent warning until the path returns.
        c=context(path_heading_rad=.7 if 5<=i<15 else 0.)
        es,_=p.step(f,c);events+=es
    assert len(events)==1

def test_railing_terminal_post_is_separated_from_horizontal_boundary():
    s=SceneContext();s.raw=np.full((384,216),15,np.uint8)
    s.raw[140:180,65:145]=4;s.raw[145:228,135:145]=4
    posts=[d for d in s.proposals(216,384) if d['semantic_kind']=='guardrail_terminal_post']
    assert len(posts)==1
    assert posts[0]['box'][2]-posts[0]['box'][0]<=12
    assert posts[0]['box'][3]==228

def test_vehicle_pixels_do_not_confirm_a_person():
    p=HazardPolicy();events=[]
    for i in range(8):
        f=frame(i*.2,[270-i,180-i,370+i,400+i],cid=0,surface_known=True,body_person_fraction=0.,body_vehicle_fraction=.9)
        es,_=p.step(f,context());events+=es
    assert not events

def test_scooter_prompt_does_not_override_visible_person():
    from object_tracks import DetectorFusion
    s=SceneContext();s.raw=np.full((100,100),19,np.uint8)
    f=frame(0,[260,120,380,440],cid=0);f['public']=None
    f['grounding_scooters']=[dict(box=[260,120,380,440],confidence=.8,label='electric kick scooter')]
    out=DetectorFusion().step(f,s)
    assert {d['class_id'] for d in out}=={0}

def test_scooter_rescue_rejects_pole_barrier_and_edge_fragments():
    from object_tracks import DetectorFusion
    s=SceneContext()
    for box in ([260,0,290,430],[0,300,640,340],[0,200,80,480]):
        f=frame(0,box,cid=7);f['public']=None
        f['grounding_scooters']=[dict(box=box,confidence=.8,label='electric kick scooter')]
        assert all(d['class_id']!=2 for d in DetectorFusion().step(f,s))

def test_surface_sampling_of_offscreen_box_is_unknown():
    s=SceneContext();s.raw=np.full((100,100),33,np.uint8)
    assert s.sample([-100,0,-5,200],640,480)==dict(surface_known=False)

def test_vehicle_contact_overrides_box_spilling_onto_sidewalk():
    p=HazardPolicy();events=[];reasons=[]
    for i in range(8):
        f=frame(i*.2,[200-i*2,180-i,360+i*2,400+i],cid=4,
            road_fraction=.45,sidewalk_fraction=.55,
            vehicle_road_fraction=1.,vehicle_sidewalk_fraction=0.)
        es,ds=p.step(f,context(user_surface=1));events+=es;reasons += [d['reason'] for d in ds]
    assert not events and 'road_traffic' in reasons

def test_near_post_and_occluded_vehicle_are_distinct():
    from object_tracks import separate_post_and_vehicle
    post=dict(class_id=7,semantic_kind='guardrail_terminal_post',box=[650,725,725,1130])
    vehicle=dict(class_id=2,box=[645,660,870,1050])
    assert separate_post_and_vehicle(post,vehicle,1920)

def test_giant_false_box_does_not_inherit_warning_history():
    p=HazardPolicy()
    for i in range(8):
        p.step(frame(i*.2,[270-i,180-i,370+i,400+i],cid=4),context())
    assert p.states[1]['fired']
    f=frame(1.6,[5,10,630,470],cid=4,tid=2)
    f['detections'][0]['confidence']=.1
    p.step(f,context())
    assert not p.states[2]['fired']

def test_confirmed_close_object_still_deduplicates_after_id_change():
    p=HazardPolicy();events=[]
    for i in range(8):
        es,_=p.step(frame(i*.2,[270-i,180-i,370+i,400+i],cid=4),context());events+=es
    for i in range(8,14):
        es,_=p.step(frame(i*.2,[0,20,640,470],cid=4,tid=2),context());events+=es
    assert len(events)==1

def test_large_vehicle_memory_cannot_hide_a_new_pole():
    p=HazardPolicy();events=[]
    for i in range(8):
        es,_=p.step(frame(i*.2,[180-i*3,100-i*2,500+i*3,420+i],cid=4),context());events+=es
    for i in range(8,16):
        es,_=p.step(frame(i*.2,[300-i,150-i,330+i,410+i],cid=7,tid=2),context());events+=es
    assert {e['class_id'] for e in events}=={4,7}
