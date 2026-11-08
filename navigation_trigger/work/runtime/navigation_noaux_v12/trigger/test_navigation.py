import math
import cv2,numpy as np
from walking_direction import recover_direction,intrinsic
from hazard_policy import HazardPolicy,HazardConfig,corridor_geometry
from object_tracks import ObjectTracker
from scene_context import SceneContext

def test_camera_rotation_and_translation_are_separate():
    rng=np.random.default_rng(22);xyz=np.c_[rng.uniform(-3,3,150),rng.uniform(-2,2,150),rng.uniform(4,18,150)]
    k=intrinsic(640,480,500);r,_=cv2.Rodrigues(np.array([0.,-.13,0.]))
    displacement=np.array([.35,0.,.6]);other=(xyz-displacement)@r.T
    def project(x):
        p=x@k.T;return (p[:,:2]/p[:,2:]).astype(np.float32)
    pose=recover_direction(project(xyz),project(other),k)
    assert pose is not None
    expected=r@displacement
    assert abs(pose['heading_rad']-math.atan2(expected[0],expected[2]))<.03
    assert recover_direction(project(xyz),project(xyz@r.T),k) is None

def context(**kw):
    return dict(dict(focal_px=500.,horizon=200.,camera_cx=320.,walk_mps=1.,walk_valid=True,
                     path_heading_rad=0.,path_valid=True,camera_shock=False,user_surface=1,surface_confidence=1.),**kw)
def frame(t,box,cid=4,tid=1,**kw):
    return dict(time_s=t,frame=int(t*30)+1,width=640,height=480,matrix=[[1,0,0],[0,1,0]],camera={'camera_ok':True},
                detections=[dict(box=box,class_id=cid,**{'class':{0:'person',4:'car',7:'obstacle'}[cid]},track_id=tid,confidence=.9,order=0,**kw)])

def test_waiting_on_crosswalk_does_not_mean_road_vehicle_is_safe_for_everyone():
    cfg=HazardConfig(confirm_s=0.)
    waiting=HazardPolicy(cfg);walking=HazardPolicy(cfg);blocked=[];warn=[]
    for i in range(10):
        t=i*.2;b=[250-i*2,260-i,390+i*2,400+i*2]
        f=frame(t,b,road_fraction=.95,sidewalk_fraction=0.)
        es,_=waiting.step(f,context(walk_mps=.1,user_surface=3));blocked+=es
        es,_=walking.step(f,context(walk_mps=1.,user_surface=2));warn+=es
    assert not blocked
    assert len(warn)==1

def test_same_track_is_not_rearmed_by_a_later_entry_or_class_change():
    policy=HazardPolicy(HazardConfig(confirm_s=0.));events=[]
    for i in range(25):
        box=[260-i,250-i,380+i,390+i*2]
        f=frame(i*.2,box,cid=4 if i<12 else 7)
        es,_=policy.step(f,context());events+=es
    assert len(events)==1

def test_two_distinct_nearby_obstacles_do_not_share_class_cooldown():
    policy=HazardPolicy(HazardConfig(confirm_s=0.));events=[]
    for i in range(8):
        f=frame(i*.2,[265-i,270-i,290+i,405+i],cid=7)
        f['detections'].append(dict(f['detections'][0],track_id=2,box=[350-i,270-i,375+i,405+i]))
        es,_=policy.step(f,context());events+=es
    assert {e['track_id'] for e in events}=={1,2}

def test_corridor_moves_with_translation_not_camera_centre():
    straight=corridor_geometry([270,280,310,400],context(),640,480,HazardConfig())
    turned=corridor_geometry([270,280,310,400],context(path_heading_rad=.45),640,480,HazardConfig())
    assert straight['in_path'] and not turned['in_path']

def test_tracker_keeps_identity_after_two_wheeler_class_switch():
    tracker=ObjectTracker();ids=[]
    for i in range(6):
        f=frame(i*.2,[260,250,380,400]);d=dict(f['detections'][0],class_id=1 if i<3 else 3)
        ids.append(tracker.step(f,[d])[0]['track_id'])
    assert len(set(ids))==1

def test_unknown_semantic_pixels_are_never_obstacle_proposals():
    scene=SceneContext();scene.raw=np.full((200,120),255,np.uint8)
    assert scene.proposals(600,1000)==[]

def test_semantic_cache_expires_without_future_frame_access():
    scene=SceneContext();f=frame(0,[260,250,380,400]);f['ego']=context();raw=np.full((100,100),15,np.uint8)
    ctx=scene.step(f,raw);assert ctx['user_surface']==1
    f['time_s']=2.;ctx=scene.step(f);assert ctx['surface_age_s'] is None

def test_tree_pixels_are_not_flat_ground_or_shadow():
    scene=SceneContext();scene.raw=np.full((100,100),30,np.uint8)
    d=scene.sample([20,5,70,90],100,100)
    assert d['body_vegetation_fraction']==1
    assert d['body_flat_fraction']==0

def test_blank_frames_clear_held_detections():
    from object_tracks import DetectorFusion
    from vision_features import image_quality
    fusion=DetectorFusion();fusion.public=[{'box':[1,1,10,10],'confidence':.9,'coco_class':0}]
    f=frame(0,[260,250,380,400]);f['image_quality']=image_quality(np.zeros((480,640,3),np.uint8))
    assert not f['image_quality']['valid']
    assert fusion.step(f,SceneContext())==[]
    assert not fusion.public

def test_person_does_not_take_a_nearby_pole_track():
    tracker=ObjectTracker();f=frame(0,[300,80,325,400],cid=7)
    a=tracker.step(f,f['detections'])[0]
    f=frame(.2,[260,100,370,400],cid=0)
    b=tracker.step(f,f['detections'])[0]
    assert a['track_id']!=b['track_id']

def test_vertical_parts_of_one_trunk_match_but_two_bollards_do_not():
    from object_tracks import same_vertical_object
    assert same_vertical_object([300,0,330,300],[301,50,332,500])
    assert not same_vertical_object([300,200,330,450],[350,200,380,450])

def test_bright_housing_is_not_a_signal_transition():
    from vendor.light_online import LightRule
    from navigation_config import LIGHT_CONFIG
    rule=LightRule(**LIGHT_CONFIG);events=[]
    # Green, two dark/blinking frames with orange housing, green, then real red.
    colors=[(20,200,5)]*3+[(150,0,5)]*2+[(20,200,5)]*3+[(350,0,300)]*3
    for i,(red,green,bright_red) in enumerate(colors):
        d=dict(box=[100,50,150,180],class_id=9,track_id=1,confidence=.9,
               color_features={'strict_100':[red,green,3000],'strict_140':[bright_red,green,3000]})
        events+=rule.step(dict(frame=i+1,time_s=i*.2,detections=[d]))
    assert [e['event'] for e in events]==['light_green_to_red']
    assert events[0]['time_s']==2.

def test_road_support_is_not_lost_when_vehicle_contact_patch_is_occluded():
    engine=HazardPolicy();events=[]
    for i in range(10):
        f=frame(i*.2,[245-i*3,220-i,395+i*3,400+i],road_fraction=1.,sidewalk_fraction=0.,
                vehicle_road_fraction=.4,vehicle_sidewalk_fraction=0.)
        es,_=engine.step(f,context(walk_mps=.1,user_surface=3));events+=es
    assert events==[]

def test_large_hand_box_is_vetoed_but_upright_person_is_kept():
    from object_tracks import DetectorFusion
    scene=SceneContext();scene.raw=np.full((100,100),19,np.uint8)
    f=frame(0,[100,150,550,480],cid=0);f['public']=None
    d=DetectorFusion().step(f,scene)[0]
    assert d['veto']=='wearer_body_fragment'
    f=frame(0,[260,60,380,460],cid=0);f['public']=None
    assert not DetectorFusion().step(f,scene)[0].get('veto')

def test_close_tall_person_is_not_treated_as_a_wearers_hand():
    from object_tracks import DetectorFusion
    scene=SceneContext();scene.raw=np.full((192,108),19,np.uint8)
    f=frame(0,[454,523,1080,1893],cid=0);f.update(width=1080,height=1920,public=None)
    assert not DetectorFusion().step(f,scene)[0].get('veto')

def test_bad_horizon_does_not_turn_an_upper_frame_pole_into_a_near_obstacle():
    engine=HazardPolicy();events=[]
    for i in range(8):
        f=frame(i*.2,[300-i,20,330+i,230+i*2],cid=7)
        es,ds=engine.step(f,context(horizon=0.));events+=es
    assert not events
    assert ds[0]['reason'] in ('insufficient_near_field_support','tall_obstacle_not_near')

def test_horizontal_barrier_above_near_ground_band_is_still_eligible():
    engine=HazardPolicy();events=[]
    for i in range(8):
        f=frame(i*.2,[100-i,200-i,540+i,230+i],cid=7,semantic_kind='horizontal_barrier')
        es,_=engine.step(f,context(horizon=0.));events+=es
    assert len(events)==1
