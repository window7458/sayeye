import numpy as np
import pytest
from simple_trigger import Config,SimpleTrigger,path_geometry,path_polygon,clock_direction
from ego_motion import focus_of_expansion

def context():
 return dict(focal_px=700.,camera_cx=500.,horizon=300.,walk_mps=1.2,walk_valid=True,path_heading_rad=0.,path_valid=True,camera_shock=False)
def frame(t,b,tid=1,cid=4,matrix=None):
 return dict(frame=round(t*10)+1,time_s=t,width=1000,height=1000,matrix=np.eye(2,3).tolist() if matrix is None else matrix,camera={'camera_ok':True},detections=[dict(box=b,track_id=tid,class_id=cid,**{'class':{0:'person',1:'bicycle',2:'scooter',3:'motorcycle',4:'car',5:'bus',6:'other_vehicle',7:'obstacle',8:'stairs',9:'traffic_light'}[cid]},confidence=.8,order=0)])
def run(boxes,engine=None):
 e=engine or SimpleTrigger();events=[]
 for i,b in enumerate(boxes):events+=e.step(frame(i/10,b),context())[0]
 return events

def test_static_and_outside_growth_do_not_warn():
 assert not run([[450,400,550,650]]*20)
 assert not run([[20,400-i*4,90+i*3,950] for i in range(20)])

def test_central_expansion_warns_once():
 events=run([[450-3*i,450-3*i,550+3*i,650+3*i] for i in range(15)])
 assert len(events)==1 and events[0]['rule_group']=='vehicle'

def test_new_close_appearance_needs_no_positive_growth():
 events=run([[450,650,550,950]]*15)
 assert len(events)==1 and events[0]['rule_group']=='urgent'
 assert events[0]['time_s']>=.2

def test_clearly_shrinking_close_object_does_not_warn():
 assert not run([[450+2*i,650+2*i,550-2*i,950-2*i] for i in range(10)])

def test_outside_box_blocks_even_new_close_objects():
 assert not run([[150,600,250,980]]*15)

def test_camera_pan_does_not_become_object_entry():
 e=SimpleTrigger();out=[]
 for i in range(15):out+=e.step(frame(i/10,[100+40*i,650,200+40*i,950],matrix=[[1,0,40],[0,1,0]]),context())[0]
 assert not out

def test_true_lateral_entry_warns_without_expansion():
 e=SimpleTrigger();out=[]
 for i in range(10):out+=e.step(frame(i/10,[100+40*i,650,200+40*i,950]),context())[0]
 assert len(out)==1 and out[0]['rule_group']=='sudden_entry'

def test_old_track_reappearance_is_not_fresh_appearance():
 e=SimpleTrigger();out=[]
 for t in [0,.1,1.,1.1,1.2,1.3]:out+=e.step(frame(t,[450,650,550,950]),context())[0]
 assert not out

def test_shock_requires_new_confirmation():
 e=SimpleTrigger();out=[]
 for i in range(12):
  c=context();c['camera_shock']=i==2
  out+=e.step(frame(i/10,[450,650,550,950]),c)[0]
 assert len(out)==1 and out[0]['time_s']>=.6

def test_missing_flow_keeps_visible_bbox_growth():
 e=SimpleTrigger();out=[]
 for i in range(15):
  f=frame(i/10,[450-3*i,450-3*i,550+3*i,650+3*i]);f['matrix']=None;f['camera']['camera_ok']=False
  out+=e.step(f,context())[0]
 assert len(out)==1 and out[0]['rule_group']=='vehicle'

def test_duplicate_id_change_does_not_rewarn():
 e=SimpleTrigger();out=[]
 for i in range(15):out+=e.step(frame(i/10,[450,650,550,950],tid=1 if i<6 else 2),context())[0]
 assert len(out)==1

def test_same_class_cooldown_does_not_hide_its_suppression():
 e=SimpleTrigger();out=[]
 for i in range(12):
  b=[405,650,465,950] if i<6 else [535,650,595,950]
  out+=e.step(frame(i/10,b,tid=1 if i<6 else 2),context())[0]
 assert len(out)==1 and len(e.suppressed)==1
 assert e.suppressed[0]['reason']=='same_class_cooldown'

def test_distinct_classes_can_warn_during_same_class_cooldown():
 e=SimpleTrigger();out=[]
 for i in range(12):out+=e.step(frame(i/10,[450,650,550,950],tid=1 if i<6 else 2,cid=4 if i<6 else 0),context())[0]
 assert len(out)==2

def test_roi_and_drawing_agree_and_speed_extends_roi():
 c=context();cfg=Config();poly=path_polygon(c,cfg,1000,1000)
 g=path_geometry([450,400,550,600],c,1000,1000,cfg)
 assert g['in_path'] and poly[:,0].min()==g['rectangle'][0] and poly[:,1].min()==g['rectangle'][1]
 c['walk_mps']=2.2;assert path_polygon(c,cfg,1000,1000)[:,1].min()<poly[:,1].min()
 c['path_heading_rad']=.5;p=path_polygon(c,cfg,1000,1000);assert 0<p[:,0].mean()-500<=80

def test_no_absolute_time_or_frame_number_gate():
 def sequence(offset):
  e=SimpleTrigger();out=[]
  for i in range(15):
   f=frame(offset+i/10,[450-3*i,450-3*i,550+3*i,650+3*i]);f['frame']+=int(offset)*10
   out+=e.step(f,context())[0]
  return out
 a,b=sequence(0),sequence(100)
 assert len(a)==len(b)==1 and b[0]['time_s']-a[0]['time_s']==pytest.approx(100)

def test_timestamp_order_is_required():
 e=SimpleTrigger();f=frame(1,[450,450,550,650]);e.step(f,context())
 with pytest.raises(ValueError):e.step(f,context())

def test_expansion_center_sign():
 center=np.array([500.,300.]);scale=1.01;m=np.c_[np.eye(2)*scale,(1-scale)*center]
 np.testing.assert_allclose(focus_of_expansion(m),center)

def test_camera_estimation_is_resolution_invariant():
 import cv2
 from camera import estimate_camera
 rng=np.random.default_rng(9);p=rng.uniform([0,0],[640,480],(200,2)).astype(np.float32);q=p*1.01+[4,-3]+rng.normal(0,.2,p.shape);pairs=np.c_[p,q].astype(np.float32)
 cv2.setRNGSeed(0);m1,c1=estimate_camera(pairs,640,480);cv2.setRNGSeed(0);m2,c2=estimate_camera(pairs*3,1920,1440)
 assert c1['camera_ok'] and c2['camera_ok'];np.testing.assert_allclose(m1[:,:2],m2[:,:2],atol=1e-5);np.testing.assert_allclose(m1[:,2]*3,m2[:,2],atol=1e-3)

def test_optional_rearm_only_repeats_after_large_size_retreat():
 boxes=[[450-3*i,450-3*i,550+3*i,650+3*i] for i in range(15)]
 boxes+=[[460,470,540,630]]*5
 boxes+=[[450-3*i,450-3*i,550+3*i,650+3*i] for i in range(15)]
 assert len(run(boxes))==1
 assert len(run(boxes,SimpleTrigger(Config(rearm_area_ratio=.6))))==2

def test_trapezoid_excludes_bounding_rectangle_corner():
 c=context();cfg=Config();poly=path_polygon(c,cfg,1000,1000)
 assert poly[1,0]-poly[0,0]>poly[2,0]-poly[3,0]
 assert not path_geometry([305,480,350,520],c,1000,1000,cfg)['in_path']
 assert path_geometry([305,700,350,980],c,1000,1000,cfg)['in_path']

def test_wide_vehicle_covering_corridor_is_inside():
 assert path_geometry([0,200,1000,750],context(),1000,1000,Config())['in_path']

def test_fast_crossing_warns_before_extreme_close_range_without_growth():
 e=SimpleTrigger();out=[]
 for i in range(10):out+=e.step(frame(i/10,[100+40*i,450,300+40*i,750]),context())[0]
 assert len(out)==1 and out[0]['rule_group']=='sudden_entry'
 assert out[0]['box'][3]<900 and out[0]['growth_per_second']==pytest.approx(0,abs=1e-10)
 assert out[0]['clock']==11 and out[0]['priority']=='urgent'

def test_fast_crossing_does_not_bypass_corridor():
 e=SimpleTrigger();out=[]
 for i in range(5):out+=e.step(frame(i/10,[20+20*i,450,120+20*i,750]),context())[0]
 assert not out

def test_fast_camera_pan_at_mid_depth_does_not_warn():
 e=SimpleTrigger();out=[]
 for i in range(12):out+=e.step(frame(i/10,[100+40*i,450,300+40*i,750],matrix=[[1,0,40],[0,1,0]]),context())[0]
 assert not out

def test_clock_direction_is_camera_relative():
 assert clock_direction([100,0,200,500],1000,700)==11
 assert clock_direction([450,0,550,500],1000,700)==12
 assert clock_direction([800,0,900,500],1000,700)==1

@pytest.mark.parametrize('cid',range(9))
def test_entry_rule_covers_every_non_signal_class(cid):
 e=SimpleTrigger();out=[]
 for i in range(11):out+=e.step(frame(i/10,[100+40*i,450,200+40*i,750],cid=cid),context())[0]
 assert len(out)==1 and out[0]['rule_group']=='sudden_entry'
 assert out[0]['notice_category']=='object' and out[0]['class_id']==cid

def test_entry_from_top_edge_without_lateral_motion():
 e=SimpleTrigger();out=[]
 for i in range(10):out+=e.step(frame(i/10,[450,100+40*i,550,350+40*i],cid=0),context())[0]
 assert len(out)==1 and out[0]['rule_group']=='sudden_entry'
 assert out[0]['entry_evidence']['edge']=='top'

def test_vertical_camera_pan_is_not_entry():
 e=SimpleTrigger();out=[]
 for i in range(10):out+=e.step(frame(i/10,[450,100+40*i,550,350+40*i],cid=0,matrix=[[1,0,0],[0,1,40]]),context())[0]
 assert not out

def test_roi_moving_over_static_bbox_is_not_entry():
 e=SimpleTrigger();out=[]
 for i in range(12):
  c=context();c['path_heading_rad']=.08*i
  out+=e.step(frame(i/10,[650,400,750,700],cid=7),c)[0]
 assert not out

def test_single_outside_glitch_does_not_rearm():
 boxes=[[450,450,550,750]]*8+[[250,450,350,750]]+[[450,450,550,750]]*8
 assert not run(boxes)

def test_shrinking_object_still_warns_when_it_crosses_into_path():
 e=SimpleTrigger();out=[]
 for i in range(10):
  cx=800-40*i;half=60-2*i
  out+=e.step(frame(i/10,[cx-half,450+5*i,cx+half,800-5*i],cid=2),context())[0]
 assert len(out)==1 and out[0]['rule_group']=='sudden_entry'
 assert out[0]['growth_per_second']<0

def test_real_reentry_can_warn_again_after_a_previous_alert():
 boxes=[[100+40*i,450,200+40*i,750] for i in range(11)]
 boxes+=[[500,450,600,750]]*10
 boxes+=[[500-40*i,450,600-40*i,750] for i in range(11)]
 boxes+=[[100,450,200,750]]*6
 boxes+=[[100+40*i,450,200+40*i,750] for i in range(11)]
 out=run(boxes)
 assert len(out)==2 and all(e['rule_group']=='sudden_entry' for e in out)

def test_overlapping_class_duplicates_produce_one_entry_alert():
 e=SimpleTrigger();out=[]
 for i in range(11):
  f=frame(i/10,[100+40*i,450,200+40*i,750],cid=0)
  f['detections'].append(dict(f['detections'][0],track_id=2,class_id=2,**{'class':'scooter'},order=1))
  out+=e.step(f,context())[0]
 assert len(out)==1 and out[0]['notice_category']=='object'

def test_gap_cannot_reuse_old_outside_evidence():
 e=SimpleTrigger();out=[]
 for t,x in [(0,100),(.1,140),(.2,180),(1.,400),(1.1,440),(1.2,480),(1.3,520)]:
  out+=e.step(frame(t,[x,450,x+100,750],cid=0),context())[0]
 assert not out
