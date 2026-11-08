"""Motion attribution and integration checks, using causal synthetic observations."""
import copy
import pytest
from test_single_model import frame, detection
from mobility_state import MobilityEstimator, annotate_mobility
from single_model import SingleModelCore
from live_colab import live_policy_config


def sample(t, closing=1.2, lateral=0., walk=1.2, cid=4, still=False):
    height={1:1.1,2:1.1,3:1.2,4:1.5,5:3.,6:2.}[cid]
    # Upright object at Z=10, observed with focal=1000.
    bh=height*100.; hg=closing/10.
    f=dict(time_s=t,width=1000,height=1000,camera={'camera_ok':True},
           context=dict(focal_px=1000.,walk_mps=walk,walk_valid=True,stationary=still))
    r=dict(track_id=1,class_id=cid,box=[350,600-bh,650,600],height_growth=hg,width_growth=hg,
           vx=lateral/10.,residual_speed=abs(lateral)/10.,confidence=.9,median_confidence=.9,
           observations=5,history_span_s=.8,history_ready=True,reason='outside_walking_path')
    return f,r


@pytest.mark.parametrize('cid',[1,2,3,4,5,6])
def test_parked_object_can_expand_at_walking_speed(cid):
    m=MobilityEstimator()
    for i in range(8):
        f,r=sample(i*.2,cid=cid)
        result=m.step(f,[r])[1]
    assert result['motion_state']=='parked'
    assert not result['motion_evidence']['speed_is_metric_measurement']


@pytest.mark.parametrize('closing,lateral',[(6.,0.),(1.2,4.)])
def test_fast_independent_motion(closing,lateral):
    m=MobilityEstimator()
    for i in range(5):
        f,r=sample(i*.2,closing=closing,lateral=lateral)
        result=m.step(f,[r])[1]
    assert result['motion_state']=='moving'


def test_camera_pan_alone_is_not_vehicle_motion():
    m=MobilityEstimator()
    for i in range(8):
        f,r=sample(i*.2,closing=0.,walk=0.,still=True)
        r['raw_speed']=.9  # large image displacement, fully explained by background
        result=m.step(f,[r])[1]
    assert result['motion_state']=='parked'


def test_missing_speed_or_ambiguous_change_is_unknown():
    for missing in (False,True):
        m=MobilityEstimator()
        for i in range(9):
            f,r=sample(i*.2,closing=3.,lateral=1.)
            if missing:f['context']['walk_valid']=False
            result=m.step(f,[r])[1]
        assert result['motion_state']=='unknown'


def test_confirmed_parked_track_can_start_moving():
    m=MobilityEstimator();states=[]
    for i in range(20):
        f,r=sample(i*.2,closing=1.2 if i<8 else 6.)
        states.append(m.step(f,[r])[1]['motion_state'])
    assert states[7]=='parked' and states[-1]=='moving'


@pytest.mark.parametrize('failure',['camera','gap','height_clip','wearer','family_switch'])
def test_unreliable_observations_do_not_inherit_a_parked_label(failure):
    m=MobilityEstimator()
    for i in range(8):
        f,r=sample(i*.2);result=m.step(f,[r])[1]
    assert result['motion_state']=='parked'
    f,r=sample(1.6)
    if failure=='camera':f['camera']['camera_ok']=False
    if failure=='gap':f['time_s']=3.
    if failure=='height_clip':r['box'][3]=1000
    if failure=='wearer':r['reason']='bottom_clipped_two_wheel_unconfirmed'
    if failure=='family_switch':r['class_id']=1
    assert m.step(f,[r])[1]['motion_state']=='unknown'


def test_current_detection_only_and_strict_time_order():
    m=MobilityEstimator();f,r=sample(0)
    assert m.step(f,[])=={}
    with pytest.raises(ValueError):m.step(f,[r])


def test_annotations_do_not_modify_warning_content_or_geometry():
    m=MobilityEstimator();f,r=sample(0)
    f.update(decisions=[r],detections=[dict(r)])
    events=[dict(r,event='approach',message='차량에 유의하세요.')]
    original=copy.deepcopy((f,events))
    annotate_mobility(m,f,events)
    strip=lambda x:{k:v for k,v in x.items() if not k.startswith('motion_')}
    assert strip(events[0])==original[1][0]
    assert strip(f['decisions'][0])==original[0]['decisions'][0]


def test_live_core_exports_motion_to_tracks_decisions_and_events():
    core=SingleModelCore();events=[]
    for i in range(10):
        es,debug=core.step_observations(frame(i*.2,[detection([230-i*3,230-i*2,410+i*3,420+i*3],4)]))
        events+=es
    assert events
    assert all('motion_state' in e for e in events)
    assert 'motion_state' in debug['decisions'][0]
    assert 'motion_state' in debug['detections'][0]


def test_live_slow_cadence_uses_real_observations_without_resetting_each_frame():
    core=SingleModelCore(live_policy_config('fixed'))
    for i in range(8):
        _,debug=core.step_observations(frame(i*.7,[detection([230,230,410,420],4)]))
    assert debug['decisions'][0]['motion_state']=='parked'
