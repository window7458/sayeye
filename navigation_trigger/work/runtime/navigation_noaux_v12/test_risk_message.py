import copy
import pytest
from test_single_model import frame,detection
from single_model import SingleModelCore
from risk_message import describe_risk

@pytest.mark.parametrize('cid',[1,2,3,4,5,6])
@pytest.mark.parametrize('state',['parked','moving','unknown'])
def test_state_wording_does_not_change_trigger(cid,state):
    e=dict(event='approach',class_id=cid,clock=11,motion_state=state,message='original',time_s=2.,track_id=1,rule_group='approach')
    old=copy.deepcopy(e);describe_risk(e)
    assert all(e[k]==v for k,v in old.items() if k!='message')
    if state=='moving':assert '이동 중인' in e['message'] and e['risk_type']=='moving_vehicle'
    elif state=='parked':assert ('세워진' if cid<=3 else '멈춰 있는') in e['message']
    else:assert not any(x in e['message'] for x in ['이동 중인','세워진','멈춰 있는'])

def test_traffic_light_message_unchanged():
    e=dict(event='light_red_to_green',message='신호가 초록불로 바뀌었습니다.')
    original=dict(e);describe_risk(e);assert e==original

def test_live_pipeline_event_has_risk_type():
    core=SingleModelCore();events=[]
    for i in range(10):
        es,_=core.step_observations(frame(i*.2,[detection([230-i*3,230-i*2,410+i*3,420+i*3],4)]));events+=es
    assert events and all('risk_type' in e for e in events)
