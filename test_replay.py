"""Regression tests on the real cached observations; never runtime label gates."""
import json
from pathlib import Path
import pytest
from simple_trigger import Config,SimpleTrigger,path_geometry

ROOT=Path(__file__).resolve().parent
INPUTS=ROOT/'replay_inputs'
if not INPUTS.exists():INPUTS=ROOT.parent/'rule_inputs'

@pytest.fixture(scope='module')
def replay():
    results={}
    for name in ('test_1','test_2','test_3'):
        file=INPUTS/'test'/name/'frames.jsonl'
        if not file.exists():pytest.skip('Frozen replay inputs are not available')
        engine=SimpleTrigger();events=[];outside=[]
        for line in file.open():
            r=json.loads(line);f=r['observation'];c=r['context'];new,_=engine.step(f,c)
            for e in new:
                if not path_geometry(e['box'],c,f['width'],f['height'],Config())['in_path']:outside.append(e)
            events+=new
        results[name]=(events,outside)
    return results

def test_unlabeled_crossing_car_is_recovered(replay):
    events=replay['test_1'][0]
    car=[e for e in events if e['class']=='car' and 6.5<=e['time_s']<=10.5]
    assert len(car)==1 and car[0]['time_s']<8
    assert car[0]['rule_group']=='sudden_entry' and car[0]['clock']==11

def test_runner_entry_warns_once_without_asserting_a_vehicle_type(replay):
    from speech import category
    entries=[e for e in replay['test_3'][0] if 94<=e['time_s']<=97]
    assert len(entries)==1 and entries[0]['rule_group']=='sudden_entry'
    assert entries[0]['clock']==1 and category(entries[0])=='object'
    assert entries[0]['class']=='scooter'  # Unmodified detector output, not a corrected class.

def test_all_test_approach_warnings_stay_in_trapezoid(replay):
    assert all(not result[1] for result in replay.values())

def test_speech_preserves_different_clock_directions():
    from speech import VoiceBank,Scheduler
    bank=VoiceBank();s=Scheduler(bank)
    a=dict(event='approach',**{'class':'car'},clock=11,time_s=0,order=0)
    b=dict(a,clock=1,time_s=.3)
    s.submit(a,0);s.submit(b,1);result=s.finish()
    assert len(result)==2
    assert result[0]['text']=='11시 방향, 차량에 유의하세요.'
    assert result[1]['text']=='1시 방향, 차량에 유의하세요.'
    assert result[1]['start_s']>=result[0]['end_s']
