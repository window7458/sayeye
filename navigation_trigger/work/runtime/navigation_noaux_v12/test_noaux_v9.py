"""Behaviour checks for the no-auxiliary detector continuation."""
from test_single_model import detection,frame
from single_model import SingleModelCore,noaux_config


def test_full_height_pole_is_not_erased_by_a_high_score_upper_fragment():
    full=detection([300,0,330,400],7,.30)
    part=detection([301,0,329,200],7,.80,'custom_crop')
    neighbour=detection([360,30,385,400],7,.75)
    c=SingleModelCore(noaux_config('fixed'))
    events,debug=c.step_observations(frame(0,[full,part,neighbour]))
    assert not events and len(debug['detections'])==2
    assert any(d['box']==[300,0,330,400] for d in debug['detections'])
    assert all(d['observations']==1 for d in debug['decisions'])


def test_supported_signal_box_survives_a_higher_score_short_fragment():
    c=SingleModelCore(noaux_config('fixed'));events=[]
    for i,color in enumerate(['red']*4+['green']*4):
        full=detection([300,50,330,115],9,.30)
        partial=detection([302,50,330,84],9,.90,'custom_crop')
        r,g=(80,0) if color=='red' else (0,80)
        for d in (full,partial):d['color_features']={'strict_100':[r,g,1800],'strict_140':[r,g,1800]}
        es,debug=c.step_observations(frame(i*.2,[full,partial]));events+=es
        assert len(debug['detections'])==1
        assert debug['detections'][0]['box']==full['box']
    assert len(events)==1 and abs(events[0]['time_s']-1.2)<1e-8


def test_bottom_clipped_equipment_cannot_be_confirmed_by_width_jitter():
    c=SingleModelCore();events=[]
    for i,width in enumerate([210,210,180,190,210,220,230]):
        d=detection([320-width/2,300-i*2,320+width/2,480],2,.9)
        es,debug=c.step_observations(frame(i*.2,[d]));events+=es
    assert not events
    assert debug['decisions'][0]['reason']=='bottom_clipped_two_wheel_unconfirmed'


def test_a_fully_seen_bicycle_still_warns_before_becoming_bottom_clipped():
    c=SingleModelCore();events=[]
    for i in range(8):
        d=detection([270-i*8,260-i*6,370+i*8,min(480,390+i*15)],1,.9)
        es,_=c.step_observations(frame(i*.2,[d]));events+=es
    assert len(events)==1


def test_weak_post_needs_consistent_fresh_expansion():
    for growing in (False,True):
        c=SingleModelCore(noaux_config('fixed'));events=[]
        for i in range(6):
            # v10 requires a larger apparent pole width for the range exception.
            half=26+(i*1.5 if growing else 0)
            d=detection([320-half,0,320+half,320],7,.28)
            es,debug=c.step_observations(frame(i*.2,[d]));events+=es
            if i<3:assert not events
        assert len(events)==int(growing)


def test_missing_frames_do_not_supply_weak_post_confirmations():
    c=SingleModelCore(noaux_config('fixed'));events=[]
    for i in range(8):
        ds=[detection([300-i,0,340+i,320],7,.28)] if i%3==0 else []
        es,_=c.step_observations(frame(i*.2,ds));events+=es
    assert not events


def test_stationary_large_post_caution_does_not_apply_to_small_far_posts():
    for large in (False,True):
        c=SingleModelCore(noaux_config('fixed'));events=[]
        box=[80,0,200,500] if large else [90,0,110,180]
        for i in range(7):
            f=frame(i*.2,[detection(box,7,.8)]);f['height']=960;f['ego']['horizon']=550
            es,_=c.step_observations(f);events+=es
        assert len(events)==int(large)
