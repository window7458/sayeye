import base64
import json
import zipfile
import cv2
import numpy as np
from live_colab import LiveRunner,decode_frame


class FakePipeline:
    def __init__(self):self.grounding=None;self.crop_enabled=True;self.calls=[]
    def step(self,img,frame,t,surface_due,grounding_due):
        self.calls.append((frame,t,surface_due,grounding_due))
        return [],{'detections':[],'decisions':[],'light_decisions':[{'reason':'no_light_detection'}],'context':{'path_valid':False}}


def frame(seq,t,session='test_session_123'):
    ok,jpg=cv2.imencode('.jpg',np.full((96,128,3),127,np.uint8));assert ok
    return dict(session=session,sequence=seq,capture_s=t,jpeg='data:image/jpeg;base64,'+base64.b64encode(jpg).decode())


def runner(tmp_path):
    p=FakePipeline();r=LiveRunner(p,'TEST ONLY',tmp_path,resetter=lambda p:p.calls.clear())
    assert r.reset({'session':'test_session_123'})['ok']
    return r,p


def test_bad_jpeg_is_rejected():
    for value in ['file:///camera','data:image/jpeg;base64,broken']:
        try:decode_frame(value)
        except ValueError:pass
        else:raise AssertionError('Bad camera data accepted')


def test_duplicate_and_stale_frames_do_not_change_tracking(tmp_path):
    r,p=runner(tmp_path);assert r.infer(frame(1,0))['ok']
    assert not r.infer(frame(1,.2))['ok']
    assert not r.infer(frame(2,0))['ok']
    assert r.infer(frame(2,.2,session='old_session_12'))['stale']
    assert len(p.calls)==1


def test_browser_capture_time_is_kept_and_auxiliary_models_never_scheduled(tmp_path):
    r,p=runner(tmp_path)
    for seq,t in enumerate([0,.7,1.1,2.2],1):assert r.infer(frame(seq,t))['ok']
    assert [x[1] for x in p.calls]==[0,.7,1.1,2.2]
    assert not any(x[2] or x[3] for x in p.calls)


def test_output_is_json_with_decodable_annotated_image(tmp_path):
    r,p=runner(tmp_path);result=r.infer(frame(1,0))
    json.dumps(result,allow_nan=False)
    assert decode_frame(result['image']).shape==(96,128,3)
    assert result['event_count']==0 and result['infer_ms']>=0 and result['server_ms']>=result['infer_ms']


def test_export_contains_logs_but_no_images(tmp_path):
    r,p=runner(tmp_path);r.infer(frame(1,0))
    with zipfile.ZipFile(r.export_logs()) as z:
        assert {'session.json','frames.jsonl','events.jsonl'}<=set(z.namelist())
        assert all(not n.endswith(('.jpg','.png','.mp4')) for n in z.namelist())
        assert 'data:image' not in z.read('frames.jsonl').decode()


def test_restart_creates_new_history(tmp_path):
    r,p=runner(tmp_path);r.infer(frame(1,0));old=r.folder
    r.reset({'session':'new_session_12'});assert r.folder!=old and not p.calls
    assert r.infer(frame(1,0,session='new_session_12'))['ok']
