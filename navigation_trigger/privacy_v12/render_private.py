"""Render v12 warnings with export-only face privacy and Microsoft speech."""
import argparse, bisect, hashlib, json, math, os, subprocess, sys, time, wave
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT.parent / 'work/runtime/navigation_noaux_v12'
sys.path.insert(0,str(ROOT))
from privacy_mask import PrivacyMask
from prepare_events import KEYS
sys.path.insert(0, str(RUNTIME/'trigger'))
from hazard_policy import HazardConfig, corridor_geometry
from dataclasses import replace

FONT = ROOT.parent/'video_work/fonts/NotoSansCJKkr-Regular.otf'
LABELS = {0:'사람',1:'자전거',2:'킥보드',3:'오토바이',4:'차량',5:'버스',6:'트럭',7:'장애물',8:'장애물',9:'신호등'}
COLORS = dict(yellow=(60,209,250),red=(65,74,255),green=(120,220,80))
CFG=HazardConfig(noaux_mode=True,feedback2=True,min_lookahead_m=5.,max_lookahead_m=5.,compact_obstacle_height=.18)
HIDDEN={'overlapping_person_hypothesis','wearer_body_fragment','bottom_clipped_two_wheel_unconfirmed','bottom_obstacle_unconfirmed'}

@lru_cache(maxsize=16)
def font(size): return ImageFont.truetype(str(FONT),size)

def clock(t):
    return f'{int(t)//60:02d}:{t%60:04.1f}'

@lru_cache(maxsize=8000)
def label_tile(text,color,size=18):
    f=font(size);bounds=f.getbbox(text);w=int(f.getlength(text))+12;h=size+10
    im=Image.new('RGB',(w,h),(16,22,30));d=ImageDraw.Draw(im)
    d.text((6,2-bounds[1]),text,font=f,fill=color)
    return np.asarray(im)[:,:,::-1].copy()

def paste_label(im,text,x,y,color,size=18):
    tile=label_tile(text,color,size);th,tw=tile.shape[:2]
    x=max(0,min(im.shape[1]-tw,int(x)));y=max(0,min(im.shape[0]-th,int(y)))
    tw=min(tw,im.shape[1]);th=min(th,im.shape[0])
    im[y:y+th,x:x+tw]=tile[:th,:tw]

def dashed(im,points,color,width=1):
    for p,q in zip(points,np.roll(points,-1,axis=0)):
        length=np.linalg.norm(q-p)
        for a in np.arange(0,length,18):
            b=min(a+9,length)
            if length:cv2.line(im,tuple(np.rint(p+(q-p)*a/length).astype(int)),tuple(np.rint(p+(q-p)*b/length).astype(int)),color,width,cv2.LINE_AA)

def make_header(w,title,total):
    im=Image.new('RGB',(w,86),(17,25,36));d=ImageDraw.Draw(im)
    d.text((18,6),title+'  ·  v12',font=font(27),fill=(244,247,251))
    d.text((18,48),'노랑: 경로 내 후보',font=font(19),fill=(250,209,60))
    d.text((218,48),'빨강: 경고',font=font(19),fill=(255,100,100))
    d.text((359,48),'초록: 추정 통로',font=font(19),fill=(115,225,135))
    return np.asarray(im)[:,:,::-1].copy()

def make_footer(w,ctx,active,count,total,speaking=None):
    im=Image.new('RGB',(w,164),(17,25,36));d=ImageDraw.Draw(im)
    valid=ctx.get('path_valid',False)
    status='이동 방향 반영' if valid else '정면 기준 · 이동 방향 불확실'
    d.text((18,7),status,font=font(18),fill=(176,194,211))
    d.text((w-170,7),f'경고 {count} / {total}',font=font(18),fill=(218,226,235))
    if active:
        d.rounded_rectangle((12,40,w-12,126),radius=9,fill=(85,27,36))
        recent=active[-2:]
        for i,e in enumerate(recent):
            msg=e['message']
            text=f"{clock(e['time_s'])}  {msg}"
            size=22
            while font(size).getlength(text)>w-54 and size>15:size-=1
            y=48+i*35 if len(recent)>1 else 65
            d.text((24,y),text,font=font(size),fill=(255,239,240))
    else:
        d.text((20,63),'새 경고 없음',font=font(25),fill=(159,175,190))
    if speaking:
        line=f"음성 [{clock(speaking['time_s'])}]  {speaking['text']}"
        size=16
        while font(size).getlength(line)>w-36 and size>11:size-=1
        d.text((18,137),line,font=font(size),fill=(161,205,225))
    return np.asarray(im)[:,:,::-1].copy()

def beep_audio(events,duration,path):
    rate=48000;audio=np.zeros(int(math.ceil(duration*rate)),np.float32)
    times=sorted(set(e['time_s'] for e in events))
    n=int(.16*rate);t=np.arange(n)/rate
    envelope=np.minimum(1,t/.012)*np.minimum(1,(.16-t)/.025)
    tone=.30*envelope*(.75*np.sin(2*np.pi*940*t)+.25*np.sin(2*np.pi*1410*t))
    for ts in times:
        a=round(ts*rate);b=min(len(audio),a+n)
        if b>a:audio[a:b]+=tone[:b-a]
    with wave.open(str(path),'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(rate)
        f.writeframes((np.clip(audio,-.95,.95)*32767).astype('<i2').tobytes())
    return times

def speech_audio(events,plans,duration,path):
    rate=48000;track=np.zeros(math.ceil(duration*rate),np.float32)
    n=int(.12*rate);tt=np.arange(n)/rate
    env=np.minimum(1,tt/.008)*np.minimum(1,(.12-tt)/.02)
    tone=.16*env*np.sin(2*np.pi*940*tt)
    for ts in sorted(set(e['time_s'] for e in events)):
        a=round(ts*rate);b=min(len(track),a+n)
        if b>a:track[a:b]+=tone[:b-a]
    for cue in plans:
        wav=ROOT/'audio'/(cue['audio_key']+'.wav')
        with wave.open(str(wav),'rb') as f:
            assert f.getframerate()==rate and f.getnchannels()==1
            sound=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768.
        a=round(cue['speech_start_s']*rate);b=a+len(sound)
        assert b<=len(track)+1,(cue,b,len(track))
        b=min(b,len(track));track[a:b]+=sound[:b-a]*.85
    with wave.open(str(path),'wb') as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(rate)
        f.writeframes((np.clip(track,-.98,.98)*32767).astype('<i2').tobytes())
    return sorted(set(e['time_s'] for e in events))

def render(key,sample=False):
    cv2.setNumThreads(1)
    split,name=key.split('/');title=('Test '+name.split('_')[-1]) if split=='test' else ('Train '+name)
    source=ROOT.parent/'video_work/media'/split/(name+'.mp4')
    saved=ROOT/'results'/key
    frames=list(map(json.loads,(saved/'debug.jsonl').open()))
    events=json.loads((saved/'events.json').read_text())
    meta=json.loads((ROOT/'masks_review'/key/'run.json').read_text())
    privacy=PrivacyMask(ROOT/'masks_review'/key,ROOT/'manual_privacy.json',key)
    speech=json.loads((saved/'speech_plan.json').read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==meta['source_sha256']
    fps=meta['fps'];cap=cv2.VideoCapture(str(source),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    nframes=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));sw=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));sh=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    assert (sw,sh)==(frames[0]['width'],frames[0]['height'])
    scale=min(1280/sw,720/sh) if sw>=sh else min(720/sw,1280/sh)
    w=round(sw*scale)//2*2;h=round(sh*scale)//2*2
    scale_xy=np.array([w/sw,h/sh,w/sw,h/sh]);wh_scale=np.array([w/sw,h/sh])
    dest=ROOT/'outputs';dest.mkdir(exist_ok=True)
    basename=title.replace(' ','_')+'_v12_private_tts'
    temp=ROOT/'temp';temp.mkdir(exist_ok=True)
    build_tag=f'{os.getpid()}_{time.time_ns()}'
    silent=temp/(basename+'_'+build_tag+'_silent.mp4');out=dest/(basename+'.mp4')
    staged=temp/(basename+'_'+build_tag+'_complete.mp4')
    duration=nframes/fps
    source_duration=duration
    speech_end=max((x['speech_end_s'] for x in speech),default=0.)
    tail_frames=max(0,math.ceil((speech_end+.15-duration)*fps)) if speech_end>duration else 0
    duration=(nframes+tail_frames)/fps
    masked_frames=0;privacy_regions=0
    header=make_header(w,title,len(events));event_frames=[e['frame'] for e in events]
    fnums=[f['frame'] for f in frames];idx=0;seen=[];started=time.monotonic()
    sample_times=[0.,events[0]['time_s'] if events else duration*.5]
    if sample:
        sample_times=[46.556660731541335,88.11797159918339,95.11146140864238] if key=='test/test_3' else sample_times
        selected={int(round(t*fps))+1 for t in sample_times}
    else:
        command=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h+250}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','25','-threads','2','-pix_fmt','yuv420p',str(silent)]
        log=(temp/(basename+'_encode.log')).open('w');encoder=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=log)
    last_footer_key=None;footer=None
    fi=0
    while True:
        ok=cap.grab()
        if not ok:break
        fi+=1
        if sample and fi not in selected:continue
        ok,img=cap.retrieve();assert ok
        while idx+1<len(frames) and frames[idx+1]['frame']<=fi:idx+=1
        f=frames[idx];nxt=frames[idx+1] if idx+1<len(frames) else f
        t=(fi-1)/fps;ctx=f['context']
        count=bisect.bisect_right(event_frames,fi)
        active=[e for e in events[:count] if t-e['time_s']<1.6]
        active_ids={e['track_id'] for e in active}
        if fi in event_frames:seen.extend(i for i,e in enumerate(events) if e['frame']==fi)
        regions=privacy.apply(img,t)
        masked_frames+=regions>0;privacy_regions+=regions
        img=cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
        # General path plus narrower obstacle boundary; both use runtime geometry.
        poly=np.rint(np.asarray(corridor_geometry([0,0,sw,sh],ctx,sw,sh,CFG)['polygon'])*wh_scale).astype(np.int32)
        narrow=np.rint(np.asarray(corridor_geometry([0,0,sw,sh],ctx,sw,sh,replace(CFG,corridor_half_m=.8))['polygon'])*wh_scale).astype(np.int32)
        tinted=img.copy();cv2.fillPoly(tinted,[poly],COLORS['green']);cv2.addWeighted(tinted,.08,img,.92,0,img)
        cv2.polylines(img,[poly],True,COLORS['green'],2,cv2.LINE_AA);dashed(img,narrow,COLORS['green'])
        dmap={d['track_id']:d for d in f['decisions']}
        next_boxes={d['track_id']:np.asarray(d['box']) for d in nxt['detections']}
        alpha=(fi-f['frame'])/max(1,nxt['frame']-f['frame']) if nxt is not f else 0.
        drawn=set()
        for d in f['detections']:
            tid=d['track_id'];cid=d['class_id'];decision=dmap.get(tid,{})
            warning=tid in active_ids
            if not warning:
                if d.get('veto') or decision.get('reason') in HIDDEN:continue
                if decision.get('reason','').startswith(('bottom_clipped','bottom_only')):continue
                if d['confidence']<(.15 if cid==9 else .4):continue
                if cid!=9 and not decision.get('in_path',False):continue
            b=np.asarray(d['box'],dtype=float)
            if tid in next_boxes and 0<alpha<1:b=(1-alpha)*b+alpha*next_boxes[tid]
            x1,y1,x2,y2=np.rint(b*scale_xy).astype(int)
            color=COLORS['red' if warning else 'yellow']
            cv2.rectangle(img,(x1,y1),(x2,y2),color,4 if warning else 2,cv2.LINE_AA)
            state={'parked':'정차 추정','moving':'이동 추정','unknown':'상태 보류'}.get(d.get('motion_state'),'')
            text=f"{LABELS.get(cid,d['class'])} #{tid}"+(f" · {state}" if state else '')
            paste_label(img,text,x1,y1-28,tuple(reversed(color)),18)
            drawn.add(tid)
        # The exact trigger frame always displays its actual warning box.
        for e in active:
            if e['frame']==fi and e['track_id'] not in drawn:
                x1,y1,x2,y2=np.rint(np.asarray(e['box'])*scale_xy).astype(int)
                cv2.rectangle(img,(x1,y1),(x2,y2),COLORS['red'],4,cv2.LINE_AA)
                paste_label(img,LABELS[e['class_id']],x1,y1-28,(255,74,65),18)
        canvas=np.empty((h+250,w,3),np.uint8);canvas[:86]=header;canvas[86:86+h]=img
        paste_label(canvas,clock(t),w-140,8,(245,247,250),27)
        speaking=next((c for c in speech if c['speech_start_s']<=t<c['speech_end_s']),None)
        footer_key=(ctx.get('path_valid',False),tuple((e['frame'],e['track_id']) for e in active),count,speaking['frame'] if speaking else None)
        if footer_key!=last_footer_key:footer=make_footer(w,ctx,active,count,len(events),speaking);last_footer_key=footer_key
        canvas[86+h:]=footer
        if sample:
            p=ROOT/'qa'/f'{basename}_{fi}.jpg';p.parent.mkdir(exist_ok=True);cv2.imwrite(str(p),canvas);print(str(p),flush=True)
            if fi>=max(selected):break
        else:encoder.stdin.write(canvas.tobytes())
    cap.release()
    if sample:return
    for _ in range(tail_frames):
        paste_label(canvas,'영상 종료 · 안내 음성 재생 중',18,86+h+58,(220,230,240),22)
        encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close();rc=encoder.wait();log.close();assert rc==0,(key,rc)
    assert fi==nframes,(key,fi,nframes)
    assert sorted(seen)==list(range(len(events))),(key,seen)
    beep=temp/(basename+'_beeps.wav');beep_times=speech_audio(events,speech,duration,beep)
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(source)]))
    has_audio=any(s['codec_type']=='audio' for s in stream['streams'])
    command=['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(silent),'-i',str(source),'-i',str(beep)]
    if has_audio:
        command+=['-filter_complex','[1:a]volume=0.12[a];[a][2:a]amix=inputs=2:duration=longest:normalize=0[aout]','-map','0:v:0','-map','[aout]']
    else:command+=['-map','0:v:0','-map','2:a:0']
    command+=['-t',str(duration),'-c:v','copy','-c:a','aac','-b:a','128k','-movflags','+faststart',str(staged)]
    subprocess.run(command,check=True)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(staged)]))
    video_stream=next(s for s in probe['streams'] if s['codec_type']=='video')
    assert int(video_stream['nb_frames'])==nframes+tail_frames
    staged.replace(out)
    result=dict(video=key,file=out.name,source_sha256=meta['source_sha256'],fps=fps,source_frames=nframes,output_frames=fi+tail_frames,duration=duration,source_duration=source_duration,tail_frames=tail_frames,
                events=len(events),events_displayed=len(seen),beep_times=beep_times,source_audio_preserved=has_audio,
                source_audio_gain=.12,voice='ko-KR-SunHiNeural',voice_rate='+15%',speech_cues=len(speech),max_speech_queue_delay_s=max((x['speech_delay_s'] for x in speech),default=0.),masked_frames=masked_frames,privacy_regions=privacy_regions,detector_regions_covered=privacy.verify_detector_coverage(),display_only_box_interpolation=True,output_size=[w,h+250],bytes=out.stat().st_size,elapsed_s=round(time.monotonic()-started,2))
    (dest/(basename+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    silent.unlink();beep.unlink()
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--keys',nargs='*');p.add_argument('--sample',action='store_true');p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    keys=a.keys or KEYS
    if a.sample:
        for key in keys:render(key,True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures=[pool.submit(render,key) for key in keys]
            results=[f.result() for f in as_completed(futures)]
        (ROOT/'outputs'/('render_summary_'+str(time.time_ns())+'.json')).write_text(json.dumps(results,ensure_ascii=False,indent=2))
