"""Reference-style two-panel video; cached detections only, original SunHi voice."""
import argparse,json,subprocess,math
from pathlib import Path
from functools import lru_cache
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from simple_trigger import Config,path_polygon,path_geometry,path_rectangle
from speech import build_voice,mix_video
ROOT=Path(__file__).resolve().parent
NAMES={'person':'사람','bicycle':'자전거','scooter':'킥보드','motorcycle':'오토바이','car':'차량','bus':'버스','other_vehicle':'차량','obstacle':'장애물','stairs':'계단','traffic_light':'신호등'}
@lru_cache(maxsize=2048)
def lettering(text,size,color):
    font=ImageFont.truetype(str(ROOT/'assets/fonts/NanumGothic.ttf'),size)
    box=font.getbbox(text);im=Image.new('RGBA',(max(1,box[2]+4),size+8));ImageDraw.Draw(im).text((2,-box[1]+2),text,font=font,fill=(*color,255))
    return np.asarray(im)
def text(img,words,x,y,size=15,color=(235,235,235)):
    tile=lettering(words,size,tuple(color));hh=min(tile.shape[0],img.shape[0]-y);ww=min(tile.shape[1],img.shape[1]-x)
    if hh<=0 or ww<=0 or x<0 or y<0:return
    a=tile[:hh,:ww,3:4]/255.;rgb=tile[:hh,:ww,:3][:,:,::-1]
    img[y:y+hh,x:x+ww]=(img[y:y+hh,x:x+ww]*(1-a)+rgb*a).astype(np.uint8)
def panel(img,x,y,w,h):
    im=img[y:y+h,x:x+w];im[:]=(im*.23).astype(np.uint8)
def render(inputs,videos,evaluation,config,out,only=None):
    result=json.loads(Path(evaluation).read_text());out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for video in result['reports']['test']['simple']['details']:
        if only and video!=only:continue
        source=Path(videos)/'test'/f'{video}.mp4'
        records=[json.loads(x) for x in (Path(inputs)/'test'/video/'frames.jsonl').open()]
        events=json.loads((Path(evaluation).parent/'test'/video/'simple.json').read_text())
        cap=cv2.VideoCapture(str(source),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);fps=cap.get(cv2.CAP_PROP_FPS);total=cap.get(cv2.CAP_PROP_FRAME_COUNT)
        schedule=build_voice(events,total/fps,out/f'{video}.voice.wav')['utterances']
        w=int(cap.get(3));h=int(cap.get(4));ph=720;pw=2*round(w/h*ph/2);scale=pw/w;shape=(2*pw+4,ph)
        silent=out/f'{video}.silent.mp4';dest=out/f'{video}_review.mp4'
        cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{shape[0]}x{shape[1]}','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','25','-pix_fmt','yuv420p','-movflags','+faststart',str(silent)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE);fi=0;j=0;rendered=0
        tail_frames=0
        try:
            while cap.grab():
                fi+=1;ok,raw=cap.retrieve()
                if not ok:raise RuntimeError('Frame retrieval failed')
                while j+1<len(records) and records[j+1]['observation']['frame']<=fi:j+=1
                record=records[j];f=record['observation'];ctx=record['context'];t=(fi-1)/fps
                base=cv2.resize(raw,(pw,ph));left=base.copy();right=base.copy()
                recent=[e for e in events if 0<=t-e['time_s']<2.5];inside_ids={d['track_id'] for d in f['detections'] if path_geometry(d['box'],ctx,w,h,config)['in_path']};active={e['track_id']:e for e in recent if e['track_id'] in inside_ids}
                poly=(path_polygon(ctx,config,w,h)*scale).astype(np.int32);col=(255,220,20) if not active else (40,90,255)
                tint=right.copy();cv2.fillPoly(tint,[poly],col);right=cv2.addWeighted(tint,.14,right,.86,0);cv2.polylines(right,[poly],True,col,2)
                for d in f['detections']:
                    b=np.rint(np.asarray(d['box'])*scale).astype(int);is_alert=d['track_id'] in active;color=(40,80,255) if is_alert else (100,210,100)
                    cv2.rectangle(right,b[:2],b[2:],color,2 if is_alert else 1)
                    text(right,f"{NAMES.get(d['class'],d['class'])} #{d['track_id']}",max(0,int(b[0])),max(29,int(b[1])-17),12,(255,100,80) if is_alert else (145,230,145))
                    if is_alert:
                        cv2.rectangle(left,b[:2],b[2:],color,3)
                        name='진입 물체' if active[d['track_id']].get('notice_category')=='object' else NAMES.get(d['class'],d['class'])
                        label=f"{active[d['track_id']]['clock']}시 "+name;tx=max(0,min(pw-140,int(b[0])));ty=max(32,int(b[1])-24)
                        cv2.rectangle(left,(tx,ty),(min(pw,tx+140),ty+24),(35,65,240),-1);text(left,label,tx+2,ty,16,(255,255,255))
                # Reference-like diagnostic card and ground-plane inset.
                # Keep the lower floor corridor visible instead of covering it
                # with the diagnostic card and inset.
                card_y=36;panel(right,8,card_y,min(pw-16,340),120)
                roi=path_rectangle(ctx,config,w,h)
                lines=[f"보행 속도 추정: {ctx['walk_mps']:.1f} m/s",
                       '전방 영역: 원근감 있는 사다리꼴',
                       '보행 속도·길 방향을 영역에 반영',
                       '영역 밖: 접근 경고 제외',
                       '모든 물체: 영역 진입을 짧게 확인',
                       '방향 + 대상 + 유의하세요']
                for i,line in enumerate(lines):text(right,line,12,card_y+3+19*i,13,(245,224,150) if i<4 else (215,215,215))
                mx,my,mw,mh=8,card_y+126,min(150,pw-16),170;panel(right,mx,my,mw,mh)
                # This inset is explicitly in image coordinates, never metres.
                def project(px,py):return int(mx+px/w*mw),int(my+18+py/h*(mh-30))
                cv2.line(right,project(w/2,0),project(w/2,h),(100,100,100),1)
                inset_poly=np.array([project(px,py) for px,py in path_polygon(ctx,config,w,h)],np.int32)
                cv2.polylines(right,[inset_poly],True,col,1)
                for d in f['detections']:
                    if d['class_id']==9:continue
                    b=d['box'];px,py=project((b[0]+b[2])/2,b[3])
                    if mx<px<mx+mw and my<py<my+mh:cv2.circle(right,(px,py),3,(40,80,255) if d['track_id'] in active else (130,220,130),-1)
                cv2.circle(right,project(w/2,h),4,(255,255,255),-1);text(right,'영역 도식 · 영상 좌표',mx+3,my,10)
                # Subtitles follow the actual non-overlapping speech queue.
                spoken=next((u for u in schedule if u['start_s']<=t<u['end_s']),None)
                if spoken:
                    panel(left,0,ph-68,pw,42);text(left,spoken['text'],7,ph-60,16,(255,145,145))
                left[:28]=0;right[:28]=0
                text(left,f'{t:.1f}s  사용자 화면 · 경고 대상',4,4,15)
                text(right,'진단 화면 · 전방 영역 + bbox',4,4,15)
                canvas=np.zeros((ph,shape[0],3),np.uint8);canvas[:,:pw]=left;canvas[:,pw+4:]=right
                if rendered==round(5*fps):cv2.imwrite(str(out/f'{video}_frame.jpg'),canvas)
                proc.stdin.write(canvas.tobytes());rendered+=1
            # Finish an alert that starts near EOF without backdating it or
            # pretending there are more source frames. The short tail is marked.
            source_duration=total/fps
            tail_frames=max(0,math.ceil((max((u['end_s'] for u in schedule),default=0)-source_duration)*fps))
            for k in range(tail_frames):
                t=source_duration+k/fps;canvas=np.zeros((ph,shape[0],3),np.uint8)
                text(canvas,'원본 영상 종료 · 음성 안내 마무리',20,round(ph*.4),22)
                spoken=next((u for u in schedule if u['start_s']<=t<u['end_s']),None)
                if spoken:text(canvas,spoken['text'],20,round(ph*.5),20,(255,145,145))
                proc.stdin.write(canvas.tobytes());rendered+=1
        finally:cap.release();proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('Video encoding failed')
        report=mix_video(silent,source,events,dest);silent.unlink()
        report.update(source_frames=int(total),source_duration_s=total/fps,audio_tail_frames=tail_frames,audio_tail_s=tail_frames/fps)
        dest.with_suffix('.speech.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        (out/f'{video}.voice.wav').unlink(missing_ok=True)
        print(json.dumps(dict(video=video,frames=rendered,audio_tail_frames=tail_frames,voice='ko-KR-SunHiNeural',covered=report['all_events_covered'],output=str(dest))),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',required=True);p.add_argument('--videos',required=True);p.add_argument('--evaluation',required=True);p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--only');a=p.parse_args()
    render(a.inputs,a.videos,a.evaluation,Config(**json.loads(Path(a.config).read_text())),a.out,a.only)
