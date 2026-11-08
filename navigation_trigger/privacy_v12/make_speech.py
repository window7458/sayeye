"""Pre-synthesize Microsoft SunHi speech for export; only warning text is sent."""
import asyncio,hashlib,json,os,re,subprocess,wave
import numpy as np
from pathlib import Path
import edge_tts,edge_tts.communicate
from prepare_events import ROOT,KEYS

VOICE='ko-KR-SunHiNeural';RATE='+15%'
CLOCK={1:'한',2:'두',3:'세',4:'네',5:'다섯',6:'여섯',7:'일곱',8:'여덟',9:'아홉',10:'열',11:'열한',12:'열두'}

def speak_text(text):
    text=re.sub(r'(\d+)시',lambda m:CLOCK[int(m[1])]+' 시',text)
    # Short spoken warnings avoid long queues; full wording remains on screen.
    if '방향,' in text:
        text=text.replace('멈춰 있는 차량','정차 차량').replace('이동 중인 차량','이동 차량')
        text=text.replace('에 주의하세요.', '에 유의하세요.')
    return text

def group_events(events):
    groups=[]
    for i,e in enumerate(events):
        if groups and e['frame']==groups[-1]['frame']:
            groups[-1]['events'].append(e);groups[-1]['indices'].append(i)
        else:groups.append(dict(frame=e['frame'],time_s=e['time_s'],indices=[i],events=[e]))
    for g in groups:
        es=g['events'];text=es[0]['message']
        if len(es)>1:
            directions={e.get('clock') for e in es}
            if len(directions)==1 and None not in directions and all(not e['event'].startswith('light_') for e in es):
                labels=[]
                for e in es:
                    obj=e['message'].split('방향, ',1)[-1].rsplit('에 ',1)[0]
                    if obj not in labels:labels.append(obj)
                text=f"{es[0]['clock']}시 방향, "+' 그리고 '.join(labels)+'에 유의하세요.'
            else:text=' '.join(e['message'] for e in es)
        g['text']=text;g['tts_text']=speak_text(text)
        g['audio_key']=hashlib.sha256((VOICE+RATE+g['tts_text']).encode()).hexdigest()[:20]
    return groups

async def main():
    edge_tts.communicate._SSL_CTX.load_default_certs()
    if os.environ.get('SSL_CERT_FILE'):
        edge_tts.communicate._SSL_CTX.load_verify_locations(cafile=os.environ['SSL_CERT_FILE'])
    dest=ROOT/'privacy_v12/audio';dest.mkdir(exist_ok=True)
    jobs={};plans={}
    for key in KEYS:
        path=ROOT/'privacy_v12/results'/key/'events.json'
        if not path.exists():continue
        groups=group_events(json.loads(path.read_text()));plans[key]=groups
        for g in groups:jobs[g['audio_key']]=g['tts_text']
    semaphore=asyncio.Semaphore(3)
    async def generate(key,text):
        async with semaphore:
            mp3=dest/(key+'.mp3');wav=dest/(key+'.wav')
            if not wav.exists():
                for attempt in range(3):
                    try:
                        await asyncio.wait_for(edge_tts.Communicate(text,VOICE,rate=RATE).save(str(mp3)),timeout=40)
                        break
                    except Exception:
                        if attempt==2:raise
                        await asyncio.sleep(1)
                subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(mp3),'-af',
                    'silenceremove=start_periods=1:start_duration=0.03:start_threshold=-48dB,loudnorm=I=-17:TP=-2:LRA=11',
                    '-ar','48000','-ac','1','-c:a','pcm_s16le',str(wav)],check=True)
            # Edge returns a long quiet tail. Remove only trailing silence,
            # preserving 100ms after the final audible sample and speech speed.
            with wave.open(str(wav),'rb') as f:
                sr=f.getframerate();sound=np.frombuffer(f.readframes(f.getnframes()),'<i2').copy()
            audible=np.flatnonzero(np.abs(sound.astype(np.int32))>100)
            assert len(audible)>0
            stop=min(len(sound),int(audible[-1]+1+.10*sr))
            if stop<len(sound):
                with wave.open(str(wav),'wb') as f:
                    f.setnchannels(1);f.setsampwidth(2);f.setframerate(sr);f.writeframes(sound[:stop].tobytes())
            probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_format','-of','json',str(wav)]))
            duration=float(probe['format']['duration']);assert .4<duration<15
            print(key,round(duration,2),text,flush=True)
            return key,dict(text=text,voice=VOICE,rate=RATE,duration=duration,wav=wav.name)
    assets=dict(await asyncio.gather(*(generate(k,v) for k,v in jobs.items())))
    (dest/'assets.json').write_text(json.dumps(assets,ensure_ascii=False,indent=2))
    for key,groups in plans.items():
        free=0.
        for g in groups:
            g['speech_start_s']=max(g['time_s'],free);g['speech_end_s']=g['speech_start_s']+assets[g['audio_key']]['duration']
            g['speech_delay_s']=g['speech_start_s']-g['time_s'];free=g['speech_end_s']+.08
        (ROOT/'privacy_v12/results'/key/'speech_plan.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2))
    print('DONE',len(plans),'videos',len(assets),'unique speech clips',flush=True)
if __name__=='__main__':asyncio.run(main())
