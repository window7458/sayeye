"""Short, cached cautions and a bounded causal speech queue. No action advice."""
from pathlib import Path
import json,subprocess
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parent
RATE=48000
def category(event):
    if event.get('notice_category')=='object':return 'object'
    if event['event']!='approach':return 'traffic_light'
    c=event['class'];return 'vehicle' if c in ('car','bus','other_vehicle') else c if c in ('bicycle','scooter','motorcycle','person') else 'obstacle'

class VoiceBank:
    def __init__(self,path=None):
        path=Path(path or ROOT/'assets/voice');self.text=json.loads((path/'texts.json').read_text());self.clips={}
        for key in self.text:
            a,sr=sf.read(path/f'{key}.wav',dtype='float32');assert sr==RATE and a.ndim==1
            voiced=np.flatnonzero(abs(a)>.007)
            if not len(voiced):raise ValueError(f'Silent voice: {key}')
            lo=max(0,int(voiced[0])-.03*sr);hi=min(len(a),int(voiced[-1])+.1*sr)
            self.clips[key]=a[int(lo):int(hi)]
        base=list(self.text)
        for clock in (9,10,11,12,1,2,3):
            prefix,sr=sf.read(path/f'clock_{clock}.wav',dtype='float32');assert sr==RATE and prefix.ndim==1
            voiced=np.flatnonzero(abs(prefix)>.007)
            if not len(voiced):raise ValueError(f'Silent clock prefix: {clock}')
            lo=max(0,int(voiced[0]) - round(.03*sr));hi=min(len(prefix),int(voiced[-1])+round(.04*sr))
            prefix=prefix[lo:hi]
            for key in base:
                if key=='general':continue
                name=f'{key}_{clock}';self.text[name]=f'{clock}시 방향, {self.text[key]}'
                self.clips[name]=np.concatenate([prefix,np.zeros(round(.06*RATE),np.float32),self.clips[key]])

class Scheduler:
    """One utterance playing, one pending; simultaneous objects use one caution."""
    def __init__(self,bank):self.bank=bank;self.current=None;self.pending=None;self.utterances=[];self.coverage=[]
    def _start(self,key,t,ids,trigger_times):
        row=dict(key=key,text=self.bank.text[key],start_s=t,end_s=t+len(self.bank.clips[key])/RATE,event_ids=ids,trigger_times=trigger_times)
        self.utterances.append(row);self.current=row
    def advance(self,t):
        if self.current and self.current['end_s']<=t:
            end=self.current['end_s'];self.current=None
            if self.pending:
                p=self.pending;self.pending=None;self._start(p['key'],max(end,p['time_s']),p['ids'],p['times'])
                if self.current['end_s']<=t:self.current=None
    def submit(self,event,event_id):
        t=event['time_s'];key=category(event)
        if event.get('clock') in (9,10,11,12,1,2,3):key+=f"_{event['clock']}"
        self.advance(t)
        if self.current is None:self._start(key,t,[event_id],[t]);return
        if self.current['key'] in (key,'general'):
            self.current['event_ids'].append(event_id);self.current['trigger_times'].append(t);return
        if self.pending is None:self.pending=dict(key=key,time_s=t,ids=[event_id],times=[t])
        else:
            if self.pending['key']!=key:self.pending['key']='general'
            self.pending['ids'].append(event_id);self.pending['times'].append(t)
    def finish(self):
        if self.current:self.advance(self.current['end_s'])
        return self.utterances

def build_voice(events,duration,dest):
    bank=VoiceBank();scheduler=Scheduler(bank)
    for i,e in enumerate(sorted(events,key=lambda e:(e['time_s'],e['order']))):scheduler.submit(e,i)
    schedule=scheduler.finish();audio=np.zeros(round(duration*RATE),np.float32)
    for u in schedule:
        start=round(u['start_s']*RATE);clip=bank.clips[u['key']];end=min(len(audio),start+len(clip))
        if start>=len(audio):u['truncated']=True;continue
        audio[start:end]+=clip[:end-start];u['truncated']=end-start<len(clip)
    sf.write(str(dest),audio,RATE,subtype='PCM_16')
    return dict(utterances=schedule,event_count=len(events),utterance_count=len(schedule),
                all_events_covered=set(i for u in schedule for i in u['event_ids'])==set(range(len(events))),
                future_events_used_for_early_speech=False,queue_capacity=1,action_instructions=False,phrases=bank.text)

def mix_video(silent,source,events,dest):
    info=json.loads(subprocess.check_output(['ffprobe','-v','quiet','-show_format','-of','json',str(silent)]))
    duration=float(info['format']['duration']);wav=dest.with_suffix('.voice.wav');report=build_voice(events,duration,wav)
    info=json.loads(subprocess.check_output(['ffprobe','-v','quiet','-show_streams','-of','json',str(source)]));has_audio=any(s['codec_type']=='audio' for s in info['streams'])
    cmd=['ffmpeg','-v','error','-y','-i',str(silent),'-i',str(source),'-i',str(wav)]
    if has_audio:
        filt='[1:a]aresample=48000,volume=0.12[bed];[2:a]volume=1.6[voice];[bed][voice]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[a]'
    else:filt='[2:a]volume=1.6,alimiter=limit=0.95[a]'
    cmd+=['-filter_complex',filt,'-map','0:v:0','-map','[a]','-c:v','copy','-c:a','aac','-b:a','160k','-ar','48000','-t',str(duration),'-movflags','+faststart',str(dest)]
    subprocess.run(cmd,check=True)
    report.update(duration_s=duration,original_audio_present=has_audio,original_audio_gain=.12 if has_audio else None,voice_gain=1.6,voice_file=wav.name)
    dest.with_suffix('.speech.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));return report
