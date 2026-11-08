import argparse,json,subprocess,wave,hashlib
from pathlib import Path
import cv2,numpy as np
from scipy.signal import correlate
from prepare_events import ROOT

def verify(path):
 meta=json.loads(path.with_suffix('.json').read_text());key=meta['video']
 probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)]))
 video=next(s for s in probe['streams'] if s['codec_type']=='video');audio=next(s for s in probe['streams'] if s['codec_type']=='audio')
 assert int(video['nb_frames'])==meta['output_frames']
 assert video['codec_name']=='h264' and video['pix_fmt']=='yuv420p' and audio['codec_name']=='aac'
 assert abs(float(probe['format']['duration'])-meta['duration'])<.1
 cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
 events=json.loads((ROOT/'privacy_v12/results'/key/'events.json').read_text())
 checkframes={0,meta['source_frames']-1,*[e['frame']-1 for e in events]}
 for fi in sorted(checkframes):
  cap.set(cv2.CAP_PROP_POS_FRAMES,fi);ok,img=cap.read();assert ok,(path,fi)
  if fi in [e['frame']-1 for e in events]:
   b,g,r=cv2.split(img);red=(r>160)&(r>g*1.25)&(r>b*1.25)
   assert red.sum()>50,(path,fi,'missing warning overlay')
 cap.release()
 raw=subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i',str(path),'-vn','-ac','1','-ar','48000','-f','f32le','pipe:1'])
 signal=np.frombuffer(raw,'<f4');correlations=[];offsets=[]
 plans=json.loads((ROOT/'privacy_v12/results'/key/'speech_plan.json').read_text())
 for cue in plans:
  with wave.open(str(ROOT/'privacy_v12/audio'/(cue['audio_key']+'.wav')),'rb') as f:
   ref=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(np.float32)/32768.
  start=round(cue['speech_start_s']*48000)
  # Muxing/resampling AAC can add a short fixed audio offset (~14 ms).
  # Search every sample in a bounded 43 ms window and report the offset.
  lo=max(0,start-2048);hi=min(len(signal),start+len(ref)+2048)
  segment=signal[lo:hi];corr=correlate(segment,ref,mode='valid',method='fft')
  shift=int(corr.argmax());x=segment[shift:shift+len(ref)]
  score=float(np.dot(x,ref)/(np.linalg.norm(x)*np.linalg.norm(ref)+1e-9))
  assert score>.60,(key,cue['time_s'],score)
  correlations.append(score);offsets.append((lo+shift-start)/48000.)
 return dict(video=key,source_frames=meta['source_frames'],output_frames=meta['output_frames'],events=len(events),speech_cues=len(plans),
   speech_correlation_min=min(correlations,default=None),speech_mux_offset_max_s=max(map(abs,offsets),default=0),privacy_detector_regions=meta['detector_regions_covered'],masked_frames=meta['masked_frames'],
   source_audio_gain=meta['source_audio_gain'],duration=meta['duration'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),passed=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--files',nargs='*');a=p.parse_args()
 results=[]
 saved=ROOT/'privacy_v12/outputs/verification.json'
 cache={r['sha256']:r for r in json.loads(saved.read_text())} if saved.exists() else {}
 for path in map(Path,a.files) if a.files else sorted((ROOT/'privacy_v12/outputs').glob('*.mp4')):
  digest=hashlib.sha256(path.read_bytes()).hexdigest()
  if digest in cache:r=cache[digest]
  else:r=verify(path);print(json.dumps(r),flush=True)
  results.append(r)
 (ROOT/'privacy_v12/outputs/verification.json').write_text(json.dumps(results,indent=2))
