import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from prepare_events import ROOT,KEYS
from finalize_privacy import finalize
from render_private import render
out=ROOT/'privacy_v12/outputs';out.mkdir(exist_ok=True)
if __name__=='__main__':
 pending=list(KEYS);results=[];running={}
 with ProcessPoolExecutor(max_workers=2) as pool:
  while pending or running:
   for future,key in list(running.items()):
    if future.done():
     results.append(future.result());del running[future]
     (out/'render_summary.json').write_text(json.dumps(results,indent=2))
   for key in list(pending):
    title=('Train_'+key.split('/')[1]) if key.startswith('train/') else 'Test_'+key.split('_')[-1]
    filename=out/(title+'_v12_private_tts.mp4');metadata=filename.with_suffix('.json')
    if filename.exists() and metadata.exists():
     results.append(json.loads(metadata.read_text()));pending.remove(key);continue
    if len(running)>=2:break
    if not finalize(key):continue
    print('RENDER START',key,flush=True)
    running[pool.submit(render,key)]=key;pending.remove(key)
   time.sleep(2)
 (out/'render_summary.json').write_text(json.dumps(results,indent=2))
 print('ALL RENDERS DONE',len(results),flush=True)
