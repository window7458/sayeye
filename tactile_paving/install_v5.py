#!/usr/bin/env python3
"""SayEye V5: snapshot, spoken action, movement pause, fresh observation."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import install_v4 as v4

once=v4.v2.once
BASE_PLAN=v4.plan
MARKER='SAYEYE_TACTILE_STEPS_V5'


def index_patch(text):
    if MARKER in text:return text
    text=once(text,'  function push(kind, text, prio){',
              '  // SAYEYE_TACTILE_STEPS_V5: optional completion hooks for tactile actions.\n  function push(kind, text, prio, hooks){','speech hooks')
    text=once(text,'    q.push({kind,text,prio,at:performance.now()});',
              "    q.push({kind,text,prio,at:performance.now(),...(kind==='tactile' && hooks ? {hooks} : {})});",'tactile hooks only')
    text=once(text,'    q = q.filter(i => now-i.at <= TTL[i.kind]);',
              """    q = q.filter(i => {
      const keep=now-i.at <= TTL[i.kind];
      if(!keep && i.hooks && i.hooks.onDone)setTimeout(()=>i.hooks.onDone(false),0);
      return keep;
    });""",'expired speech outcome')
    text=once(text,'    const done=()=>{ if(cur===it){ cur=null; setTimeout(pump,40); } };',
              """    const done=(ok=true)=>{ if(cur===it){ cur=null; setTimeout(pump,40);
      if(it.hooks && it.hooks.onDone)it.hooks.onDone(ok);
    } };""",'speech completion')
    text=once(text,'    if(!synth){ done(); return; }','    if(!synth){ done(false); return; }','missing speech outcome')
    text=once(text,'    u.onend=done; u.onerror=done; synth.speak(u);',
              """    u.onstart=()=>{
      if(cur!==it)return;
      if(it.hooks && it.hooks.onStart && it.hooks.onStart()===false){ done(false); synth.cancel(); }
    };
    u.onend=()=>done(true); u.onerror=()=>done(false);
    try{ synth.speak(u); }catch(e){ done(false); }""",'native speech outcome')
    text=once(text,'<small id="tactileStats"></small>',
              '<p id="tactilePhase" aria-live="off"></p><small id="tactileStats"></small>','cycle status')
    text=once(text,'<button class="btn" id="tactileRepeat">다시 듣기</button>',
              '<button class="btn" id="tactileRepeat">멈추고 다시 확인</button>','fresh recheck button')
    text=once(text,'점자블록 전용 · 장애물 경고는 일시 정지',
              '점자블록 전용 · 휴대폰은 몸 정면 · 장애물 경고 일시 정지','alignment assumption')
    return text


def plan(app):
    original=(app/'web/index.html').read_bytes()
    has_v5=MARKER in original.decode('utf-8-sig')
    changes=(v4._base_plan(app) if has_v5 else BASE_PLAN(app))
    raw=changes.get('web/index.html',original)
    text=raw.decode('utf-8');crlf='\r\n' in text
    text=index_patch(text.replace('\r\n','\n'))
    for asset in ('tactile.css','tactile.js'):
        if asset+'?v=4' in text:text=once(text,asset+'?v=4',asset+'?v=5','V5 asset refresh')
        if text.count(asset+'?v=5')!=1:raise ValueError('Unexpected asset link: '+asset)
    if crlf:text=text.replace('\n','\r\n')
    data=text.encode('utf-8')
    if data!=original:changes['web/index.html']=data
    return changes


v4.v2.v1.plan=plan
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--app',type=Path,default=Path.cwd());p.add_argument('--check',action='store_true')
    a=p.parse_args()
    try:
        v4.v2.v1.install(a.app,a.check)
        print('[OK] V5: snapshot -> spoken action -> 3s movement window -> stop -> fresh snapshot.')
        print('[OK] Normal Trigger rules, weights and 960 detection retained. No package installation.')
    except Exception as e:
        print('[ERROR]',e,file=sys.stderr);raise SystemExit(1)
