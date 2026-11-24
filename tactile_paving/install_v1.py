#!/usr/bin/env python3
"""Install the optional tactile-paving feature into an existing SayEye code/app.

Stop server.py before running. No Python packages are installed or downgraded.
Usage: python install.py --app C:/SayEye/code/app
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import hashlib
import os
from pathlib import Path
import shutil
import sys

import camera_patch

MARKER='SAYEYE_TACTILE_V1'
ROOT=Path(__file__).resolve().parent
once=camera_patch.replace_once


def index_patch(text):
    text=once(text,'<link rel="stylesheet" href="app.css">','<link rel="stylesheet" href="app.css">\n<link rel="stylesheet" href="tactile.css?v=1">','tactile CSS')
    text=once(text,'    <p id="notice"', '''    <!-- SAYEYE_TACTILE_V1 -->
    <div id="tactilePanel" hidden>
      <strong id="tactileHeading">점자블록 찾기</strong>
      <p id="tactileText" role="status"></p>
      <div class="tactile-actions">
        <button class="btn" id="tactileStop">찾기 중지</button>
        <button class="btn" id="tactileConfirm" hidden>도착을 직접 확인했어요</button>
      </div>
    </div>
    <p id="notice"''','tactile panel')
    text=once(text,'  <h2>설정</h2>', '''  <h2>설정</h2>
  <div class="row-set"><button class="btn" id="tactileStart"><span>점자블록 찾기<small>카메라로 찾고 가까워질 때까지 안내받기</small></span></button></div>''','menu button')
    text=once(text,"const PRI={warn:0,ui:1,desc:2,scene:3}, TTL={warn:2500,ui:9000,desc:6500,scene:14000};",
              "const PRI={warn:0,ui:1,tactile:2,desc:3,scene:4}, TTL={warn:2500,ui:9000,tactile:1800,desc:6500,scene:14000};",'speech priority')
    text=once(text,'    fetchClip(text);                                //',"    if(kind!=='tactile') fetchClip(text);            //",'native tactile voice')
    text=once(text,'    const url = await Promise.race([fetchClip(it.text)',"    if(it.kind==='tactile'){ speakSynth(it,done); return; }\n    const url = await Promise.race([fetchClip(it.text)",'prompt native guidance')
    text=once(text,'  return {push, unlock, stop, stopDesc, prefetch,',"  function dropTactile(){ q=q.filter(i=>i.kind!=='tactile'); if(cur && cur.kind==='tactile'){ cur=null; cancelNow(); setTimeout(pump,40); } }\n  return {push, unlock, stop, stopDesc, dropTactile, prefetch,",'cancel stale speech')
    text=once(text,"    case 'warn': {","    case 'tactile': if(window.SayEyeTactile) window.SayEyeTactile.handle(m); break;\n    case 'warn': {",'message handler')
    text=once(text,'      const prio=m.prio||1;',"      const prio=m.prio||1;\n      if(prio>=2 && window.SayEyeTactile) window.SayEyeTactile.danger();",'danger priority')
    text=once(text,'  ws.onclose = () => {',"  ws.onclose = () => { if(window.SayEyeTactile) window.SayEyeTactile.connectionLost();",'disconnect')
    text=once(text,'function stop(){\n  S.running=false;',"function stop(){\n  if(window.SayEyeTactile) window.SayEyeTactile.stop();\n  S.running=false;",'normal stop')
    text=once(text,'  requestAnimationFrame(draw);\n}',"  if(window.SayEyeTactile) window.SayEyeTactile.draw(ov,octx,r);\n  requestAnimationFrame(draw);\n}",'mask rendering')
    text=once(text,'</body>','<script src="tactile.js?v=1"></script>\n</body>','feature script')
    return text


def pipeline_patch(text):
    text=once(text,'        self._warmed = False','''        # SAYEYE_TACTILE_V1: lazy optional model; no inference while disabled.
        from tactile_feature.runtime import TactileMode
        self.tactile = TactileMode(cfg.device, self.emit, self.log)
        self._warmed = False''','tactile runtime')
    text=once(text,'        self._latest = (image, meta)','        self._latest = (image, {**(meta or {}), "_received_at": time.monotonic()})','frame age')
    text=once(text,'        self._lag.append(self.clock.now() - t)','        self.tactile.update(im, meta)  # after danger warnings; only samples fresh frames\n        self._lag.append(self.clock.now() - t)','tactile processing')
    text=once(text,'    def _on_event(self, fr, ev):','    def _on_event(self, fr, ev):\n        if (ev.extra.get("prio") or 2) >= 2:\n            self.tactile.danger()','danger hold')
    text=once(text,'    def stop(self):','    def stop(self):\n        self.tactile.cancel()','stop cleanup')
    return text


def server_patch(text):
    text=once(text,'                p = user.pipe\n','''                p = user.pipe
                # SAYEYE_TACTILE_V1: a menu request can precede model startup.
                pending_tactile = user.state.pop("pending_tactile", None)
                if pending_tactile:
                    p.tactile.command(*pending_tactile)
''','pending startup')
    text=once(text,'                    elif t == "indoor" and role == "pedestrian":','''                    elif t == "tactile" and role == "pedestrian":
                        action, session = cmd.get("action"), cmd.get("session")
                        import re as _tactile_re
                        if action not in ("start", "stop", "confirm") or not isinstance(session, str) or not _tactile_re.fullmatch(r"[A-Za-z0-9_-]{1,80}", session):
                            continue
                        if user.pipe is not None:
                            accepted = user.pipe.tactile.command(action, session)
                            if not accepted and action == "confirm":
                                await ws.send_text(json.dumps({"type":"tactile", "session":session, "control":True,
                                    "state":"confirm_wait", "text":"현재 영상에서 가까움을 다시 확인하고 있어요."}, ensure_ascii=False))
                        elif action == "start":
                            user.state["pending_tactile"] = (action, session)
                        elif action == "stop":
                            user.state.pop("pending_tactile", None)
                    elif t == "indoor" and role == "pedestrian":''','feature command')
    text=once(text,'                user.ped = max(0, user.ped - 1)','''                user.ped = max(0, user.ped - 1)
                if user.ped == 0:
                    user.state.pop("pending_tactile", None)
                    if user.pipe is not None:
                        user.pipe.tactile.cancel()''','last disconnect')
    return text


TRANSFORMS={'web/index.html':index_patch,'pipeline.py':pipeline_patch,'server.py':server_patch}


def plan(app):
    originals={}
    texts={}
    for name in set(camera_patch.PATCHES)|set(TRANSFORMS):
        file=app/name
        if not file.is_file():raise ValueError(f'Missing {file}; select the SayEye code/app directory.')
        originals[name]=file.read_bytes();texts[name]=originals[name].decode('utf-8-sig').replace('\r\n','\n')
    for name,patch in camera_patch.PATCHES.items():
        if camera_patch.MARKER not in texts[name]:texts[name]=patch(texts[name])
    for name,patch in TRANSFORMS.items():
        if MARKER not in texts[name]:texts[name]=patch(texts[name])
    changes={}
    for name,text in texts.items():
        if name.endswith('.py'):ast.parse(text,filename=name)
        newline='\r\n' if b'\r\n' in originals[name] else '\n'
        out=text.replace('\n',newline).encode('utf-8')
        if originals[name].startswith(b'\xef\xbb\xbf'):out=b'\xef\xbb\xbf'+out
        if out!=originals[name]:changes[name]=out
    for p in (ROOT/'payload').rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        name=p.relative_to(ROOT/'payload').as_posix();data=p.read_bytes()
        if p.suffix=='.py':ast.parse(data.decode('utf-8'),filename=name)
        if not (app/name).is_file() or (app/name).read_bytes()!=data:changes[name]=data
    weight=ROOT/'payload/weights/yolo11n_tactile.pt'
    if hashlib.sha256(weight.read_bytes()).hexdigest()!='79f0bb39a354dd66d367bb5b97184df626c85f91568456e099e49a8cdbfcd878':
        raise ValueError('Bundled checkpoint checksum mismatch. No files changed.')
    return changes


def install(app,check=False):
    app=app.expanduser().resolve()
    changes=plan(app)
    if check:
        print(f'[CHECK OK] {len(changes)} files can be installed.');return
    if not changes:
        print('Already installed. Restart server.py with --imgsz 960.');return
    backup=app/'tactile_patch_backups'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    existing={}
    for name in changes:
        p=app/name
        existing[name]=p.read_bytes() if p.is_file() else None
        if p.is_file():
            dest=backup/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    backup.mkdir(parents=True,exist_ok=True)
    (backup/'new_files.txt').write_text('\n'.join(n for n,b in existing.items() if b is None),encoding='utf-8')
    written=[]
    try:
        for name,data in changes.items():
            p=app/name
            current=p.read_bytes() if p.is_file() else None
            if current!=existing[name]:raise RuntimeError(f'File changed during installation: {name}')
            p.parent.mkdir(parents=True,exist_ok=True)
            temp=p.with_name(p.name+'.tactile_tmp')
            try:temp.write_bytes(data);os.replace(temp,p);written.append(name)
            finally:temp.unlink(missing_ok=True)
    except Exception:
        for name in reversed(written):
            p=app/name
            if existing[name] is None:p.unlink(missing_ok=True)
            else:shutil.copy2(backup/name,p)
        raise
    print('[OK] Tactile search menu, live masks and temporal guidance installed.')
    print('[OK] GuideTWSI checkpoint verified. No package installation or downgrade.')
    print('Backups:',backup)
    print('Restart server.py with --imgsz 960. Refresh phone > Settings > Tactile paving search.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app',type=Path,default=Path.cwd())
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    try:install(args.app,args.check)
    except Exception as e:
        print('[ERROR]',e,file=sys.stderr);raise SystemExit(1)
