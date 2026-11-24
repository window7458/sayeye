#!/usr/bin/env python3
"""Upgrade SayEye to exclusive tactile mode. Run with server.py stopped."""
from __future__ import annotations
import ast
from datetime import datetime
import hashlib
import os
from pathlib import Path
import shutil
import argparse
import sys
import install_v1 as v1

ROOT=Path(__file__).resolve().parent
MARKER='SAYEYE_TACTILE_V2'
once=v1.once


def pipeline_patch(s):
    s=once(s,'# SAYEYE_TACTILE_V1: lazy optional model; no inference while disabled.',
           '# SAYEYE_TACTILE_V2: exclusive mode; navigation resumes only on exit.','version')
    s=once(s,'        self.tactile = TactileMode(cfg.device, self.emit, self.log)',
           '        self.tactile = TactileMode(cfg.device, self.emit, self.log)\n        self._tactile_generation = -1\n        self._nav_generation = 0\n        self._resume_nav = False','mode state')
    s=once(s,'{**(meta or {}), "_received_at": time.monotonic()}',
           '{**(meta or {}), "_received_at": time.monotonic(), "_mode_generation": self.tactile.snapshot()[0]}','frame generation')
    s=once(s,'        if not self._warmed and hasattr(self.perception, "warmup"):', '''        generation, tactile_selected = self.tactile.snapshot()
        if (meta or {}).get("_mode_generation", generation) != generation:
            return  # captured before a mode transition
        if tactile_selected:
            self._resume_nav = True
            if generation != self._tactile_generation:
                self._tactile_generation = generation
                self.last_frame = None
                self.preview_jpeg = None
                self.buffer = FrameBuffer()
                self._perc.clear(); self._lag.clear(); self._stamps.clear()
            self._black = float(im[::16, ::16].mean()) < 3.0
            elapsed = self.tactile.update(im, meta)
            if elapsed is not None:
                self._perc.append(elapsed); self._lag.append(elapsed)
                self._stamps.append(time.perf_counter())
            return  # no normal YOLO, Trigger, risk clips, or old detection boxes
        if self._resume_nav or generation != self._nav_generation:
            from tactile_feature.runtime import reset_navigation
            reset_navigation(self)
            self._resume_nav = False
            self._nav_generation = generation
            self._perc.clear(); self._lag.clear(); self._stamps.clear()
        if not self._warmed and hasattr(self.perception, "warmup"):''','exclusive branch')
    s=once(s,'        self.tactile.update(im, meta)  # after danger warnings; only samples fresh frames\n','','remove simultaneous inference')
    s=once(s,'        if (ev.extra.get("prio") or 2) >= 2:\n            self.tactile.danger()\n','','remove parallel danger linkage')
    # Navigation computation can finish in flight. Publish its outputs only if
    # the mode/generation is still current, serialized with mode acknowledgement.
    start=s.index('        self._perc.append(time.perf_counter() - tp)')
    end=s.index('\n    def _make_preview',start)
    block=s[start:end]
    s=s[:start]+'''        with self.tactile.lock:
            if not self.tactile.normal_valid(generation):
                return
'''+''.join('    '+line if line.strip() else line for line in block.splitlines(keepends=True))+s[end:]
    s=once(s,'            now_ = time.perf_counter()', '            now_ = time.perf_counter()\n            tactile_selected = self.tactile.snapshot()[1]', 'status mode')
    s=once(s,'"source": self.source_label, "perception": self.perception.name,',
           '"source": self.source_label, "mode": "tactile" if tactile_selected else "navigation",\n                       "perception": "tactile" if tactile_selected else self.perception.name,','status model')
    s=once(s,'"trigger": getattr(self.trigger, "name", "?"), "events": self.events,',
           '"trigger": "paused" if tactile_selected else getattr(self.trigger, "name", "?"), "events": self.events,','status trigger')
    s=once(s,'"hb": getattr(self.trigger, "info", None) or None',
           '"hb": None if tactile_selected else (getattr(self.trigger, "info", None) or None)','status overlay')
    return s


def server_patch(s):
    s=once(s,'SAYEYE_TACTILE_V1','SAYEYE_TACTILE_V2','server version')
    s=once(s,'action not in ("start", "stop", "confirm")','action not in ("start", "pause", "stop", "confirm")','pause command')
    s=once(s,'                        elif action == "stop":\n                            user.state.pop("pending_tactile", None)',
           '''                        elif action in ("pause", "stop"):
                            user.state.pop("pending_tactile", None)
                            await ws.send_text(json.dumps({"type":"tactile", "session":session, "control":True,
                                "state":"off" if action == "stop" else "paused", "text":"찾기를 중지했어요."}, ensure_ascii=False))''','pending pause')
    return s


PANEL='''    <!-- SAYEYE_TACTILE_V2 -->
    <section id="tactilePanel" hidden aria-label="점자블록 찾기">
      <div class="tactile-top"><button class="btn" id="tactileBack">← 기본 안내</button><b>점자블록 찾기</b></div>
      <p class="tactile-mode">점자블록 전용 · 장애물 경고는 일시 정지</p>
      <div id="tactileCamera"></div>
      <div class="tactile-result"><strong id="tactileHeading" tabindex="-1">점자블록 찾기</strong>
        <p id="tactileText" role="status"></p><small id="tactileStats"></small></div>
      <div class="tactile-actions">
        <button class="btn" id="tactileStop">찾기 중지</button>
        <button class="btn" id="tactileRestart" hidden>다시 찾기</button>
        <button class="btn" id="tactileRepeat">다시 듣기</button>
        <button class="btn" id="tactileConfirm" hidden>도착을 직접 확인했어요</button>
      </div>
    </section>
'''


def index_patch(s):
    s=once(s,'tactile.css?v=1','tactile.css?v=2','css version')
    s=once(s,'tactile.js?v=1','tactile.js?v=2','js version')
    a=s.index('    <!-- SAYEYE_TACTILE_V1 -->');b=s.index('    <p id="notice"',a)
    s=s[:a]+PANEL+s[b:]
    s=once(s,'카메라로 찾고 가까워질 때까지 안내받기','별도 화면에서 점자블록만 찾기','menu label')
    s=once(s,'function handle(m){\n  switch(m.type){', '''function handle(m){
  if(window.SayEyeTactile && window.SayEyeTactile.selected() && ['warn','dets'].includes(m.type)) return;
  switch(m.type){''','suppress obsolete normal results')
    s=once(s,"      if(prio>=2 && window.SayEyeTactile) window.SayEyeTactile.danger();\n",'', 'remove danger linkage')
    s=once(s,"  say('안내를 시작합니다. 휴대폰을 세로로, 가슴 높이에서 앞을 향하게 들어 주세요.');",
           "  if(!(window.SayEyeTactile && window.SayEyeTactile.selected())) say('안내를 시작합니다. 휴대폰을 세로로, 가슴 높이에서 앞을 향하게 들어 주세요.');",'mode-specific voice')
    s=once(s,'    if(S.saver && performance.now()-S.lastFrame < 200) return;',
           '    if(window.SayEyeTactile && !window.SayEyeTactile.allowFrame()) return;\n    if(S.saver && performance.now()-S.lastFrame < 200) return;','frame gate')
    s=once(s,"}, 'image/jpeg', 0.5);", "}, 'image/jpeg', window.SayEyeTactile && window.SayEyeTactile.selected() ? .85 : .5);",'detail quality')
    s=once(s,'setInterval(()=>{ if(S.running && S.wsOk && performance.now()-S.t0>15000){',
           'setInterval(()=>{ if(S.running && S.wsOk && !(window.SayEyeTactile && window.SayEyeTactile.selected()) && performance.now()-S.t0>15000){','normal diagnostic guard')
    s=once(s,'  if(S.running && S.wsOk && S.spokeReady && !S.stallSaid',
           '  if(!(window.SayEyeTactile && window.SayEyeTactile.selected()) && S.running && S.wsOk && S.spokeReady && !S.stallSaid','normal stall guard')
    s=once(s,'function repeatLast(){ speech.unlock();',
           'function repeatLast(){ if(window.SayEyeTactile && window.SayEyeTactile.selected()){window.SayEyeTactile.repeat();return;} speech.unlock();','repeat active mode')
    s=once(s,"    case 'start': if(S.running)","    case 'start': if(window.SayEyeTactile && window.SayEyeTactile.selected()){window.SayEyeTactile.begin();break;} if(S.running)",'voice restart')
    s=once(s,'    ctx.drawImage(v,0,0,c.width,c.height); busy=true;',
           '    const tactileFrameToken=window.SayEyeTactile ? window.SayEyeTactile.frameToken() : null;\n    ctx.drawImage(v,0,0,c.width,c.height); busy=true;','capture epoch')
    s=once(s,'      if(!(S.ws && S.ws.readyState===1)) return;',
           '      if(!(S.ws && S.ws.readyState===1)) return;\n      if(window.SayEyeTactile && !window.SayEyeTactile.validFrame(tactileFrameToken)) return;','encoding epoch')
    s=once(s,'async function start(){\n  wake();',
           'async function start(){\n  const tactileStartupToken=window.SayEyeTactile ? window.SayEyeTactile.frameToken() : null;\n  wake();','camera startup epoch')
    s=once(s,"      const v=$('#cam'); v.srcObject=S.stream;",
           "      if(window.SayEyeTactile && tactileStartupToken!==window.SayEyeTactile.frameToken()){S.stream.getTracks().forEach(t=>t.stop());S.stream=null;return;}\n      const v=$('#cam'); v.srcObject=S.stream;",'cancel mode camera startup')
    # Old boxes are never drawn in tactile mode, including a delayed WS event.
    s=once(s,'  if(r.width && r.height && S.running',
           '  if(!(window.SayEyeTactile && window.SayEyeTactile.selected()) && r.width && r.height && S.running','overlay mode guard')
    s=once(s,'  if(!NAV.on || c.accuracy>50) return;',
           '  if((window.SayEyeTactile && window.SayEyeTactile.selected()) || !NAV.on || c.accuracy>50) return;','route speech suspension')
    return s


TRANSFORMS={'pipeline.py':pipeline_patch,'server.py':server_patch,'web/index.html':index_patch}


def plan(app):
    names=set(v1.camera_patch.PATCHES)|set(TRANSFORMS)
    originals={};changes={}
    for name in sorted(names):
        p=app/name
        if not p.is_file():raise ValueError(f'Missing {p}; run in SayEye code/app.')
        raw=p.read_bytes();originals[name]=raw
        s=raw.decode('utf-8-sig').replace('\r\n','\n')
        if name in v1.camera_patch.PATCHES and v1.camera_patch.MARKER not in s:s=v1.camera_patch.PATCHES[name](s)
        if name in TRANSFORMS and MARKER not in s:
            if v1.MARKER not in s:s=v1.TRANSFORMS[name](s)
            s=TRANSFORMS[name](s)
        if name.endswith('.py'):ast.parse(s,filename=name)
        data=s.replace('\n','\r\n' if b'\r\n' in raw else '\n').encode('utf-8')
        if raw.startswith(b'\xef\xbb\xbf'):data=b'\xef\xbb\xbf'+data
        if data!=raw:changes[name]=data
    for p in (ROOT/'payload').rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        name=p.relative_to(ROOT/'payload').as_posix();data=p.read_bytes()
        if p.suffix=='.py':ast.parse(data.decode(),filename=name)
        if not (app/name).is_file() or (app/name).read_bytes()!=data:changes[name]=data
    digest=hashlib.sha256((ROOT/'payload/weights/yolo11n_tactile.pt').read_bytes()).hexdigest()
    if digest!='79f0bb39a354dd66d367bb5b97184df626c85f91568456e099e49a8cdbfcd878':raise ValueError('Checkpoint checksum mismatch.')
    # Core Trigger files and normal weight are deliberately outside the plan.
    if any(n.startswith('navigation_trigger/') or n=='weights/final_10class_best.pt' for n in changes):raise ValueError('Refusing to modify navigation rules/weights.')
    return changes


# Reuse transactional install/backup implementation after replacing its planner.
v1.plan=plan
v1.install.__globals__['plan']=plan
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app',type=Path,default=Path.cwd());parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    try:
        v1.install(args.app,args.check)
        print('[OK] V2: exclusive tactile mode. Navigation Trigger rules and weights unchanged.')
    except Exception as e:
        print('[ERROR] No partial update retained:',e,file=sys.stderr);raise SystemExit(1)
