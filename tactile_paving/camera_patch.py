#!/usr/bin/env python3
r"""SayEye final: large camera preview + the existing trigger's walking corridor.

Run with the server stopped, from code/app:
    .\.venv\Scripts\python.exe "$env:USERPROFILE\Downloads\sayeye_camera_patch.py"

No packages are installed. Original files are backed up before writing.
The detector, trigger rules, model weights and camera upload resolution are unchanged.
Restart server.py with --imgsz 960 after applying this patch.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import sys

MARKER = "SAYEYE_LARGE_CAMERA_V1"

CSS = r"""
/* SAYEYE_LARGE_CAMERA_V1: camera uses half the visible browser height. */
.hasvideo .app{overflow-y:auto;overflow-x:hidden;padding-top:max(10px,env(safe-area-inset-top));padding-bottom:max(10px,env(safe-area-inset-bottom))}
.hasvideo .upper{flex:0 0 auto;padding:0 12px;min-height:auto}
.hasvideo .top{min-height:44px;margin-right:0}
.hasvideo #stage{position:relative;inset:auto;flex:none;width:100%;height:50vh;height:50dvh;margin:10px 0 0;border-radius:18px}
#stage video,#stage img{object-fit:contain}
.hasvideo .say{margin-top:8px;padding-right:0}
.hasvideo .say small{display:none}
.hasvideo .say h1{font-size:22px;line-height:1.2;margin:0}
.hasvideo .say p{font-size:15px;line-height:1.35;margin-top:4px;max-width:none}
.hasvideo .ear{flex:none;margin:8px 0 10px;padding:8px 10px;border-radius:12px;font-size:12px;gap:8px}
.hasvideo .ear .again{display:none}
.hasvideo .lower{flex:none;gap:8px;padding:0 12px}
.hasvideo .start{height:72px;min-height:72px;padding:0 16px;border-radius:18px}
.hasvideo .start .pill{font-size:11px;padding:3px 8px;margin-right:8px;vertical-align:middle}
.hasvideo .start h2{display:inline;font-size:26px;vertical-align:middle;margin:0}
.hasvideo .start small{font-size:12px;margin-top:6px}
.hasvideo .start .art{width:105px}
.hasvideo .tiles{gap:8px}
.hasvideo .tiles .tile{height:64px;min-height:64px;flex-direction:row;gap:8px;font-size:15px;border-radius:18px}
.hasvideo .tile svg{width:34px;height:34px;padding:7px;flex:none}
:root[data-hc="1"] #stage{outline:2px solid #FFD400;outline-offset:-2px}
"""

DRAW = r"""/* SAYEYE_LARGE_CAMERA_V1: video and overlays use the same contain transform. */
const ov=$('#ov'), octx=ov.getContext('2d');
const DET_NAMES={person:'사람',bicycle:'자전거',scooter:'킥보드',motorcycle:'오토바이',car:'차량',bus:'버스',other_vehicle:'차량',obstacle:'장애물',stairs:'계단',traffic_light:'신호등'};
function draw(){
  const r=ov.getBoundingClientRect(), dpr=window.devicePixelRatio||1;
  const pw=Math.round(r.width*dpr), ph=Math.round(r.height*dpr);
  if(ov.width!==pw || ov.height!==ph){ ov.width=pw; ov.height=ph; }
  octx.setTransform(dpr,0,0,dpr,0,0); octx.clearRect(0,0,r.width,r.height);
  const fresh=Math.min(2500,Math.max(700,S.fps>0?2500/S.fps:2500));
  if(r.width && r.height && S.running && S.prev && !S.saver && S.wsOk && S.dets && performance.now()-S.detsAt<fresh){
    const v=$('#cam'), im=$('#pv'), m=S.dets;
    const sw=(!v.hidden&&v.videoWidth)||(!im.hidden&&im.naturalWidth)||0;
    const sh=(!v.hidden&&v.videoHeight)||(!im.hidden&&im.naturalHeight)||0;
    // Discard old-orientation results until a matching frame reaches the server.
    if(sw && sh && m.W>0 && m.H>0 && Math.abs((sw/sh)/(m.W/m.H)-1)<.02){
      const k=Math.min(r.width/sw,r.height/sh), fw=sw*k, fh=sh*k;
      const ox=(r.width-fw)/2, oy=(r.height-fh)/2;
      octx.save(); octx.beginPath(); octx.rect(ox,oy,fw,fh); octx.clip();
      const path=m.overlay && m.overlay.path;
      function polygon(points,fill,dashed){
        if(!Array.isArray(points) || points.length<3 || !points.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite))) return false;
        octx.beginPath();
        points.forEach(([x,y],i)=>{ if(i) octx.lineTo(ox+x*fw,oy+y*fh); else octx.moveTo(ox+x*fw,oy+y*fh); });
        octx.closePath(); octx.strokeStyle='#48F2D0'; octx.lineWidth=2;
        octx.setLineDash(dashed?[6,4]:[]);
        if(fill){ octx.fillStyle='rgba(72,242,208,.13)'; octx.fill(); }
        octx.stroke(); octx.setLineDash([]); return true;
      }
      let pathShown=false;
      if(path){
        pathShown=polygon(path.polygon,true,!path.valid);
        if(path.obstacle_polygon) polygon(path.obstacle_polygon,false,true);
      }
      octx.font='600 11px system-ui'; octx.textBaseline='top';
      for(const [id,cls,x1,y1,x2,y2] of m.d||[]){
        if(![x1,y1,x2,y2].every(Number.isFinite)||x2<=x1||y2<=y1) continue;
        const x=ox+x1*fw,y=oy+y1*fh,bw=(x2-x1)*fw,bh=(y2-y1)*fh;
        octx.lineWidth=2; octx.strokeStyle='rgba(255,255,255,.95)';
        octx.strokeRect(x,y,bw,bh);
        const label=DET_NAMES[cls]||cls, tw=octx.measureText(label).width+8;
        const tx=Math.max(ox,Math.min(x,ox+fw-tw)), ty=Math.max(oy,Math.min(y-17,oy+fh-17));
        octx.fillStyle='rgba(11,18,32,.8)'; octx.fillRect(tx,ty,tw,17);
        octx.fillStyle='#fff'; octx.fillText(label,tx+4,ty+2);
      }
      if(pathShown){
        const label=path.valid?'보행 경로':'보행 경로 · 방향 추정 중';
        octx.font='600 12px system-ui';
        const tw=octx.measureText(label).width+12;
        octx.fillStyle='rgba(11,18,32,.8)'; octx.fillRect(ox+6,oy+6,tw,22);
        octx.fillStyle='#48F2D0'; octx.fillText(label,ox+12,oy+10);
      }
      octx.restore();
    }
  }
  requestAnimationFrame(draw);
}
"""

OVERLAY_METHOD = '''    # SAYEYE_LARGE_CAMERA_V1: reuse the live policy geometry for display only.
    def _set_preview_overlay(self, debug, width, height):
        self.preview_overlay = None
        try:
            from dataclasses import replace
            from hazard_policy import corridor_geometry
            ctx = debug.get("context")
            if not ctx or width <= 0 or height <= 0:
                return
            cfg = self.p.core.policy.config
            # The polygon does not depend on the object's box. Request it even
            # when no objects were detected, using the same current context.
            box = (0.0, 0.0, float(width), float(height))
            def points(config):
                geo = corridor_geometry(box, ctx, width, height, config)
                poly = np.asarray(geo["polygon"], dtype=float) / [width, height]
                if poly.shape != (4, 2) or not np.isfinite(poly).all():
                    raise ValueError("Invalid corridor polygon")
                # Do not clamp vertices: canvas clips the projected polygon.
                return np.round(poly, 6).tolist()
            path = {"polygon": points(cfg), "valid": bool(ctx.get("path_valid"))}
            if cfg.feedback2:
                # HazardPolicy uses a narrower corridor for class 7 obstacles.
                path["obstacle_polygon"] = points(replace(cfg, corridor_half_m=.80, path_min_overlap=.35))
            self.preview_overlay = {"path": path}
        except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
            # Display data must never interrupt detection or warning delivery.
            self.preview_overlay = None

'''


def replace_once(text, old, new, label):
    count = text.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected one matching block, found {count}. No files changed.")
    return text.replace(old, new, 1)


def patch_index(text):
    text = replace_once(text, "</style>", CSS + "\n</style>", "camera CSS")
    text = replace_once(text, "'주변을<br>살피고 있어요'", "'주변을 살피고 있어요'", "status heading")
    text = replace_once(text, "const vid = S.running && S.prev;", "const vid = S.running && S.prev && !S.saver;", "preview visibility")
    text = replace_once(text, "S.spokeReady=false;\n  try{", "S.spokeReady=false; S.dets=null; S.detsAt=0;\n  try{", "clear old overlays")
    begin = "const ov=$('#ov'), octx=ov.getContext('2d');"
    end = "\nload(); applySettings(); calmView(); connect(); requestAnimationFrame(draw);"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError("camera drawing block not found. No files changed.")
    start, finish = text.index(begin), text.index(end)
    if start >= finish:
        raise ValueError("camera drawing block order changed. No files changed.")
    text = text[:start] + DRAW + text[finish:]
    return text


def patch_nav(text):
    text = replace_once(text, '        self.info = {"imgsz": imgsz, "crop": crop}',
                        '        self.preview_overlay = None\n        self.info = {"imgsz": imgsz, "crop": crop}', "overlay initialization")
    text = replace_once(text, "    def set_cam_h(self, h: float):", OVERLAY_METHOD + "    def set_cam_h(self, h: float):", "overlay geometry")
    text = replace_once(text, "            try:\n                events, debug = self.p.step(image, fidx, t)",
                        "            self.preview_overlay = None\n            try:\n                events, debug = self.p.step(image, fidx, t)", "clear failed frame")
    text = replace_once(text, "            self._pending = events\n", "            self._pending = events\n            self._set_preview_overlay(debug, image.shape[1], image.shape[0])\n", "current frame overlay")
    return text


def patch_pipeline(text):
    old = '        self.emit({"type": "dets", "t": round(t, 2), "W": W, "H": H,\n'
    new = old + '                   # SAYEYE_LARGE_CAMERA_V1: same-frame normalized walking corridor\n                   "overlay": getattr(self.perception, "preview_overlay", None),\n'
    return replace_once(text, old, new, "overlay websocket message")


PATCHES = {"web/index.html": patch_index, "nav_trigger.py": patch_nav, "pipeline.py": patch_pipeline}


def prepare(app):
    planned = []
    for name, patch in PATCHES.items():
        file = app / name
        if not file.is_file():
            raise ValueError(f"Missing file: {file}. Run this command from SayEye/code/app.")
        original = file.read_bytes()
        text = original.decode("utf-8-sig").replace("\r\n", "\n")
        if MARKER in text:
            print(f"[SKIP] Already patched: {name}")
            continue
        edited = patch(text)
        if name.endswith(".py"):
            ast.parse(edited, filename=name)
        if name.endswith(".html"):
            ids = re.findall(r'\bid="([^"\s]+)"', edited)
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate HTML IDs. No files changed.")
        newline = "\r\n" if b"\r\n" in original else "\n"
        payload = edited.replace("\n", newline).encode("utf-8")
        if original.startswith(b"\xef\xbb\xbf"):
            payload = b"\xef\xbb\xbf" + payload
        planned.append((name, file, original, payload))
    return planned


def apply(app, check=False):
    app = app.expanduser().resolve()
    if not (app / "server.py").is_file():
        raise ValueError(f"server.py not found in {app}. Run from SayEye/code/app or pass --app PATH.")
    planned = prepare(app)   # Validate all three files before writing any of them.
    if not planned:
        print("Already applied. Restart the server with --imgsz 960 and refresh your phone.")
        return
    if check:
        for name, *_ in planned:
            print(f"[CHECK OK] {name}")
        return
    backup = app / "camera_patch_backups" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for name, file, *_ in planned:
        dest = backup / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, dest)
    changed = []
    try:
        for name, file, original, payload in planned:
            if file.read_bytes() != original:
                raise RuntimeError(f"File changed while applying patch: {name}")
            temp = file.with_name(file.name + ".camera_patch_tmp")
            try:
                temp.write_bytes(payload)
                os.replace(temp, file)
                changed.append((name, file))
            finally:
                temp.unlink(missing_ok=True)
    except Exception:
        for name, file in reversed(changed):
            shutil.copy2(backup / name, file)
        raise
    for name, *_ in planned:
        print(f"[OK] {name}")
    print(f"Backup: {backup}")
    print("Done. Camera preview: half screen. Walking corridor: cyan (inner dashed = obstacle corridor).")
    print("Detector/trigger rules unchanged. Restart the server with --imgsz 960, then refresh your phone.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, default=Path.cwd(), help="SayEye code/app directory")
    parser.add_argument("--check", action="store_true", help="Check compatibility without modifying files")
    args = parser.parse_args()
    try:
        apply(args.app, args.check)
    except Exception as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
