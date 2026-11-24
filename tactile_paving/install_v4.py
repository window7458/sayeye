#!/usr/bin/env python3
"""SayEye tactile V4: one snapshot after each response; same model and Trigger."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import install_v2 as v2

_base_plan = v2.plan


def plan(app):
    changes = _base_plan(app)
    name = 'web/index.html'
    raw = changes.get(name, (app/name).read_bytes())
    text = raw.decode('utf-8')
    for asset in ('tactile.css', 'tactile.js'):
        new = asset+'?v=4'
        for version in (2, 3):
            old = asset+f'?v={version}'
            if old in text:
                text = v2.once(text, old, new, 'V4 asset refresh')
        if text.count(new) != 1:
            raise ValueError('Unexpected tactile asset link: '+asset)
    marker='SAYEYE_TACTILE_SAMPLING_V4'
    hook="""    // SAYEYE_TACTILE_SAMPLING_V4: independent snapshot sender; normal path unchanged.
    if(window.SayEyeTactile && window.SayEyeTactile.selected()){
      window.SayEyeTactile.sendFrame(v); return;
    }
"""
    if marker not in text:
        old="  S.timer=setInterval(()=>{\n    if(!S.running || S.mode!=='phone' || busy || !S.ws || S.ws.readyState!==1 || S.ws.bufferedAmount>300000) return;"
        crlf='\r\n' in text
        normalized=text.replace('\r\n','\n')
        replacement="  S.timer=setInterval(()=>{\n"+hook+old.split('\n',1)[1]
        normalized=v2.once(normalized,old,replacement,'V4 snapshot sender')
        text=normalized.replace('\n','\r\n') if crlf else normalized
    elif text.count(marker)!=1 or text.count('window.SayEyeTactile.sendFrame(v); return;')!=1:
        raise ValueError('Unexpected V4 snapshot sender. No files changed.')
    data = text.encode('utf-8')
    if data != (app/name).read_bytes():changes[name]=data
    return changes


v2.v1.plan = plan
if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app',type=Path,default=Path.cwd())
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    try:
        v2.v1.install(args.app,args.check)
        print('[OK] V4: one frame at a time; next capture 500ms after response.')
        print('[OK] 960 / conf=0.40 / single view retained. Stale limit remains 3 seconds.')
        print('[OK] Existing Trigger rules and exclusive mode retained.')
    except Exception as e:
        print('[ERROR]',e,file=sys.stderr);raise SystemExit(1)
