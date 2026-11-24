#!/usr/bin/env python3
"""SayEye V6: start once; automatic observation and guidance independent of audio."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import install_v5 as v5

MARKER='SAYEYE_TACTILE_AUTO_V6'
once=v5.once


def plan(app):
    original=(app/'web/index.html').read_bytes()
    has_v6=MARKER in original.decode('utf-8-sig')
    changes=v5.v4._base_plan(app) if has_v6 else v5.plan(app)
    text=changes.get('web/index.html',original).decode('utf-8')
    crlf='\r\n' in text;text=text.replace('\r\n','\n')
    if MARKER not in text:
        text=once(text,'      <div id="tactileCamera"></div>',
            '      <!-- SAYEYE_TACTILE_AUTO_V6 -->\n      <p class="tactile-mode">한 번 시작하면 촬영과 안내가 자동으로 반복돼요.</p>\n      <div id="tactileCamera"></div>','automatic guidance explanation')
        text=once(text,'<button class="btn" id="tactileRepeat">멈추고 다시 확인</button>',
            '<button class="btn" id="tactileRepeat">지금 다시 확인</button>','optional recheck')
    for asset in ('tactile.css','tactile.js'):
        if asset+'?v=5' in text:text=once(text,asset+'?v=5',asset+'?v=6','V6 asset refresh')
        if text.count(asset+'?v=6')!=1:raise ValueError('Unexpected asset link: '+asset)
    if crlf:text=text.replace('\n','\r\n')
    data=text.encode('utf-8')
    if data!=original:changes['web/index.html']=data
    return changes


v5.v4.v2.v1.plan=plan
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--app',type=Path,default=Path.cwd());p.add_argument('--check',action='store_true')
    args=p.parse_args()
    try:
        v5.v4.v2.v1.install(args.app,args.check)
        print('[OK] V6: start once; automatic snapshots and guidance; no speech completion dependency.')
        print('[OK] Temporary delays retry automatically. Detection and normal Trigger unchanged.')
    except Exception as e:
        print('[ERROR]',e,file=sys.stderr);raise SystemExit(1)
