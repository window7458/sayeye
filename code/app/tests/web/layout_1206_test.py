"""12/6 · 12/10 긴 글이 아래 버튼(시작 · 다시 듣기 · 보호자 호출)에 가려지지 않는지: 작은 화면 3개 × 짧은 · 긴 · 아주 긴 글.
글 상자(#say)의 보이는 아래 끝이 아래 버튼 영역(.lower) 위에 있어야 하고, 넘치면 #say 안에서 스크롤돼야 한다.
실행: python code/app/tests/web/layout_1206_test.py [스크린샷 폴더]"""
import asyncio, http.server, threading, functools, pathlib, sys
from playwright.async_api import async_playwright

WEB = str(pathlib.Path(__file__).resolve().parents[2] / 'web')
H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=WEB); H.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
SHOT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
TEXTS = [('짧음', '대기 중', '안녕하세요,<br>준비됐어요', '"세이아이, 시작"이라고 말하거나 아래 버튼을 두 번 누르세요'),
         ('긴', '인하대역 · 송도 방면', '1 / 6 단계', '1번 2번 출입구 지상 1층 엘리베이터 탑승'),
         ('아주 긴', '방금', '4번 출구에는 엘리베이터가 없어요. 가장 가까운 건 6번 7번 출구 사이 엘리베이터로, 4번 출구에서 약 80미터 떨어져 있어요.',
          '인하대역 엘리베이터는 4곳이에요. 밖으로 나가는 건 1번 2번 출구 사이, 6번 7번 출구 사이에 있어요. 승강장으로 가는 건 우측게이트 옆 인천행 타는 곳, 우측게이트 옆 송도방면 타는 곳에 있어요. 카메라로 표지판을 보려면 엘리베이터 어느 쪽이야라고 물어보세요.')]


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(channel='chrome')
        for w, h in [(360, 640), (360, 520), (390, 844)]:
            pg = await (await b.new_context(viewport={'width': w, 'height': h}, device_scale_factor=2)).new_page()
            await pg.add_init_script("Object.defineProperty(window,'webkitSpeechRecognition',{configurable:true,value:class{start(){}abort(){}stop(){}}});")
            await pg.goto(f'http://127.0.0.1:{srv.server_port}/index.html', wait_until='domcontentloaded'); await asyncio.sleep(1.2)
            await pg.evaluate("()=>{ const s=document.getElementById('splash'); if(s) s.remove(); }")
            if h < 600:   # 12/10: 아주 작은 화면은 권한 허락 뒤(빨간 안내 없음) 상태로 봄 — 안내까지 있으면 두 줄 + 두 줄 자리가 물리적으로 없음
                await pg.add_style_tag(content='#notice{display:none!important}'); await pg.evaluate("()=>fitSay()")
            for name, lab, hh, pp in TEXTS:
                await pg.evaluate("([a,b,c])=>say3(a,b,c)", [lab, hh, pp]); await asyncio.sleep(0.6)
                await pg.evaluate("()=>Promise.all(document.getAnimations().filter(a=>a.effect.getTiming().iterations!==Infinity).map(a=>a.finished.catch(()=>0)))")
                r = await pg.evaluate("""()=>{ const s=document.getElementById('say').getBoundingClientRect(), l=document.querySelector('.lower').getBoundingClientRect(),
                    e=document.getElementById('ear').getBoundingClientRect(), say=document.getElementById('say');
                    return {sayBottom:s.bottom, lowerTop:l.top, earTop:e.top, earBottom:e.bottom, scroll:say.scrollHeight>say.clientHeight+1, hH:document.getElementById('sayH').clientHeight, hS:document.getElementById('sayH').scrollHeight, hLh:parseFloat(getComputedStyle(document.getElementById('sayH')).lineHeight), pH:document.getElementById('sayP').clientHeight, pS:document.getElementById('sayP').scrollHeight, pVis:Math.min(document.getElementById('sayP').getBoundingClientRect().bottom,s.bottom)-document.getElementById('sayP').getBoundingClientRect().top, pLh:parseFloat(getComputedStyle(document.getElementById('sayP')).lineHeight), earHidden:document.getElementById('ear').offsetParent===null, h1:getComputedStyle(document.getElementById('sayH')).fontSize}; }""")
                print(f'{w}x{h} {name}', r)
                if r['earHidden']: assert r['sayBottom'] <= r['lowerTop'] + 1, (w, h, name, r)   # 12/10: 자리가 모자라면 '말하는 중' 줄을 숨김
                else: assert r['sayBottom'] <= r['earTop'] + 1 and r['earBottom'] <= r['lowerTop'] + 1, (w, h, name, r)
                assert r['hH'] >= r['hS'] - 1 and r['pVis'] >= min(r['pLh'] * 2, r['pS']) - 1, ('12/10 큰 글씨는 다, 회색 글씨는 두 줄', w, h, name, r)
                if SHOT:
                    SHOT.mkdir(parents=True, exist_ok=True); await pg.screenshot(path=str(SHOT / f'{w}x{h}_{name}.png'))
            await pg.close()
        await b.close()
    print('layout ok')

asyncio.run(main())
