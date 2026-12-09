"""12/6 도착은 2 m 안에서만 (지나치면 6 m 안 → 3 m 멀어질 때) · '30미터 뒤에 도착' 대신 '30미터 남았어요' ·
"인하대역 가자" → "6번 7번 출구 사이에 엘리베이터가 있어요. 그쪽 출구로 안내할까요?" → 네 → '인하대역 1번 출구'로 길 안내.
실행: python code/app/tests/web/arrive_1206_test.py"""
import asyncio, http.server, threading, functools, json, pathlib, urllib.parse
from playwright.async_api import async_playwright

WEB = str(pathlib.Path(__file__).resolve().parents[2] / 'web')
H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=WEB); H.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
INIT = """
window.__played=[];
class FakeSR { start(){ window.__rec=this; } abort(){} stop(){} }
Object.defineProperty(window,'webkitSpeechRecognition',{configurable:true,value:FakeSR}); Object.defineProperty(window,'SpeechRecognition',{configurable:true,value:FakeSR});
Object.defineProperty(window,'Audio',{configurable:true,value:function(){ const a={_s:'',_t:null,onended:null,onerror:null,volume:1,playbackRate:1,preload:'',muted:false,paused:true,
 set src(v){a._s=v}, get src(){return a._s},
 play(){ if(!String(a._s).startsWith('blob:')) return Promise.resolve(); const me=a._s; return fetch(me).then(r=>r.text()).then(t=>{ if(a._s!==me) return; window.__played.push(t); a.paused=false;
   a._t=setTimeout(()=>{ a._t=null; a.paused=true; a.onended&&a.onended(); }, 20); }); },
 pause(){ if(a._t){ clearTimeout(a._t); a._t=null; } a.paused=true; } }; return a; }});
"""
LAT, LON = 37.4480, 126.6500


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(channel='chrome')
        pg = await (await b.new_context()).new_page(); errs = []; pg.on('pageerror', lambda e: errs.append(str(e)))
        await pg.route('**/api/tts*', lambda r: r.fulfill(status=200, content_type='audio/mpeg', body=urllib.parse.parse_qs(urllib.parse.urlparse(r.request.url).query).get('t', [''])[0].encode()))
        navq = []
        async def nv(route):
            navq.append(urllib.parse.parse_qs(urllib.parse.urlparse(route.request.url).query)['q'][0]); await route.fulfill(status=404, body='{}')
        await pg.route('**/api/nav?*', nv)
        await pg.route('**/api/elev_exit*', lambda r: r.fulfill(status=200, content_type='application/json', body=json.dumps(
            dict(station='인하대', exit='6', words='6번 7번 출구 사이', lat=LAT, lon=LON, m=193, name='인하대역 6번 출구'), ensure_ascii=False)))
        await pg.add_init_script(INIT)
        await pg.goto(f'http://127.0.0.1:{srv.server_port}/index.html', wait_until='domcontentloaded'); await asyncio.sleep(1.5)
        await pg.mouse.click(200, 300); await asyncio.sleep(0.5)
        played = lambda: pg.evaluate("window.__played")
        reset = lambda: pg.evaluate("()=>{ speech.stop(); window.__played=[]; }")

        async def walk(ds):
            await pg.evaluate("""([lat,lon])=>{ navLoad({steps:[{lat,lon,kind:'arrive',text:'도착했어요.'}], line:[[lat,lon]], distance:120, minutes:2});
                NAV.dest={name:'인하대역', lat, lon}; NAV.trip=false; NAV.goodN=5; }""", [LAT, LON])
            out = []
            for d in ds:
                await reset()
                await pg.evaluate("([lat,lon,d])=>navTick({latitude:lat-d/111320, longitude:lon, accuracy:5, speed:1})", [LAT, LON, d]); await asyncio.sleep(0.6)
                out.append((d, await played(), await pg.evaluate("NAV.on")))
            return out

        r = await walk([25, 12, 9, 5, 3, 2.5, 1.5])
        for x in r: print('① 접근', x)
        assert not any('도착했어요' in ' '.join(pl) for d, pl, on in r if d > 2), r
        assert any('10미터 남았어요' in ' '.join(pl) for d, pl, on in r if d == 12), r
        assert '도착했어요' in ' '.join(r[-1][1]) and not r[-1][2], r
        assert not any('뒤에 도착' in ' '.join(pl) for d, pl, on in r), r
        r = await walk([8, 5, 4, 7.5])
        for x in r: print('② 지나침', x)
        assert '도착했어요' in ' '.join(r[-1][1]) and not any('도착했어요' in ' '.join(pl) for d, pl, on in r[:-1]), r
        r = await walk([5, 6, 7])
        for x in r: print('③ 흔들림', x)
        assert not any('도착했어요' in ' '.join(pl) for d, pl, on in r) and r[-1][2], r
        await pg.evaluate("navStop(false)")

        # ④ "인하대역 가자" → 엘리베이터 출구 물음 → 네
        await pg.evaluate("""()=>{ const c={latitude:37.4502, longitude:126.6567, accuracy:8}; hereFast=()=>Promise.resolve(c); hereNow=()=>Promise.resolve(c); }""")
        await reset(); await pg.evaluate("runCommand('nav')") if False else None
        await pg.evaluate("()=>{ S.navQuery='인하대역'; runCommand('nav'); }"); await asyncio.sleep(1.2)
        pl = await played(); print('④ 물음', pl, await pg.evaluate("Ask.kind"))
        assert await pg.evaluate("Ask.kind") == 'elevexit' and any('엘리베이터가 있어요' in x for x in pl), pl
        await pg.evaluate("()=>{ const g=Wake.gate(['네']); if(g) handleSpeech(g); }"); await asyncio.sleep(1.2)
        print('④ 네 →', navq); assert navq and navq[-1] == '인하대역 6번 출구', navq
        await pg.evaluate("()=>{ S.navQuery='인하대역'; runCommand('nav'); }"); await asyncio.sleep(1.2)
        await pg.evaluate("()=>{ const g=Wake.gate(['아니요']); if(g) handleSpeech(g); }"); await asyncio.sleep(1.2)
        print('④ 아니요 →', navq); assert navq[-1] == '인하대역', navq
        await pg.evaluate("()=>{ S.navQuery='인하대역 2번출구'; runCommand('nav'); }"); await asyncio.sleep(1.2)
        print('④ 출구 직접 →', navq, await pg.evaluate("Ask.kind")); assert navq[-1] == '인하대역 2번출구' and await pg.evaluate("Ask.kind") is None
        print('오류', errs); assert not errs
        await b.close()
    print('arrive 1206 ok')

asyncio.run(main())
