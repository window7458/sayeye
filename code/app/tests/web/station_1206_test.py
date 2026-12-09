"""12/6 역 안 대화 · 부르는 말 '씨아이' · 목적지 열차 시험 (서버 응답은 가짜, 화면 로직만):
① 한 문장에서 역 · 출구 · 묻는 것 뽑기 ("나 방금 인하역 도착했는데 나 지금 4번출구쪽이거든? 엘리베이터 어디에 있어?")
② 부르는 말: 씨아이 · 시아이 · CI · ci붙여쓰기
③ 역 · 출구 기억 → 다음 질문(승강장 가는 길)에 그대로, 한 단계씩 "다음"(부르지 않아도) · "다시" · 마지막엔 그 방향 열차
④ "엘리베이터 어느 쪽이야" → 표지판 읽기(주변 설명 서버), "부평역 가는 버스 언제 와" → /api/ride
실행: python code/app/tests/web/station_1206_test.py"""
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
   a._t=setTimeout(()=>{ a._t=null; a.paused=true; a.onended&&a.onended(); }, 30); }); },
 pause(){ if(a._t){ clearTimeout(a._t); a._t=null; } a.paused=true; } }; return a; }});
"""
STEPS = ['1번 2번 출입구 지상 1층 엘리베이터 탑승', '1번 2번 출입구 지하 1층', '표 받는곳 통과']


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(channel='chrome')
        pg = await (await b.new_context()).new_page(); errs = []; pg.on('pageerror', lambda e: errs.append(str(e)))
        calls = []

        async def api(route):
            u = urllib.parse.urlparse(route.request.url); q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
            calls.append((u.path, q))
            body = {'/api/elevator': dict(station='인하대', sentence='4번 출구에는 엘리베이터가 없어요. 인하대역 엘리베이터는 4곳이에요.'),
                    '/api/station': dict(station='인하대', lines=['수인분당']),
                    '/api/platform': dict(station='인하대', note='', paths=[dict(line='수인분당', start='1번 2번 출입구 엘리베이터', end='송도 방면', steps=STEPS)], sentence='x'),
                    '/api/train': dict(station='인하대', sentence='인하대역 수인분당 송도 방향 열차는 3분 뒤에 와요.'),
                    '/api/ride': dict(sentence='부평역에 가려면 인하대역 정류장에서 511번 버스를 타요. 3분 뒤에 와요.'),
                    }.get(u.path)
            if u.path == '/api/platform' and q.get('exit') == '4':      # 4번 출구엔 엘리베이터 길 없음 → 6번 권함
                body = dict(station='인하대', note='4번 출구에서 시작하는 엘리베이터 경로는 없어요. 가장 가까운 엘리베이터는 6번 7번 출구 사이로 약 80미터예요.',
                            suggest_exit='6', paths=[dict(start='1번 2번 출입구 엘리베이터', end='송도 방면', steps=STEPS), dict(start='6번 7번 출입구 엘리베이터', end='숭의 방면', steps=STEPS)], sentence='x')
            elif u.path == '/api/platform' and q.get('exit') == '6' and not q.get('dir'):
                body = dict(station='인하대', note='', paths=[dict(start='6번 7번 출입구 엘리베이터', end='송도 방면', steps=STEPS), dict(start='6번 7번 출입구 엘리베이터', end='숭의 방면', steps=STEPS)], sentence='x')
            if body is None:
                return await route.fulfill(status=404, body='{}')
            await route.fulfill(status=200, content_type='application/json', body=json.dumps(body, ensure_ascii=False))
        for path in ('elevator', 'station', 'platform', 'train', 'ride'):
            await pg.route(f'**/api/{path}*', api)
        scene = []
        async def sc(route):
            scene.append(route.request.post_data_buffer.decode('utf-8', 'ignore'))
            await route.fulfill(status=200, content_type='application/json', body=json.dumps({'answer': '앞쪽 표지판에 엘리베이터 쪽은 오른쪽이라고 돼 있어요.'}, ensure_ascii=False))
        await pg.route('**/api/scene', sc)
        await pg.route('**/api/tts*', lambda r: r.fulfill(status=200, content_type='audio/mpeg', body=urllib.parse.parse_qs(urllib.parse.urlparse(r.request.url).query).get('t', [''])[0].encode()))
        await pg.add_init_script(INIT)
        await pg.goto(f'http://127.0.0.1:{srv.server_port}/index.html', wait_until='domcontentloaded'); await asyncio.sleep(1.5)
        await pg.mouse.click(200, 300); await asyncio.sleep(0.5)
        hear = lambda t: pg.evaluate("(t)=>{ const g=Wake.gate([t]); if(g) return handleSpeech(g); return null; }", t)
        played = lambda: pg.evaluate("window.__played")
        reset = lambda: pg.evaluate("()=>{ speech.stop(); window.__played=[]; Wake.close(); }")

        # ② 부르는 말
        for w in ['씨아이 엘리베이터 어디야', '시아이, 엘리베이터 어디야', 'CI 엘리베이터 어디야', 'ci엘리베이터어디야', 'c.i. 엘리베이터 어디야', '세이아이 엘리베이터 어디야']:
            r = await pg.evaluate("(t)=>{ const g=Wake.gate([t]); Wake.close(); return g; }", w)
            print('② 부름', w, '→', r); assert r and r[0].replace(' ', '').startswith('엘리베이터'), (w, r)
        r = await pg.evaluate("()=>{ const g=Wake.gate(['시작 버튼 어디야 씨발']); Wake.close(); return g; }"); print('② 부르지 않음', r)

        # ① 한 문장 뽑기 (parseCommand 만)
        P = lambda t: pg.evaluate("(t)=>{ const c=parseCommand(t); return [c, S.elev, S.here, S.ride, S.plat, S.signWhat, S.trainP]; }", t)
        c = await P('나 방금 인하역 도착했는데 나 지금 4번출구쪽이거든? 엘리베이터 어디에 있어?'); print('①', c)
        assert c[0] == 'elevator' and c[1]['exit'] == '4' and '인하역' in c[1]['q'], c
        c = await P('나 지금 지하철역인데 엘리베이터 어디에 있어?'); print('①', c); assert c[0] == 'elevator' and c[1]['exit'] is None, c
        c = await P('나 지금 인하대역인데'); print('①', c); assert c[0] == 'station_here', c
        c = await P('나 지금 일번 출구 쪽이야'); print('①', c); assert c[0] == 'station_here' and c[2]['exit'] == '1', c
        c = await P('인하대역 도착했어'); print('①', c); assert c[0] == 'station_here', c
        c = await P('지하철역 도착했어'); print('①', c); assert c[0] == 'station_here', c
        c = await P('나 지금 인하대역인데 부평역 가는 버스 언제 와'); print('①', c); assert c[0] == 'ride' and c[3]['q'] == '부평역', c
        c = await P('인하대역에서 송도 가는 열차 언제 와'); print('①', c); assert c[0] == 'ride' and c[3]['q'] == '송도' and c[3]['frm'] == '인하대역', c
        c = await P('송도로 가려면 뭐 타야 돼'); print('①', c); assert c[0] == 'ride' and c[3]['q'] == '송도', c
        c = await P('엘리베이터 어느 쪽이야'); print('①', c); assert c[0] == 'sign' and c[5] == '엘리베이터', c
        c = await P('표지판 읽어줘'); print('①', c); assert c[0] == 'sign', c
        c = await P('나 지금 인하대역인데 송도 방면 승강장 가는 길 알려줘'); print('①', c); assert c[0] == 'platform' and c[4]['dir'] == '송도', c
        c = await P('인하대역 지하철 언제 와'); print('①', c); assert c[0] == 'train', c
        c = await P('지하철 언제 와'); print('①', c); assert c[0] == 'train' and c[6]['q'] is None, c
        c = await P('인하대역 가자'); print('①', c); assert c[0] == 'nav', c
        c = await P('부평 가는 길 알려줘'); print('①', c); assert c[0] == 'nav', c
        c = await P('여기 어디야'); print('①', c); assert c[0] == 'where', c

        # ③ 실제 흐름: 부르고 긴 문장 → 엘리베이터 (역 · 출구) → 기억 → 승강장 한 단계씩
        await reset(); calls.clear()
        await hear('씨아이 나 방금 인하역 도착했는데 나 지금 4번출구쪽이거든? 엘리베이터 어디에 있어?'); await asyncio.sleep(2.5)
        print('③ 호출', calls); assert calls and calls[0][0] == '/api/elevator' and calls[0][1].get('exit') == '4' and '인하역' in calls[0][1]['q'], calls
        pl = await played(); print('③ 말', pl); assert any('출구에는 엘리베이터가 없어요' in x for x in pl), pl
        await reset(); calls.clear()
        await hear('세이아이 일번 출구에서 송도 방면 승강장 가는 길 알려줘'); await asyncio.sleep(2.5)
        print('③ 호출', calls); assert calls[0][0] == '/api/platform' and calls[0][1]['q'] == '인하대' and calls[0][1].get('exit') == '1' and calls[0][1]['dir'] == '송도', calls
        pl = await played(); print('③ 말', pl); assert any('1단계' in x for x in pl), pl
        await reset(); await hear('다음'); await asyncio.sleep(0.8)        # 부르지 않아도
        pl = await played(); print('③ 다음', pl); assert any('2단계' in x for x in pl), pl
        await reset(); await hear('세이아이 다시'); await asyncio.sleep(0.8)
        pl = await played(); print('③ 다시', pl); assert any('2단계' in x for x in pl), pl
        await reset(); await hear('다음'); await asyncio.sleep(0.8)
        pl = await played(); print('③ 다음', pl); assert any('3단계' in x and '마지막' in x for x in pl), pl
        await reset(); calls.clear(); await hear('다음'); await asyncio.sleep(1.5)
        pl = await played(); print('③ 끝', pl, calls); assert any('송도 방면 승강장이에요' in x for x in pl) and calls[0][0] == '/api/train' and calls[0][1]['toward'] == '송도 방면', (pl, calls)
        assert not await pg.evaluate("STEP.on")
        await reset(); r = await hear('다음'); print('③ 끝난 뒤 다음(부르지 않음) →', r); assert r is None

        # ④ 표지판 · 목적지
        await reset(); await hear('세이아이 엘리베이터 어느 쪽이야'); await asyncio.sleep(2)
        print('④ 표지판', scene[-1][:120] if scene else None); assert scene and '표지판' in scene[-1]
        await reset(); calls.clear(); await hear('세이아이 부평역 가는 버스 언제 와'); await asyncio.sleep(2.5)
        print('④ 목적지', calls); assert calls[0][0] == '/api/ride' and calls[0][1]['q'] == '부평역' and calls[0][1]['frm'] == '인하대', calls
        pl = await played(); assert any('오백십일번' in x for x in pl), pl

        # ⑤ 12/6 질문 그대로: 4번 출구 쪽에서 승강장 엘리베이터 / 밖으로 나가는 엘리베이터
        await reset(); calls.clear()
        await hear('세이아이 나 지금 4번출구쪽인데 승강장으로 내려가는 엘리베이터 가려면 어떻게 해야해?'); await asyncio.sleep(2.5)
        pl = await played(); print('⑤ 승강장', calls, pl)
        assert calls[0][0] == '/api/platform' and calls[0][1]['exit'] == '4' and await pg.evaluate("Ask.kind") == 'platfrom', calls
        await reset(); calls.clear(); await hear('네'); await asyncio.sleep(2.5)     # 부르지 않아도 (묻는 중)
        pl = await played(); print('⑤ 네', calls, pl); assert calls[0][1]['exit'] == '6' and await pg.evaluate("Ask.kind") == 'platdir', calls
        assert any('어느 방면' in x for x in pl), pl
        await reset(); calls.clear(); await hear('송도 방면이요'); await asyncio.sleep(2.5)
        pl = await played(); print('⑤ 송도', calls, pl); assert calls[0][1]['dir'] == '송도' and any('1단계' in x for x in pl), (calls, pl)
        await reset(); await hear('세이아이 그만'); await asyncio.sleep(0.5)
        assert not await pg.evaluate("STEP.on")
        await reset(); calls.clear()
        await hear('세이아이 나 지금 4번 출구 쪽이야'); await asyncio.sleep(2); calls.clear()
        await hear('세이아이 밖으로 나가는 엘리베이터는 몇번 출구쪽에 있어? 어떻게 가야해?'); await asyncio.sleep(2.5)
        print('⑤ 밖', calls); assert calls[0][0] == '/api/elevator' and calls[0][1]['kind'] == 'out' and calls[0][1]['q'] == '인하대' and calls[0][1]['exit'] == '4', calls
        await reset(); calls.clear()
        await hear('세이아이 승강장으로 가는 엘리베이터는 어디 있어'); await asyncio.sleep(2.5)
        print('⑤ 안', calls); assert calls[0][0] == '/api/elevator' and calls[0][1]['kind'] == 'in', calls
        # 방면 물을 때 '아니요' → 취소
        await reset(); calls.clear(); await hear('세이아이 6번 출구 쪽이야 승강장 가는 길 알려줘'); await asyncio.sleep(2.5)
        assert await pg.evaluate("Ask.kind") == 'platdir', calls
        await hear('아니요'); await asyncio.sleep(0.5); assert await pg.evaluate("Ask.kind") is None and not await pg.evaluate("STEP.on")
        # ⑥ 출구 → 출구: "4번 출구에서 2번 출구까지 어떻게 가" → 밖으로 걷는 길 안내 (navStart 'OO역 N번출구')
        await pg.evaluate("()=>{ window.__nav=null; navStart=(q)=>{ window.__nav=q; }; }")
        c = await P('나 지금 사번 출구 쪽인데 이번 출구까지 어떻게 가'); print('⑥', c[0], await pg.evaluate("S.exitNav")); assert c[0] == 'exit_nav'
        await reset(); await hear('세이아이 4번 출구에서 2번 출구까지 어떻게 가'); await asyncio.sleep(1.5)
        nv = await pg.evaluate("window.__nav"); pl = await played(); print('⑥ 길', nv, pl); assert nv == '인하대역 2번출구', nv
        c = await P('2번 출구 엘리베이터 어떻게 가'); assert c[0] == 'elevator', c
        print('오류', errs); assert not errs
        await b.close()
    print('station 1206 ok')

asyncio.run(main())
