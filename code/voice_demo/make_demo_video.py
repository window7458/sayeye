"""발표용 데모 영상 (mp4, 1280×720): 시연 기록(실제 서버 결과)으로 '말 → 들은 말 → 요청 → 답'을 소리와 함께 보여 줌.

1) 인터넷 되는 곳 (답 읽는 음성 합성)  python make_demo_video.py prep
2) 아무 CPU (영상 합성)               python make_demo_video.py render
입력: results/voice_demo/live/<세션> (server.py가 저장한 실제 사용 기록)
글꼴: 나눔고딕 NanumGothic-Regular.ttf · NanumGothic-Bold.ttf (Google Fonts에서 받음) 폴더 = FONT_DIR, 기본 <저장소>/assets/fonts
- 사용자 말: 시연 때 서버에 실제로 보낸 녹음 그대로 (한국어 음성 합성 + 잡음)
- 기다림: 서버가 실제로 걸린 시간(total_ms) 그대로
- 답 읽기: edge-tts SunHi (앱에서는 Heami)
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import sys
import textwrap
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import os
REPO = Path(__file__).resolve().parents[2]
R = REPO / "results" / "voice_demo"
W = R / "video_work"  # 데모마다 W/<이름>
SAMPLES = Path(os.environ.get("SAMPLE_DIR", str(REPO / "data" / "docci_urban" / "images")))
FONT = os.environ.get("FONT_DIR", str(REPO / "assets" / "fonts")) + "/NanumGothic-{}.ttf"
SR, FPS, SIZE = 24000, 15, (1280, 720)
START, END = None, None  # live 차례 범위
PICK = [("도시 거리 · 낮", [0, 1, 2, 3, 4]), ("밤거리", [0, 2])]  # 시연 기록에서 쓸 장면 · 차례
INTENT = {"describe": "풍경 묘사", "more": "더 자세히", "shorter": "더 짧게", "question": "질문", "retake": "다시 찍기", "stop": "그만", "unknown": "못 알아들음"}

NAVY, BLUE, CARD, INK, GRAY, BG, RED = (0, 53, 122), (47, 109, 181), (238, 243, 250), (17, 17, 17), (95, 99, 104), (250, 251, 253), (224, 32, 27)


def load_record():
    t = (R / "시연기록.html").read_text(encoding="utf-8")
    return json.loads(re.search(r"const D = (\{.*?\});\nconst \$", t, re.S).group(1))


def decode(raw: bytes) -> np.ndarray:
    c = av.open(io.BytesIO(raw)); rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
    out = [f.to_ndarray().ravel() for fr in c.decode(audio=0) for f in rs.resample(fr)]
    return np.concatenate(out).astype(np.float32)


def prep():
    import edge_tts
    W.mkdir(parents=True, exist_ok=True)
    D = load_record(); plan = []
    for title, idx in PICK:
        sc = next(s for s in D["scenes"] if s["title"] == title)
        img = SAMPLES / {"도시 거리 · 낮": "test_00040.jpg", "실내 · 영화관 매표소": "test_01962.jpg", "밤거리": "test_00969.jpg"}[title]
        for k in idx:
            t = sc["turns"][k]; key = f"{len(plan):02d}"
            (W / f"{key}_q.webm").write_bytes(base64.b64decode(t["audio"].split(",", 1)[1]))
            if t["answer"]:
                async def go(text=t["answer"]):
                    b = b""
                    async for ch in edge_tts.Communicate(text, "ko-KR-SunHiNeural", rate="+5%").stream():
                        if ch["type"] == "audio":
                            b += ch["data"]
                    return b
                (W / f"{key}_a.mp3").write_bytes(asyncio.run(go()))
            plan.append({"key": key, "scene": title, "image": str(img), "said": t["said"], "voice": t["voice"], "snr": t["snr"],
                         "heard": t["asr"]["text"], "intent": t["intent"]["intent"], "by": t["intent"]["by"], "answer": t["answer"],
                         "level": t.get("level"), "timing": t["timing"]})
            print(key, t["said"], "→", t["answer"][:40], flush=True)
    (W / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")


def prep_live(sid_dir, name="live", scene="직접 말한 시연"):
    global W
    W = R / "video_work" / name
    """데모 페이지에서 직접 말한 기록(live/<세션>)으로 계획을 만듦: 녹음은 본인 목소리 그대로"""
    import edge_tts, shutil
    W.mkdir(parents=True, exist_ok=True)
    for f in W.glob("*"):
        f.unlink()
    d = Path(sid_dir); plan = []
    for j in sorted(d.glob("*.json"))[START:END]:
        r = json.loads(j.read_text(encoding="utf-8")); key = f"{len(plan):02d}"
        shutil.copy(j.with_suffix(".webm"), W / f"{key}_q.webm")
        img = j.with_suffix(".jpg")
        if r["answer"]:
            async def go(text=r["answer"]):
                b = b""
                async for ch in edge_tts.Communicate(text, "ko-KR-SunHiNeural", rate="+5%").stream():
                    if ch["type"] == "audio":
                        b += ch["data"]
                return b
            (W / f"{key}_a.mp3").write_bytes(asyncio.run(go()))
        plan.append({"key": key, "scene": scene, "image": str(img), "said": r["asr"]["text"].rstrip("."), "voice": "본인", "snr": None,
                     "heard": r["asr"]["text"], "intent": r["intent"]["intent"], "by": r["intent"]["by"], "answer": r["answer"],
                     "level": r.get("level"), "timing": r["timing"]})
        print(key, r["asr"]["text"], "→", (r["answer"] or "")[:40], flush=True)
    (W / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------- 그리기 ----------
F = {(s, b): ImageFont.truetype(FONT.format("Bold" if b else "Regular"), s) for s in (18, 20, 22, 24, 26, 30) for b in (0, 1)}


def wrap(d, text, font, width):
    lines, cur = [], ""
    for ch in text:
        if d.textlength(cur + ch, font=font) > width and cur:
            cut = cur.rfind(" ")
            if cut > len(cur) * 0.6:
                lines.append(cur[:cut]); cur = cur[cut + 1:] + ch
            else:
                lines.append(cur); cur = ch
        else:
            cur += ch
    return lines + ([cur] if cur else [])


def photo(path, box):
    im = Image.open(REPO / path).convert("RGB"); im.thumbnail(box)  # 상대 경로는 저장소 기준
    return im


def frame(state, photos):
    """state: scene, image, cards [(turn, stage)], live (자막), clock"""
    im = Image.new("RGB", SIZE, BG); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, SIZE[0], 64], fill=NAVY)
    d.text((28, 16), "말로 듣는 풍경 · 보조 기능 데모", font=F[(26, 1)], fill=(255, 255, 255))
    d.text((SIZE[0] - 28, 20), state["scene"], font=F[(22, 0)], fill=(205, 220, 240), anchor="ra")
    p = photos[state["image"]]; px, py = 28 + (500 - p.width) // 2, 84
    im.paste(p, (px, py))
    d.text((28, py + p.height + 12), state.get("photo_note", "이번에 본 사진"), font=F[(18, 0)], fill=GRAY)
    # 오른쪽: 대화 카드 (최근 것이 아래)
    x0, x1, y = 556, SIZE[0] - 28, 84
    blocks = []
    for t, stage in state["cards"][-3:]:
        lines = [("사용자", f"“{t['said']}”" + ("  (본인 목소리)" if t.get("voice") == "본인" else ""), 0, INK)]
        if stage >= 1:
            noise = f" · 잡음 {t['snr']} dB" if t["snr"] is not None else ""
            lines.append(("들은 말", t["heard"] + f"   (음성 인식 {t['timing']['asr_ms'] / 1000:.1f}초{noise})", 0, BLUE))
            lines.append(("요청", INTENT.get(t["intent"], t["intent"]) + ("  · 규칙" if t["by"] == "rule" else "  · Qwen 판단"), 1, NAVY))
        if stage >= 2:
            lines.append(("답", (t["answer"] or "(읽기를 멈춤)") + f"   [{t['timing']['total_ms'] / 1000:.1f}초]", 0, INK))
        blocks.append(lines)
    # 높이 맞추기: 넘치면 오래된 카드부터 버림
    def measure(lines):
        h = 18
        for lab, txt, b, col in lines:
            h += 30 * len(wrap(d, txt, F[(22, b)], x1 - x0 - 130)) + 8
        return h + 10
    while blocks and sum(measure(b) + 14 for b in blocks) > SIZE[1] - 84 - 110:
        blocks.pop(0)
    for lines in blocks:
        h = measure(lines); d.rounded_rectangle([x0, y, x1, y + h], 12, fill=CARD)
        yy = y + 14
        for lab, txt, b, col in lines:
            d.text((x0 + 16, yy + 2), lab, font=F[(20, 1)], fill=GRAY)
            for ln in wrap(d, txt, F[(22, b)], x1 - x0 - 130):
                d.text((x0 + 116, yy), ln, font=F[(22, b)], fill=col); yy += 30
            yy += 8
        y += h + 14
    # 아래 자막
    if state.get("live"):
        who, txt = state["live"]
        d.rectangle([0, SIZE[1] - 92, SIZE[0], SIZE[1]], fill=(20, 28, 40))
        d.text((28, SIZE[1] - 76), who, font=F[(20, 1)], fill=(150, 190, 240) if who == "사용자" else (255, 206, 120))
        for i, ln in enumerate(wrap(d, txt, F[(24, 0)], SIZE[0] - 220)[:2]):
            d.text((150, SIZE[1] - 78 + i * 32), ln, font=F[(24, 0)], fill=(255, 255, 255))
    return im


def render(name=None, out_name="데모_말로듣는풍경"):
    global W
    if name:
        W = R / "video_work" / name
    plan = json.loads((W / "plan.json").read_text(encoding="utf-8"))
    photos = {p["image"]: photo(p["image"], (500, 420)) for p in plan}
    seg = []  # (dur_s, state, audio or None)
    cards, scene = [], None
    for t in plan:
        if t["scene"] != scene:
            scene, cards = t["scene"], []
            seg.append((1.6, {"scene": scene, "image": t["image"], "cards": [], "live": ("안내", f"{scene}: 사진을 고르고 말로 부릅니다")}, None))
        q = decode((W / f"{t['key']}_q.webm").read_bytes())
        cards.append([t, 0])
        seg.append((len(q) / SR, {"scene": scene, "image": t["image"], "cards": [tuple(c) for c in cards], "live": ("사용자", t["said"])}, q))
        cards[-1][1] = 1
        seg.append((max(0.3, t["timing"]["total_ms"] / 1000), {"scene": scene, "image": t["image"], "cards": [tuple(c) for c in cards],
                                                             "live": ("처리 중", "알아들은 말로 요청을 고르고, 사진을 보고 답을 만드는 중")}, None))
        cards[-1][1] = 2
        a = decode((W / f"{t['key']}_a.mp3").read_bytes()) if (W / f"{t['key']}_a.mp3").exists() else np.zeros(int(0.6 * SR), np.float32)
        seg.append((len(a) / SR, {"scene": scene, "image": t["image"], "cards": [tuple(c) for c in cards],
                                  "live": ("안내 음성", t["answer"] or "(읽기를 멈춤)")}, a))
        seg.append((0.7, {"scene": scene, "image": t["image"], "cards": [tuple(c) for c in cards], "live": None}, None))
    total = sum(s[0] for s in seg); print(f"영상 길이 {total:.1f}초", flush=True)
    out = R / f"{out_name}.mp4"
    c = av.open(str(out), "w"); vs = c.add_stream("libx264", rate=FPS); vs.width, vs.height = SIZE; vs.pix_fmt = "yuv420p"
    vs.options = {"crf": "23", "preset": "medium"}
    as_ = c.add_stream("aac", rate=SR, layout="mono")
    audio = np.concatenate([s[2] if s[2] is not None else np.zeros(int(round(s[0] * SR)), np.float32) for s in seg])
    nfr = int(total * FPS) + 1; t_acc, i_seg, cache = 0.0, 0, {}
    bounds = np.cumsum([0] + [s[0] for s in seg])
    for n in range(nfr):
        tt = n / FPS
        while i_seg < len(seg) - 1 and tt >= bounds[i_seg + 1]:
            i_seg += 1
        if i_seg not in cache:
            cache = {i_seg: np.asarray(frame(seg[i_seg][1], photos))}
        vf = av.VideoFrame.from_ndarray(cache[i_seg], format="rgb24")
        for pk in vs.encode(vf):
            c.mux(pk)
    for pk in vs.encode(None):
        c.mux(pk)
    rs = av.AudioResampler(format=as_.codec_context.format.name, layout="mono", rate=SR)
    for i in range(0, len(audio), 1024):
        fr = av.AudioFrame.from_ndarray((np.clip(audio[i:i + 1024], -1, 1) * 32767).astype(np.int16)[None, :], format="s16", layout="mono")
        fr.sample_rate = SR; fr.pts = i
        for r in rs.resample(fr):
            for pk in as_.encode(r):
                c.mux(pk)
    for pk in as_.encode(None):
        c.mux(pk)
    c.close()
    # 슬라이드에 넣을 첫 화면(포스터)
    frame(seg[min(6, len(seg) - 1)][1], photos).save(R / f"{out_name}_포스터.png")
    # 슬라이드 표에 쓸 차례별 기록
    (R / f"{out_name}.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "live":      # live <세션 폴더> <이름> <장면 제목> [시작 끝]  (차례 범위)
        START, END = (int(a[5]), int(a[6])) if len(a) > 6 else (None, None)
        prep_live(a[2], a[3], a[4])
    elif a[1] == "render":  # render <이름> <출력 이름>
        render(a[2], a[3])
    else:
        prep()
