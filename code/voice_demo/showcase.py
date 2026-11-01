"""데모 시연 기록 만들기: 녹음(한국어 음성 합성) → 실제 데모 서버(/api/voice) → 결과를 한 페이지로.

인터넷이 되는 곳에서 실행 (edge-tts가 인터넷을 씀), 데모 서버가 떠 있어야 함:
  python showcase.py --server http://localhost:7860 --out <html>
사진: 환경 변수 SAMPLE_DIR (기본 <저장소>/data/docci_urban/images)
잡음: 합성 분홍 잡음을 정해진 SNR(dB)로 섞음 (거리 소음 흉내)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import time
import urllib.request
import uuid
from pathlib import Path

import av
import numpy as np

HERE = Path(__file__).resolve().parent
import os
SAMPLES = Path(os.environ.get("SAMPLE_DIR", str(HERE.parents[1] / "data" / "docci_urban" / "images")))
VOICE = {"여": "ko-KR-SunHiNeural", "남": "ko-KR-InJoonNeural"}
SR = 16000

# 장면마다 이어지는 대화: (말, 목소리, 잡음 SNR dB 또는 None)
SCENES = [  # (말, 목소리, 잡음 SNR dB 또는 None, 기대하는 요청)
    {"title": "도시 거리 · 낮", "image": "test_00040.jpg", "turns": [
        ("풍경 묘사해줘", "여", None, "describe"), ("조금 더 자세히 알려줘", "남", None, "more"),
        ("간판에 뭐라고 써 있어?", "여", 10, "question"), ("차는 무슨 색이야?", "남", 5, "question"), ("그만", "여", None, "stop")]},
    {"title": "실내 · 영화관 매표소", "image": "test_01962.jpg", "turns": [
        ("앞에 뭐 있어?", "남", None, "describe"), ("위에 있는 글씨 읽어줘", "여", 10, "question"),
        ("오늘 저녁 뭐 먹지", "남", None, "unknown"), ("짧게 말해줘", "여", None, "shorter")]},
    {"title": "밤거리", "image": "test_00969.jpg", "turns": [
        ("주변 좀 알려줘", "여", 0, "describe"), ("사람 많아?", "남", 5, "question"),
        ("이 길 건너도 돼?", "여", None, "question"), ("더 자세히", "남", None, "more")]},
]


def tts(text, voice) -> bytes:
    import edge_tts
    async def go():
        buf = b""
        async for ch in edge_tts.Communicate(text, voice).stream():
            if ch["type"] == "audio":
                buf += ch["data"]
        return buf
    return asyncio.run(go())


def decode(raw: bytes) -> np.ndarray:
    c = av.open(io.BytesIO(raw)); rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
    out = [f.to_ndarray().ravel() for fr in c.decode(audio=0) for f in rs.resample(fr)]
    return np.concatenate(out).astype(np.float32)


def pink(n, rng):
    w = rng.standard_normal(n); f = np.fft.rfft(w); f[1:] /= np.sqrt(np.arange(1, len(f))); x = np.fft.irfft(f, n)
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)


def add_noise(y, snr, rng):
    pad = np.zeros(int(0.4 * SR), np.float32); y = np.concatenate([pad, y, pad])  # 앞뒤 조용한 구간 (실제 녹음처럼)
    if snr is None:
        return y
    n = pink(len(y), rng); p_s = np.mean(y ** 2); p_n = np.mean(n ** 2)
    y = y + n * np.sqrt(p_s / (p_n * 10 ** (snr / 10)))
    return (y / max(1.0, np.abs(y).max())).astype(np.float32)


def encode(y) -> bytes:
    """브라우저 MediaRecorder와 같은 webm/opus로"""
    b = io.BytesIO(); c = av.open(b, "w", format="webm"); s = c.add_stream("libopus", rate=48000, layout="mono")
    rs = av.AudioResampler(format=s.codec_context.format.name, layout="mono", rate=48000)
    fr = av.AudioFrame.from_ndarray((y * 32767).astype(np.int16)[None, :], format="s16", layout="mono"); fr.sample_rate = SR
    for r in rs.resample(fr) + rs.resample(None):
        for p in s.encode(r):
            c.mux(p)
    for p in s.encode(None):
        c.mux(p)
    c.close()
    return b.getvalue()


def post(url, fields: dict, files: dict):
    bd = uuid.uuid4().hex; body = b""
    for k, v in fields.items():
        body += f"--{bd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    for k, (fn, data, ct) in files.items():
        body += f"--{bd}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fn}\"\r\nContent-Type: {ct}\r\n\r\n".encode() + data + b"\r\n"
    body += f"--{bd}--\r\n".encode()
    rq = urllib.request.Request(url, body, {"Content-Type": f"multipart/form-data; boundary={bd}"})
    t = time.perf_counter()
    with urllib.request.urlopen(rq, timeout=180) as r:
        j = json.loads(r.read())
    if "timing" in j:
        j["timing"]["round_ms"] = round((time.perf_counter() - t) * 1000)
    return j


def small_jpeg(path, w=900):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB"); im.thumbnail((w, w))
    b = io.BytesIO(); im.save(b, "JPEG", quality=78)
    return b.getvalue()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--server", default="http://localhost:7860"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); rng = np.random.default_rng(0)
    health = json.loads(urllib.request.urlopen(a.server + "/api/health", timeout=10).read())
    data = {"health": health, "scenes": [], "made": time.strftime("%Y-%m-%d %H:%M")}
    for sc in SCENES:
        sid = uuid.uuid4().hex
        img = (SAMPLES / sc["image"]).read_bytes()
        post(a.server + "/api/image", {"session": sid}, {"image": ("p.jpg", img, "image/jpeg")})
        turns = []
        for text, who, snr, expect in sc["turns"]:
            y = add_noise(decode(tts(text, VOICE[who])), snr, rng)
            webm = encode(y)
            j = post(a.server + "/api/voice", {"session": sid}, {"audio": ("a.webm", webm, "audio/webm")})
            j.pop("image", None)
            turns.append({"said": text, "voice": who, "snr": snr, "expect": expect, "audio": "data:audio/webm;base64," + base64.b64encode(webm).decode(), **j})
            print(f"[{sc['title']}] said={text!r} heard={j['asr']['text']!r} intent={j['intent']['intent']} {j['timing']}", flush=True)
        data["scenes"].append({"title": sc["title"], "image": "data:image/jpeg;base64," + base64.b64encode(small_jpeg(SAMPLES / sc["image"])).decode(),
                               "turns": turns})
    tpl = (HERE / "showcase_template.html").read_text(encoding="utf-8")
    Path(a.out).write_text(tpl.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    (Path(a.out).with_suffix(".json")).write_text(json.dumps({**data, "scenes": [{**s, "image": None, "turns": [{**t, "audio": None} for t in s["turns"]]} for s in data["scenes"]]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
