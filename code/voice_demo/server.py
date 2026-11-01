"""말로 부르는 풍경 묘사 데모 서버.

흐름: 말(마이크) → 음성 인식(faster-whisper) → 요청 구분(Qwen, 글만) → 사진 + Qwen 묘사/답(v5 지시문) → 브라우저가 읽어 줌
- 묘사는 SceneScout 형식으로 짧게/보통/자세히를 한 번에 만들어 두고, "자세히" 같은 요청은 다시 계산하지 않고 바로 읽음
- 이어 묻기는 같은 사진 + 앞 묘사 + 대화 기록으로 답함
실행: run_demo.sh (GPU 노드, vLLM Qwen 서버와 같은 노드)
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from openai import OpenAI
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scene_describe"))
import prompts as P  # noqa: E402  (SPEECH_V5 = 논문 설정 + 큰 물체 빠짐없이 + 꾸밈말·한자 금지)

VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
MODEL = os.environ.get("VLM_MODEL", "Qwen/Qwen3.5-9B")
WHISPER = os.environ.get("WHISPER_MODEL", "mobiuslabsgmbh/faster-whisper-large-v3-turbo")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
REPO = HERE.parents[1]  # 저장소 맨 위
# 예시 사진 폴더 (데모 화면의 "예시 사진" 목록). 없으면 목록만 비고 나머지는 그대로 동작
SAMPLES = Path(os.environ.get("SAMPLE_DIR", str(REPO / "data" / "docci_urban" / "images")))
MAX_SIDE = 1280

app = FastAPI()
# 앱(다른 주소의 웹앱 · 앱 안 웹뷰)에서도 부를 수 있게 허용. 막으려면 CORS_ORIGINS="https://우리앱주소"
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])
llm = OpenAI(base_url=VLLM_URL, api_key="local")
SESS: dict[str, dict] = {}

# ---------- 음성 인식 ----------
from faster_whisper import WhisperModel  # noqa: E402

t0 = time.time()
asr = WhisperModel(WHISPER, device=WHISPER_DEVICE, compute_type="int8" if WHISPER_DEVICE == "cpu" else "int8_float16",
                   cpu_threads=int(os.environ.get("ASR_THREADS", str(min(8, os.cpu_count() or 4)))))
print(f"whisper loaded {WHISPER} on {WHISPER_DEVICE} in {time.time() - t0:.1f}s", flush=True)
import numpy as _np  # noqa: E402
list(asr.transcribe(_np.zeros(16000, _np.float32), language="ko")[0])  # 첫 인식이 느린 것을 미리 풀어 둠
# 자주 쓰는 말을 미리 알려 주면 짧은 명령을 더 잘 알아들음 (Whisper initial_prompt)
ASR_HINT = "풍경 묘사해줘. 앞에 뭐 있어? 더 자세히 알려줘. 짧게 말해줘. 간판에 뭐라고 써 있어? 왼쪽, 오른쪽, 사진 다시 찍어줘."


def transcribe(audio: bytes):
    segs, info = asr.transcribe(io.BytesIO(audio), language="ko", beam_size=5, vad_filter=True,
                                word_timestamps=True, initial_prompt=ASR_HINT, condition_on_previous_text=False)
    segs = list(segs)
    words = [{"w": w.word, "s": round(w.start, 2), "e": round(w.end, 2), "p": round(w.probability, 3)}
             for s in segs for w in (s.words or [])]
    text = "".join(s.text for s in segs).strip()
    return {"text": text, "words": words, "duration": round(info.duration, 2),
            "speech": round(sum(s.end - s.start for s in segs), 2),
            "no_speech": round(max((s.no_speech_prob for s in segs), default=1.0), 3),
            "logprob": round(sum(s.avg_logprob for s in segs) / len(segs), 3) if segs else None}


# ---------- Qwen ----------
def chat(messages, max_tokens=400, temperature=0.7):
    r = llm.chat.completions.create(model=MODEL, messages=messages, max_tokens=max_tokens, temperature=temperature,
                                    top_p=0.8, extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}})
    return r.choices[0].message.content.strip()


def img_part(jpeg: bytes):
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}


def clean_ko(t: str) -> str:
    t = re.sub(r"[一-鿿㐀-䶿]+(的)?|[\u0400-\u04ff]+", "", t or "")
    return re.sub(r"[ \t]{2,}", " ", t).strip()


def to_jpeg(raw: bytes) -> bytes:
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    b = io.BytesIO(); im.save(b, "JPEG", quality=90)
    return b.getvalue()


INTENT_PROMPT = """너는 앞이 보이지 않는 사용자의 말을 듣고 어떤 요청인지 고르는 분류기야.
가능한 요청:
- describe: 지금 앞의 풍경·주변·장면을 설명해 달라 (예: "풍경 묘사해줘", "앞에 뭐 있어?", "여기 어때?", "주변 알려줘")
- more: 방금 설명을 더 자세히 / 조금 더 (예: "더 자세히", "조금 더 알려줘", "자세히 말해줘")
- shorter: 더 짧게 / 간단히 (예: "짧게 말해줘", "요약해줘")
- question: 사진 속 특정한 것에 대한 질문 (예: "간판에 뭐라고 써 있어?", "왼쪽에 의자 있어?", "사람 많아?", "무슨 색이야?")
- retake: 사진을 새로 찍어서 다시 (예: "다시 찍어줘", "새로 봐줘")
- stop: 그만 / 멈춰 / 됐어
- unknown: 위에 해당하지 않음, 또는 말이 비었거나 알아들을 수 없음
대화에 앞선 설명이 없으면 more/shorter 대신 describe를 골라.
JSON만 답해: {{"intent": "...", "question": "question일 때 사용자의 질문을 한 문장으로, 아니면 빈 문자열"}}
앞선 설명이 있음: {has_desc}
사용자의 말: "{text}" """

QA_CTX = """너는 앞이 보이지 않는 사람의 눈이 되어, 지금 이 사진을 보고 질문에 답하는 도우미야.
한국어 1–2문장으로 질문에만 답해. 한글만 쓰고 한자는 쓰지 마.
위치는 사진 가장 왼쪽 = 10시, 가운데 = 12시, 가장 오른쪽 = 2시로 말하고, 거리는 미터로 말해.
사진으로 알 수 없으면 "잘 안 보여요"라고 말하고 지어내지 마. 꾸밈말은 쓰지 마.
길을 건너도 되는지 같은 안전 판단은 "안전 판단은 하지 않아요"라고 답해.
앞에서 한 설명: {desc}
앞선 대화:
{history}
질문: {question}"""


def classify(text: str, has_desc: bool):
    t = text.replace(" ", "")
    if not t:
        return {"intent": "unknown", "question": "", "by": "rule"}
    rules = [("stop", r"^(그만|멈춰|됐어|정지)"), ("retake", r"다시찍|새로찍|사진다시"),
             ("shorter", r"짧게|간단히|요약"), ("more", r"자세히|자세하게|상세|더알려|조금더|더말해"),
             ("describe", r"풍경|묘사|주변|둘러|앞에뭐|여기어때|여기어디|뭐가보여|뭐보여")]
    for name, pat in rules:  # 뻔한 말은 규칙으로 바로 (빠르고 항상 같음)
        if re.search(pat, t):
            return {"intent": name if has_desc or name in ("stop", "retake", "describe") else "describe", "question": "", "by": "rule"}
    raw = chat([{"role": "user", "content": INTENT_PROMPT.format(text=text, has_desc="예" if has_desc else "아니오")}], 80, 0.0)
    try:
        j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        if j.get("intent") not in {"describe", "more", "shorter", "question", "retake", "stop", "unknown"}:
            raise ValueError
    except Exception:
        j = {"intent": "question" if has_desc else "describe", "question": text}
    if j["intent"] in ("more", "shorter") and not has_desc:
        j["intent"] = "describe"
    j["by"] = "qwen"
    return j


# 데모만: SceneScout JSON 순서를 짧게 → 보통 → 자세히로 바꿔, 짧은 말이 나오는 즉시 읽기 시작 (내용 규칙은 v5 그대로)
DESC_PROMPT = P.SPEECH_V5.format(length="").replace(
    '''"long_description": <longer description: super detailed>,
"medium_description": <medium description: very concise but includes all the important information>,
"short_description": <short description: includes only the main information in one sentence>''',
    '''"short_description": <short description: includes only the main information in one sentence>,
"medium_description": <medium description: very concise but includes all the important information>,
"long_description": <longer description: super detailed>''')
assert DESC_PROMPT != P.SPEECH_V5.format(length="")
FIELD = r'"{}"\s*:\s*"((?:[^"\\]|\\.)*)"'


def _field(buf, name):
    m = re.search(FIELD.format(name), buf, re.S)
    if not m:
        return None
    try:
        return clean_ko(json.loads('"' + m.group(1) + '"'))
    except Exception:
        return clean_ko(m.group(1))


def describe_stream(jpeg: bytes, desc: dict, ready: threading.Event, done: threading.Event):
    """뒤에서 돌며 desc를 채움. 짧은 묘사가 완성되면 ready, 셋 다 끝나면 done"""
    try:
        for _ in range(2):
            buf = ""
            st = llm.chat.completions.create(model=MODEL, max_tokens=1500, temperature=0.7, top_p=0.8, stream=True,
                                             messages=[{"role": "user", "content": [img_part(jpeg), {"type": "text", "text": DESC_PROMPT}]}],
                                             extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}})
            for ch in st:
                buf += ch.choices[0].delta.content or ""
                for k, name in (("short", "short_description"), ("medium", "medium_description"), ("long", "long_description")):
                    if k not in desc:
                        v = _field(buf, name)
                        if v:
                            desc[k] = v
                            if k == "short":
                                desc["short_ms"] = round((time.perf_counter() - desc["t0"]) * 1000); ready.set()
            if "short" in desc:
                break
        for k in ("short", "medium", "long"):  # 형식이 깨진 경우: 있는 것으로 채움
            desc.setdefault(k, desc.get("long") or desc.get("medium") or desc.get("short") or clean_ko(buf))
    finally:
        ready.set(); done.set()


LEVELS = ["short", "medium", "long"]
LEVEL_KO = {"short": "짧게", "medium": "보통", "long": "자세히"}


# ---------- 한 번의 말 처리 ----------
def handle(sid: str, text: str, new_image: bytes | None, timing: dict, want_image: bool = True):
    s = SESS.setdefault(sid, {"img": None, "desc": None, "level": "short", "history": []})
    t = time.perf_counter()
    intent = classify(text, s["desc"] is not None)
    timing["intent_ms"] = round((time.perf_counter() - t) * 1000)
    it, out = intent["intent"], {"intent": intent}
    if new_image is not None and (it in ("describe", "retake") or s["img"] is None):
        s["img"], s["desc"] = new_image, None  # 새 풍경 요청이면 방금 찍은 사진으로 (이어 묻기는 같은 사진 유지)
    t = time.perf_counter()
    if it == "stop":
        answer = ""
    elif it == "unknown":
        answer = "잘 못 알아들었어요. 풍경 묘사해 줘, 또는 궁금한 것을 물어봐 주세요."
    elif s["img"] is None:
        answer = "사진이 없어요. 카메라를 켜거나 예시 사진을 골라 주세요."
    elif it in ("describe", "retake") or s["desc"] is None:
        desc, ready, done = {"t0": time.perf_counter()}, threading.Event(), threading.Event()
        threading.Thread(target=describe_stream, args=(s["img"], desc, ready, done), daemon=True).start()
        ready.wait(60)
        s["desc"], s["done"], s["level"], s["history"] = desc, done, "short", []
        answer = desc["short"]
        out["level"] = "short"
    elif it in ("more", "shorter"):
        i = LEVELS.index(s["level"]) + (1 if it == "more" else -1)
        if i > 2:
            answer = "이게 가장 자세한 설명이에요. 궁금한 게 있으면 물어봐 주세요."
        elif i < 0:
            answer = "이게 가장 짧은 설명이에요. " + s["desc"]["short"]
        else:
            end = time.time() + 60  # 그 길이가 아직 만들어지는 중이면 그것만 기다림
            while LEVELS[i] not in s["desc"] and not (s.get("done") and s["done"].is_set()) and time.time() < end:
                time.sleep(0.1)
            s["level"] = LEVELS[i]; answer = s["desc"].get(s["level"]) or s["desc"]["short"]
        out["level"] = s["level"]
    else:  # question
        q = intent.get("question") or text
        hist = "\n".join(f"사용자: {u}\n도우미: {a}" for u, a in s["history"][-4:]) or "(없음)"
        answer = clean_ko(chat([{"role": "user", "content": [img_part(s["img"]), {"type": "text", "text": QA_CTX.format(
            desc=s["desc"][s["level"]], history=hist, question=q)}]}], 200))
    timing["vlm_ms"] = round((time.perf_counter() - t) * 1000)
    if answer and it != "stop":
        s["history"].append((text, answer))
    out.update(answer=answer, levels=LEVEL_KO, has_image=s["img"] is not None,
               image=("data:image/jpeg;base64," + base64.b64encode(s["img"]).decode()) if s["img"] and want_image else None)
    return out


# 실제 사용 기록 (영상·평가용): 녹음, 사진, 들은 말, 요청, 답, 시간
LIVE = Path(os.environ.get("LIVE_DIR", str(REPO / "results" / "voice_demo" / "live")))


def save_turn(sid, audio, asr_out, out, timing):
    try:
        d = LIVE / sid[:8]; d.mkdir(parents=True, exist_ok=True)
        n = len(list(d.glob("*.json")))
        (d / f"{n:03d}.webm").write_bytes(audio)
        img = SESS.get(sid, {}).get("img")
        if img:
            (d / f"{n:03d}.jpg").write_bytes(img)
        rec = {"t": time.strftime("%H:%M:%S"), "asr": asr_out, "intent": out["intent"], "answer": out.get("answer"),
               "level": out.get("level"), "timing": timing}
        (d / f"{n:03d}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:  # 저장 실패가 데모를 멈추지 않게
        print("save_turn failed", e, flush=True)


@app.post("/api/voice")
async def voice(session: str = Form(...), audio: UploadFile = File(...), image: UploadFile | None = File(None),
                want_image: bool = Form(True)):  # 앱은 want_image=false 권장 (답마다 사진 base64를 다시 받지 않음)
    T = time.perf_counter(); timing = {}
    raw = await audio.read()
    t = time.perf_counter(); asr_out = transcribe(raw); timing["asr_ms"] = round((time.perf_counter() - t) * 1000)
    img = to_jpeg(await image.read()) if image is not None else None
    out = handle(session, asr_out["text"], img, timing, want_image)
    timing["total_ms"] = round((time.perf_counter() - T) * 1000)
    print(json.dumps({"sid": session[:6], "text": asr_out["text"], "intent": out["intent"], **timing}, ensure_ascii=False), flush=True)
    save_turn(session, raw, asr_out, out, timing)
    return JSONResponse({"asr": asr_out, **out, "timing": timing})


@app.post("/api/text")
async def text_in(session: str = Form(...), text: str = Form(...), image: UploadFile | None = File(None),
                  want_image: bool = Form(True)):
    T = time.perf_counter(); timing = {"asr_ms": 0}
    img = to_jpeg(await image.read()) if image is not None else None
    out = handle(session, text, img, timing, want_image)
    timing["total_ms"] = round((time.perf_counter() - T) * 1000)
    return JSONResponse({"asr": {"text": text, "words": [], "typed": True}, **out, "timing": timing})


@app.post("/api/image")
async def set_image(session: str = Form(...), image: UploadFile = File(...)):
    s = SESS.setdefault(session, {"img": None, "desc": None, "level": "short", "history": []})
    s["img"], s["desc"], s["history"] = to_jpeg(await image.read()), None, []
    return {"ok": True}


@app.get("/api/samples")
def samples():
    if not SAMPLES.is_dir():
        return []
    meta = {}
    mp = SAMPLES.parent / "meta.json"
    if mp.exists():
        meta = {m["image_file"]: m.get("scene") for m in json.load(open(mp, encoding="utf-8"))}
    names = sorted(p.name for p in SAMPLES.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return [{"name": n, "scene": meta.get(n)} for n in names]


@app.get("/api/sample/{name}")
def sample(name: str, w: int = 1280):
    p = (SAMPLES / name).resolve()
    if p.parent != SAMPLES.resolve() or not p.exists():
        return Response(status_code=404)
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB"); im.thumbnail((w, w))
    b = io.BytesIO(); im.save(b, "JPEG", quality=85)
    return Response(b.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/health")
def health():
    try:
        llm.models.list(); ok = True
    except Exception:
        ok = False
    return {"vlm": ok, "whisper": WHISPER, "device": WHISPER_DEVICE}


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")
