# code/voice_demo — 말로 듣는 풍경 (서버 + 데모 화면)

멈춰 선 사용자가 말로 부르면 사진 1장을 보고 풍경을 설명하고, 이어서 묻는 말에 답한다.
앱 연결은 [docs/앱_연동_가이드.md](../../docs/앱_연동_가이드.md), 실행은 아래 "실행".

## 파일

| 파일 | 줄 | 하는 일 |
|---|---|---|
| **`server.py`** | ~320 | FastAPI 서버. 음성 인식 → 요청 고르기 → 묘사/질문 답 → JSON. 앱이 붙는 곳 |
| `index.html` | ~250 | 브라우저 데모 화면 (녹음 · 말 끝 자동 감지 · 카메라 · DOCCI 예시 사진 150장 · 브라우저 음성으로 읽기 · 단계별 시간 막대) |
| `serve_qwen.sh` | 8 | Qwen3.5-9B vLLM 서버 (포트 8000, GPU 24 GB 설정) |
| `run_demo.sh` | 14 | 데모 서버 실행 (`uvicorn server:app --port 7860`), 환경 변수 설명 |
| `requirements.txt` | | 데모 서버 패키지 |
| `showcase.py` + `showcase_template.html` | ~140 | 합성 목소리(edge-tts SunHi · InJoon + 분홍 잡음)로 서버를 자동 시험해 시연 기록 페이지(html)와 `results/voice_demo/시연기록.json`을 만듦 |
| `make_demo_video.py` | ~240 | 실제 사용 기록(`results/voice_demo/live/<세션>`) → 사진 · 자막 · 음성이 들어간 시연 영상 (`데모1–3.mp4`) |

지시문은 `../scene_describe/prompts.py`의 `SPEECH_V5`를 가져다 쓴다 (`server.py`가 `sys.path`에 추가).

## server.py 동작 (위에서 아래 순서)

### 0. 시작할 때
- 환경 변수: `VLLM_URL`(Qwen 서버, 기본 `http://localhost:8000/v1`) · `VLM_MODEL`(`Qwen/Qwen3.5-9B`) · `WHISPER_MODEL` · `WHISPER_DEVICE`(`cuda`/`cpu`) · `SAMPLE_DIR`(예시 사진, 기본 `<저장소>/data/docci_urban/images`, 없어도 됨) · `LIVE_DIR`(기록 저장, 기본 `<저장소>/results/voice_demo/live`) · `ASR_THREADS`(CPU 인식 스레드) · `CORS_ORIGINS`(기본 `*`).
- Whisper를 불러오고 빈 소리로 한 번 돌려 둠 (첫 요청이 느린 것 방지).
- `SESS` = 세션별 상태 사전 `{img: 사진 jpeg, desc: {short, medium, long}, level: 지금 길이, history: [(말, 답)…]}`. 메모리에만 있음.

### 1. 말 → 글 `transcribe(audio)`
- faster-whisper, `language="ko"` 고정, `beam_size=5`, `vad_filter=True`(무음 잘라냄).
- `initial_prompt=ASR_HINT` — "풍경 묘사해줘. 앞에 뭐 있어? 더 자세히…"처럼 자주 쓰는 말을 미리 알려 줘 짧은 명령을 더 잘 알아듣게 함.
- 낱말별 시간 · 확신도도 돌려줌 (데모 화면에서 확신도 낮은 낱말을 빨강/주황으로 표시).

### 2. 요청 고르기 `classify(text, has_desc)`
1. 띄어쓰기를 지우고 **낱말 규칙**(정규식)을 순서대로 검사: stop → retake → shorter → more → describe. 걸리면 바로 결정 (`by: "rule"`, 0 ms).
2. 안 걸리면 `INTENT_PROMPT`로 **Qwen에 글만** 보내 7가지(describe · more · shorter · question · retake · stop · unknown) 중 JSON으로 고르게 함 (temperature 0, `by: "qwen"`, 약 0.7 s). 질문이면 질문 문장도 정리해 받음.
3. JSON이 깨지면: 앞 설명이 있으면 question, 없으면 describe.
4. 앞 설명이 없는데 more/shorter면 describe로 바꿈.

### 3. 묘사 `describe_stream()` — 짧게부터 바로 응답
- 지시문 `DESC_PROMPT` = `SPEECH_V5`에서 JSON 필드 순서만 **short → medium → long**으로 바꾼 것 (내용 규칙은 v5 그대로).
- Qwen을 **스트리밍**으로 부르고, 받은 글에서 `"short_description": "…"`이 완성되는 순간 `ready` 신호 → `handle()`이 그 짧은 묘사로 바로 응답 (첫 답 20 s → 약 2 s).
- 뒤에서 스레드가 계속 돌며 medium · long을 채움 (`done` 신호). 형식이 깨지면 1번 다시 묻고, 그래도 없으면 있는 것으로 채움.
- 사진은 `to_jpeg()`로 EXIF 회전 보정 + 긴 변 1280 px (Qwen 입력 한도 8192 토큰 안).

### 4. 한 번의 말 처리 `handle(sid, text, new_image, timing, want_image)`
| 요청 | 동작 |
|---|---|
| stop | 답 없음 (앱/화면이 읽던 것을 멈춤) |
| unknown | "잘 못 알아들었어요. 풍경 묘사해 줘, 또는 궁금한 것을 물어봐 주세요." |
| 사진 없음 | "사진이 없어요. 카메라를 켜거나 예시 사진을 골라 주세요." |
| describe · retake | 새 사진이 왔으면 교체 → `describe_stream` → 짧게 응답, level = short, 대화 기록 초기화 |
| more · shorter | level을 한 칸 이동해 **만들어 둔 묘사를 꺼냄** (Qwen 안 부름). 아직 생성 중이면 그 길이만 최대 60 s 기다림. 끝이면 "이게 가장 자세한(짧은) 설명이에요" |
| question | 같은 사진 + 지금 설명 + 최근 대화 4번 + `QA_CTX` 지시문 → 1–2문장 (시계 방향 · 미터, 모르면 "잘 안 보여요", 안전 판단 거절) |

- 모든 답은 `clean_ko()`로 한자 · 키릴 문자를 지움 (Qwen이 가끔 '金属製' 같은 한자를 섞음).
- 질문 · 묘사가 이어질 때 사진은 유지됨: 새 사진은 describe · retake이거나 아직 사진이 없을 때만 바꿈.

### 5. 기록 `save_turn()`
매 `/api/voice` 요청을 `LIVE_DIR/<세션 앞 8자>/NNN.{webm,jpg,json}`으로 저장 (녹음 · 사진 · 들은 말 · 요청 · 답 · 시간). 저장 실패해도 서버는 계속 돎. 이 기록으로 `make_demo_video.py`가 영상을 만든다.

### 6. API
`POST /api/voice` · `POST /api/text` · `POST /api/image` · `GET /api/samples` · `GET /api/sample/{name}` · `GET /api/health` · `GET /` (index.html). 요청 · 응답 형식은 [앱 연동 가이드](../../docs/앱_연동_가이드.md) 2절.

## 실행

```bash
pip install vllm && pip install -r requirements.txt
bash serve_qwen.sh &        # Qwen3.5-9B → :8000 (가중치 17.6 GB, GPU 24 GB 한 장)
bash run_demo.sh &          # 이 서버 → :7860
```
- 브라우저 `http://localhost:7860` (마이크는 localhost 또는 https에서만). 원격 GPU 서버면 `ssh -L 7860:localhost:7860 <서버>`.
- Whisper는 Qwen이 남긴 GPU 메모리(약 1.9 GB)에 8비트로 올림. 모자라면 `WHISPER_DEVICE=cpu bash run_demo.sh` (인식 약 7 s로 느려짐).
- Qwen 서버가 다른 컴퓨터면 `VLLM_URL=http://<주소>:8000/v1 bash run_demo.sh`.

## 데모 화면에서 보이는 것
- ① 들음: Whisper가 알아들은 말, 낱말마다 확신도 (빨강 < 50 %, 주황 < 80 %)
- ② 이해: 고른 요청과 규칙/Qwen 중 누가 골랐는지
- ③ 사진, ④ 답, 맨 아래 단계별 걸린 시간 막대
