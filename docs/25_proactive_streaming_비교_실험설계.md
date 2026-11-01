# 25. 목표 재정의 — Proactive Streaming Video Assistance: 우리 현황 vs 탑티어 공개 모델, 실험 설계 (2026-10-14)

**목표 (박상준, 10/14):** 최종 목적은 시각장애인 보행을 위한 **proactive streaming video assistance**. YOLO → 트리거 → VLM 호출 구조는 필수 아님. 방법은 2024–2027 탑티어 + 공개 코드/가중치 (docs/24 전수 확인 목록).

## 1. 지금까지 (1–7주차) 우리 시스템 — 실측
| 부분 | 내용 | 실측 (표본) |
|---|---|---|
| 인식 | YOLO11n-seg 10클래스 (주영) + ByteTrack | 189 검증 874장 mAP50 신호등 0.09→0.48 등 (7주차 보고) |
| 언제 | 태규 규칙 트리거 | 재라벨 test 3편(정답 12): P 14.9% · R 58.3% · 분당 FP 6.1 / train 20편(정답 44): R 20.5% (장애물 0/7, 신호 0/11) |
| 무엇 | 트리거 시 Qwen2.5-VL-7B (8장 1초 간격) → JSON 2칸 → 코드 → 한국어 문장 | 정답 시각 23개 기준 완전 정답 0.30 (움직임 코드 처리 재채점 0.57, 실제 실행 미확인) |
| 말하기 | Supertonic M1 (한국어) | 받아쓰기 CER 0.016 (55문장) |
| 지연 | A5000 | 경고 0.25 s · VLM 1.0 s · 설명 3.7 s |
| 분류상 위치 | ESTP-Bench 분류로 보면 **"Offline MLLM + 외부 트리거(호출 시점 결정)"** — 학습된 능동 모델이 아님 | |

## 2. 탑티어 공개 모델 — 논문 자체 보고 성능 (원문 표)
공통 벤치마크가 하나로 모이지 않음 → 각 논문이 보고한 표를 그대로 인용 (**자체 보고 · 설정 다름**).

**ESTP-Bench (NeurIPS'25, Ego4D 1인칭 능동 응답, ESTP-F1 Overall)** — EyeWO 원문 Table 2
| 모델 | 방식 | Overall |
|---|---|---|
| **VideoLLM-EyeWO** | 1인칭 능동 (침묵/응답/고해상도 요청) | **34.7** |
| MiniCPM-V (오프라인, **주기적 호출 polling**) | 우리처럼 일정 간격 호출 | 22.9 |
| Qwen2-VL (polling) | 〃 | 21.3 |
| MMDuet (EMNLP'25 Findings) | 능동 | 17.8 |
| VideoLLM-online (LIVE, thr 0.9) | Streaming EOS | 15.5 |
| Qwen2-VL (마지막에 한 번 응답) | 오프라인 | 13.3 |

**OVO-Bench Forward Active Responding 평균** — StreamBridge 원문 Table 10 · TimeChat-Online 원문
| 모델 | 값 |
|---|---|
| Gemini 1.5 Pro / GPT-4o | 57.2 / 53.4 |
| Oryx-1.5-7B + StreamBridge (NeurIPS'25) | 49.3 |
| Qwen2-VL-7B + StreamBridge / 단독 | 48.4 / 44.3 |
| TimeChat-Online-7B (ACM MM'25) | 36.8 |
| Dispider (CVPR'25) | 34.7 |

해석: ① 1인칭 능동 응답에서 **전용 학습 모델(EyeWO)이 주기 호출(polling) 방식보다 약 1.5배** ② StreamBridge 방식(작은 활성화 모델 + 기존 VLM)이 기존 VLM 단독보다 향상 — **우리 "트리거 + VLM" 구조와 같은 설계가 탑티어에서 검증됨**. 단 StreamBridge는 가중치 미공개.

## 3. 아이디어 · 구현 · 성능으로 본 후보 (우리 기준)
| 후보 | 아이디어가 우리와 가까운가 | 구현 상태 (공개) | 성능 근거 | 우리 GPU (A5000) |
|---|---|---|---|---|
| **VideoLLM-EyeWO** (NeurIPS'25) | 1인칭 능동 응답 — 목표와 직접 일치 | 코드(학습·추론) + 가중치(ModelScope) | ESTP 34.7 (1위) | LLaMA-3-8B → 가능 |
| **StreamBridge** (NeurIPS'25) | **우리 구조와 동일** (가벼운 활성화 모델 → 기존 VLM) | 코드 + 합성 데이터, **가중치 없음** → 활성화 모델 직접 학습 | OVO Forward 44.3 → 48.4 (+4.1) | 0.5B 활성화 + 우리 7B → 가능 |
| **TimeChat-Online** (ACM MM'25) / **QueryStream** (ICLR'26) | 우리 VLM과 같은 Qwen2.5-VL-7B 계열, 화면 변화 · 질의 관련성으로 능동 응답 | 코드 + 가중치 (33 GB) | OVO Forward 36.8 | 가능 |
| **ProAssist** (EMNLP'25 main) | 1인칭 작업 보조 능동 대화 | 코드 + 가중치(4.2 GB) + 데이터 | 자체 데이터셋 (WTaG · Ego4D · EgoExo) | 가능 |
| **MMDuet2** (ICLR'26) | RL로 응답/침묵 학습 | 코드 + 가중치 (Qwen2.5-VL-3B, 16 GB) | ProactiveVideoQA PAUC (자체) | 가능 (3B) |
| Dispider (CVPR'25) | 결정 모듈 분리 | 코드 + 가중치 39 GB | OVO Forward 34.7 | 확인 필요 |
| StreamMind (ICCV'25) | 인지 게이트 (README에 시각장애인 데모) | 코드만 (가중치 없음) | – | 학습 필요 |

## 4. 실험 설계

### 단계 1 — 제로샷 비교 (우리 영상, 학습 없음)
- **데이터:** 재라벨 23편 전체 (정답 56, 33분). 학습을 안 하므로 train/test 구분 없이 전부 평가 → 표본 최대화. 결과는 test 3편 따로도 보고.
- **질의(모든 팔 동일):** "I am a blind pedestrian. Alert me only when a vehicle/obstacle is approaching on my walking path, a traffic light changes, or there is a step." (영어 — 모델들 학습 언어)
- **팔:**
  | 팔 | 무엇 | 근거 |
  |---|---|---|
  | A0 | 우리 현재 (태규 트리거 + Qwen2.5-VL-7B) | 기준선 |
  | A1 | Qwen2.5-VL-7B **주기 호출(polling)** — 1초마다 "알릴 게 있으면 알림, 없으면 NO" | ESTP-Bench의 polling 기준선 (원문 방식) |
  | A2 | **VideoLLM-EyeWO** | 공식 코드 · 가중치 |
  | A3 | **TimeChat-Online-7B** (+ QueryStream 정책) | 공식 코드 · 가중치 |
  | A4 | **ProAssist** | 공식 코드 · 가중치 |
  | A5 | **MMDuet2** | 공식 코드 · 가중치 |
- **지표:** ① 시점 — 사건 TP/FN/FP, Precision/Recall, 분당 FP (7주차 정의 · 앞 1 s 뒤 2 s) ② **ESTP-F1** (NeurIPS'25 식, 내용 점수는 대상 클래스 일치) ③ 첫 응답 지연(정답 시작 → 첫 출력) ④ 실시간 배율(처리 fps / 입력 fps) · GPU 메모리
- **내용 언어:** 모델 출력(영어)에서 대상 · 방향을 뽑아 우리 한국어 템플릿 → TTS (말하기 부분은 지금 것 유지)

### 단계 2 — 적응 (단계 1 결과 보고 결정)
- 최고 팔이 **EyeWO류(end-to-end)**면: 공식 학습 코드로 우리 train 20편 + 보조 데이터(EgoBlind NeurIPS'25 D&B의 안전 경고 질문 등)로 미세조정 → test 3편.
- **StreamBridge 방식**(활성화 모델 + 우리 VLM)이면: 공식 코드로 0.5B 활성화 모델을 우리 train 20편(+보조 데이터)으로 학습 → 우리 Qwen2.5-VL-7B · TTS에 연결.
- 정답 44개로는 부족 → 보조 데이터 규모 · 라벨 형식은 단계 1 후 별도 산정.

## 5. 저장공간 · GPU 시간 (단계 1)
| 항목 | 크기 | GPU 시간 |
|---|---|---|
| 영상 23편 (서버에 이미 있음) | 0.75 GB | – |
| EyeWO: ModelScope 가중치 + LLaMA-3-8B | 약 20–25 GB (ModelScope 크기 미확인) | 미측정 |
| TimeChat-Online-7B | 33.2 GB (HF 저장소 전체) | 미측정 |
| ProAssist + Llama-3.1-8B | 4.2 + 약 16 GB | 미측정 |
| MMDuet2 | 16.3 GB | 미측정 |
| Qwen2.5-VL-7B (A1, 이미 있음/재다운) | 약 16 GB | 미측정 |
| **합계 디스크** | **약 110–120 GB** (서버 여유 약 230 GB) | |
| 추론 | 33분 영상 × 5팔 | **첫 영상(4.mp4, 40초)로 팔마다 실측 → 전체 시간 확정**. 대략 7–8B 모델이 1–2 fps 입력에서 실시간의 1–3배 걸린다고 보면 팔당 약 0.5–1.5시간, 5팔 약 3–8시간 (**추정 — 실측으로 대체**) |
| 환경 설치 | 팔마다 요구 버전 다름 (transformers 등) → 팔별 conda 환경 | 팔당 약 10–20분 (추정) |

## 6. 출처 (원문 표 위치)
- EyeWO ESTP-Bench Table 2: https://arxiv.org/abs/2510.14560 · 코드 https://github.com/SooLab/EyeWO
- StreamBridge OVO-Bench Table 10: https://arxiv.org/abs/2505.05467 · 코드 https://github.com/apple-aiml-research/ml-streambridge
- TimeChat-Online OVO-Bench 표: https://arxiv.org/abs/2504.17343 · https://huggingface.co/wyccccc/TimeChatOnline-7B
- ProAssist: https://arxiv.org/abs/2506.05904 · https://huggingface.co/594zyc/ProAssist-Model-L4096-I1
- MMDuet2: https://arxiv.org/abs/2512.06810 · https://huggingface.co/wangyueqian/MMDuet2
- QueryStream: https://proceedings.iclr.cc/paper_files/paper/2026/hash/0b17d256cf1fe1cc084922a8c6b565b7-Abstract-Conference.html
- 전체 목록 · Scholar 링크: docs/24
