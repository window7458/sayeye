# code/scene_describe — 풍경 묘사 지시문 · 시험 · 채점

말로 듣는 풍경의 **묘사 품질**을 공개 데이터로 재는 코드. 서버(`../voice_demo/server.py`)는 여기 `prompts.py`의 `SPEECH_V5`를 쓴다.
(10/29에는 Scene2Audio 소리 생성 재구현 폴더였고, 10/31 소리 생성을 그만두면서 묘사 부분만 남기고 이름을 바꿨다.)

| 파일 | 하는 일 |
|---|---|
| `prompts.py` | 지시문. `SPEECH`(v1) · `SPEECH_V2`–`SPEECH_V5` 묘사, `LENGTH` 길이, `QA` EgoBlind 질문 답, `JUDGE_SYSTEM`/`JUDGE_USER` EgoBlind 공식 채점 (판정 모델만 GPT-4o-mini → Qwen) |
| `vlm.py` | `VLM(base_url, model).chat(messages)` — vLLM OpenAI 호환 서버 호출 (생각 모드 끔, temperature 0.7 · top_p 0.8 · top_k 20 = Qwen 권장값). `img_msg(path, text)` — 사진을 긴 변 1280 px로 줄여 base64로 넣은 메시지 |
| `desc_only.py` | 사진 폴더 → 묘사 `results.jsonl`. v3–v5는 짧게/보통/자세히 JSON을 받아 나눔, 형식이 깨지면 최대 3번 다시 물음, v5는 한자 · 키릴 제거. 4개 동시 요청 |
| `evaluate.py` | `desc`: DOCCI 사람 묘사(영어)에서 물체 목록을 뽑아 우리 묘사에 있는지(찾은 비율) · 우리에게만 있는 물체(지어낸 후보) · 규칙(시계 방향 사용 · 금지 표현 · 문장 수). `qa`: EgoBlind 질문을 한국어로 옮겨 사진과 함께 묻고 공식 채점 |

## 지시문 판 (자세한 결과는 [README 10/31](../../README.md#1031--말로-듣는-풍경-1차-완료))

| 판 | 내용 |
|---|---|
| v1 `SPEECH` | 첫 한국어 지시 (개요 → 시계 방향 → 가까운 것부터 …, docs/9주차-2_풍경묘사_방법_조사.md §4) |
| v2 | 소리 대신 눈으로만 알 수 있는 것 · 숫자 거리 → 물체는 많이 말하지만 숫자 · 장소 이름을 지어냄 |
| v3 | SceneScout(CHI 2026, arXiv 2504.09227) 부록 A.4 원문 + GuideDog(ACL 2026, arXiv 2503.12844) 시계 방향(왼쪽 끝 10시 · 가운데 12시 · 오른쪽 끝 2시) + 3단계 길이 JSON |
| v4 | v3 + 큰 물체 빠짐없이 · 꾸밈말 금지 |
| **v5** | v4 + 한글만 (서버가 쓰는 최종판) |

## 실행 (Qwen 서버가 떠 있을 때: `../voice_demo/serve_qwen.sh`)

```bash
python desc_only.py --prompt v5 --images ../../data/docci_urban/images --out ../../results/scene_describe/docci150_v5 [--limit 5]
python evaluate.py desc --run ../../results/scene_describe/docci150_v5 --meta ../../data/docci_urban/meta.json
python evaluate.py qa --csv ../../data/egoblind/scene_qa_train_frames.csv --frames ../../data/egoblind/frames --out ../../results/scene_describe/egoblind_qa
# Qwen 서버 주소가 다르면 --base-url http://<주소>:8000/v1, 서버 없이 흐름만 보려면 evaluate.py ... --dry-run
```

결과: `../../results/scene_describe/docci150_v{2,3,4,5}/` (`results.jsonl` 묘사, `eval_desc_summary.json` 점수), `egoblind_qa/` (`eval_qa_summary.json`).

데이터 (저장소에 없음, `data/`에 받기): `data/docci_urban` = DOCCI(Google, 사진 + 사람이 쓴 자세한 묘사) 중 도시 실외 75 + 실내 75장과 `meta.json`(`image_file` · `scene` · `description`), `data/egoblind` = EgoBlind(NeurIPS'25 D&B) train 장면 질문 222개(`scene_qa_train_frames.csv`) + 질문 시점 사진(`frames/`).
