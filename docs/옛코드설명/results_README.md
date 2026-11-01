# results — 실험 결과 (GitHub에 안 올림, 로컬 전용)

정리 2026-10-09. 최신 설정에 필요한 것과 결과표만 남기고, 실험 중간 산출물은 지움 (아래 "삭제 기록").

| 폴더 · 파일 | 무엇 | 만든 코드 | 쓰는 곳 |
|---|---|---|---|
| `warning_system/final_1009/<클립>/` | **최종 시연 3편** (c09 · c06 · c04) — A5000 실제 E2E, 최적 설정 | `code/gpu_server_setup/run_e2e.sh` | 발표 · 회의, `docs/17` |
| └ `demo.mp4` | 시연 영상: 왼쪽 원본 + 상자 + 자막, 오른쪽 단계별 패널(인식 FPS · 트리거 · VLM 입출력 · 문장 · TTS · 재생) + VLM 입력 이미지 | `--render` | |
| └ `log.jsonl` | 모든 단계 기록 (event · vlm_input · vlm_end · desc_text · tts_done · audio_start …) | | 지연 · 연결 확인 |
| └ `summary.json` · `timeline.json` · `dets.jsonl` · `args.json` | 요약(지연 · FPS · 호출 수) · 재생 시간표 · 프레임별 검출 · 실행 옵션 | | |
| └ `vlm_inputs/` | VLM에 실제로 넣은 이미지 (이벤트별 최대 8장, 빨간 박스) | `--dump-vlm-inputs` | |
| `warning_system/tts_cache/` | 문장별 합성 소리 캐시 (경고 32개 미리 합성분 포함). 지워도 다음 실행 때 다시 만듦 | 실행 시스템 | 실행 시스템 |
| `tracks/E0/<클립>.csv` | YOLO E0 + ByteTrack 결과 (오프라인, 15 fps) | `code/save_yolo_tracks.py` | 정답 시각 VLM 실험(`run_vlm_compare.py --events oracle`)의 빨간 박스 · 다음 G4 · G8 |
| `vlm/_eval/sm_F8.md` · `sm_F8_hybrid.md` · `sm_F8_events.csv` | 실험 A — VLM 5개 비교 채점표 (10/6) | `code/vlm_describe/vlm_eval.py` · `hybrid_eval.py` | docs/12 |
| `vlm/_eval/g1_e2e_score.md` · `g1_e2e_events.csv` | G1 — 10편 실제 E2E 채점 (10/8) | `code/warning_system/score_e2e.py` | docs/16 |
| `vlm/_eval/g2_prompt_ab.md` | G2 — 지시문 4판 비교 (10/9) | `code/vlm_describe/prompt_ab.py` | docs/16 |
| `vlm/_eval/g3_hybrid.md` · `g3_hybrid_events.csv` | G3 — 하이브리드 2칸 (10/9) | `code/gpu_server_setup/run_g3.sh` | docs/16 |
| `tts_compare/sentences.json` | 실험 C 평가 문장 55개 | `code/tts_compare/sentences.py` | |
| `tts_compare/<엔진>/*.wav` · `asr.json` | 엔진별 합성 소리 · 받아쓰기 결과 (sapi = Windows Heami) | `synth.py` · `asr_eval.py` | 듣기 페이지 |
| `tts_compare/summary.md` · `asr_run_1008.log` | 엔진 5개 요약 · 받아쓰기 로그 | | docs/15 |
| `tts_compare/listen.html` · `listen_verdicts.csv` | 받아쓰기 틀린 문장 듣기 · 판정 페이지 (이 폴더에서 열기) · 청취 판정 | `make_listen.py` | docs/15 §6 |
| `tts_compare/prompt_ko.wav` · `.txt` | 목소리 복제형 TTS 공통 참고 음성 | `make_prompt.py` | G6 |

## 삭제 기록 (결과는 문서에 남아 있음, 코드로 다시 만들 수 있음)

| 날짜 | 지운 것 | 무엇이었나 | 결과가 남아 있는 곳 |
|---|---|---|---|
| 10/8 | `depth/` · `vo/` · `geom/` · `events/v3_E0/` | v3 기하 트리거 재실행 중간 결과 (폐기된 방법, 6/10편) | docs/07, `v3_기하트리거/` |
| 10/8 | `warning_system/replay-b0_E0_pt_sapi/` · `logs_1006/` · `tracks/A5/` | 초기 시험 실행 · 10/6 서버 설치 로그 · A5 추적 1편 | docs/12 §6 |
| 10/9 | `warning_system/b0_mock1s_sapi/` · `warning_system/b0_mock1s_supertonicM1/` | VLM **흉내값**(1 s + 규칙 답)으로 돌린 실행 · 시연 (실제 수치 아님) | 작업기록 10/7 · 10/8 |
| 10/9 | `warning_system/e2e_a5000_yolo_b0_qwen7b_M1/` | 첫 실제 E2E (c09, 예전 설정) | 작업기록 10/8 §6 |
| 10/9 | `warning_system/g1_e2e_10clips/` (영상 10편 포함) | G1 10편 실제 E2E (예전 설정) | `vlm/_eval/g1_e2e_*`, docs/16 |
| 10/9 | `vlm/p0_*_F8_draw_oracle/` (5개) · `vlm/pt_oracle/` | 실험 A 모델별 VLM 원출력 | `vlm/_eval/sm_F8*`, docs/12 |
| 10/9 | `vlm/g2_prompt_ab/` · `vlm/g3_*` (6개) | G2 · G3 원출력 | `vlm/_eval/g2_prompt_ab.md` · `g3_hybrid*`, docs/16 |
| 10/9 | `events/b0_E0/` · `motion/` | 오프라인 B0 이벤트 · 배경 움직임 (실행 시스템은 실시간 계산) | 다시 만들기: `code/camera_motion.py` → `code/trigger_b0_rule.py` |

10/8 · 10/9 실행 결과 전체는 서버 storage `/home/ubuntu/runyourai/vlmcall/backup_1008/results.tar`에도 있음 (서버 반납 전까지).
