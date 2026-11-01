# 26. ProAssist (EMNLP'25) — MLLM 원리 코드 분석 (2026-10-23)

출처: https://github.com/pro-assist/ProAssist (main, 얕은 클론 10/23) · 공개 가중치 `594zyc/ProAssist-Model-L4096-I1` 의 `config.json` / `adapter_config.json` (HF, 10/23 확인) · 논문 arXiv 2506.05904

## 0. 한 줄 요약
**"말할까 / 말까"를 따로 판단하는 트리거가 없다.** 매 프레임 끝에서 LLM이 다음 토큰으로 `<|eot_id|>`(= 침묵)를 낼지 `<|start_header_id|>`(= assistant 발화 시작)를 낼지를 고르고, 이것이 곧 트리거다. 말하기로 하면 그대로 이어서 문장을 생성한다. 영상·대화 전체가 하나의 Llama-3 채팅 시퀀스로 KV 캐시에 쌓인다 (VideoLLM-online 계열 구조).

## 1. 구성 (공개 I1 모델 실제 설정)
| 부분 | 무엇 | 학습 여부 | 코드 |
|---|---|---|---|
| 비전 인코더 | `google/siglip-so400m-patch14-384` (출력 1152차원) | 고정 (`requires_grad_(False)`), 학습 땐 특징 미리 추출 | `model/vision.py`, `modeling_proact.py:155-175` |
| 프레임당 토큰 | I1 = SigLIP **pooler(CLS) 1개**. I5 = 1 + 2×2 패치, I10 = 1 + 3×3 패치 (끝에서 2번째 층 패치를 adaptive avg pool) | – | `vision.py:31-71`, `configuration_proact.py:81-86` |
| 프로젝터 | Linear(1152→4096) → GELU → Linear(4096→4096) | 전부 학습 (`modules_to_save`) | `modeling_proact.py:127-133` |
| LLM | Llama-3.1-8B-Instruct | LoRA r 128 · α 256, q/k/v/o/gate/up/down + lm_head | HF adapter_config |
| 말하기 판단 | 별도 헤드 없음 (`use_binary_decision_head=False`) → **LM 헤드의 `<|eot_id|>` 확률** | LoRA로 같이 학습 | `modeling_proact.py:370-374` |
| 문맥 | 최대 4,096 토큰, 넘으면 `drop_all` (공개 설정) | – | `stream_inference.py:444-508` |
| 학습 | lr 2e-4, 4 epoch, 침묵 프레임 샘플링 0.1 | | HF config `training_args` |

## 2. 입력 시퀀스 — 영상이 채팅이 된다
`tokenization_proact.py`의 `LLaMA3MultimodalChat`: 역할이 `frames`인 턴은 프레임 수만큼 `<image>` 자리표시 토큰이 되고, 나머지 턴은 Llama-3 채팅 형식이 된다.

```python
# tokenization_proact.py:223-226, 312-315
def add_img_tokens(self, num_imgs: int) -> str:
    img_tokens = self.img_token * self.num_tokens_per_img
    return f"{self.sep_token}".join([img_tokens] * num_imgs)

def add_message(self, message: dict) -> str:
    if message["role"] == "frames":
        return self.add_img_tokens(message["end"] - message["start"])
    return self.add_header(message) + message["content"].strip() + self.eot
```
공개 모델은 `img_sep_token=""`(NOSEP)이라 프레임 사이에 구분 토큰이 없다. 예 (I1, 프레임 3장 → 발화 → 1장 → 발화):
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n…<|eot_id|>
<image><image><image><|start_header_id|>assistant<|end_header_id|>\n\n Now cut the tomato.<|eot_id|>
<image><|start_header_id|>assistant<|end_header_id|>\n\n …<|eot_id|> …
```
`<image>` 자리의 임베딩은 SigLIP 특징을 프로젝터에 통과시킨 벡터로 바꿔 넣는다.
```python
# modeling_proact.py:189-195 (joint_embed)
image_embeds = self.mm_feature_proj(image_embeds.to(self.dtype))
clamped_input_ids = input_ids.clamp(max=self.vocab_size - 1)
inputs_embeds = self.get_input_embeddings()(clamped_input_ids)
inputs_embeds[input_ids == self.config.img_token_id] = image_embeds
```

## 3. 학습 — "언제 말할지"를 다음 토큰 예측으로 만든다
정답(label)을 붙이는 위치는 두 종류다 (`get_learn_ranges`, `tokenization_proact.py:254-293`).
1. **assistant 턴 전체**: 헤더 `<|start_header_id|>`부터 문장, `<|eot_id|>`까지.
2. **프레임 사이 위치**: 한 `frames` 턴 안에서 k번째 프레임의 마지막 토큰 다음 자리 (k < 마지막 프레임).

```python
# tokenization_proact.py:181-198 (get_learn_ranges_for_img_tokens)
len_img_tokens_with_sep = len(num_tokens_per_img * img_token + img_sep_token)
learn_range_start_idxs = torch.arange(
    len_img_tokens_with_sep, len_img_tokens_with_sep * num_frames, len_img_tokens_with_sep,
) - len(img_sep_token)
...
if sampling_rate < 1.0 and num_frames > 1:          # 침묵 프레임이 압도적으로 많아서
    num_learn_frames = max(int(sampling_rate * (num_frames - 1)), 1)
    indexes = torch.randperm(num_frames - 1)[:num_learn_frames]
```
collator가 한 칸 밀어(shift) label을 넣는다. NOSEP에서는 프레임 사이 label이 다음 `<image>`가 되는데, 이를 **`<|eot_id|>`로 바꾼다** = "여기서는 침묵".
```python
# data/data_collator.py:66, 70-73
labels[start - 1 : stop - 1] = input_ids[start:stop]
...
if self.tokenizer.img_sep_token_id is None:
    batch_labels[batch_labels == self.tokenizer.img_token_id] = self.tokenizer.eos_token_id
```
결과적으로 **각 프레임의 마지막 토큰 위치**에서:
| 그 다음에 오는 것 | label | 의미 |
|---|---|---|
| 다음 프레임 | `<|eot_id|>` (128009) | 침묵 |
| assistant 턴 | `<|start_header_id|>` (128006) | 말하기 시작 |
| user/system 턴 | 학습 안 함 | – |

손실은 일반 교차 엔트로피 하나뿐이다 (`modeling_proact.py:393-398`, `w2t_logit_weight=1.0`). 침묵 프레임은 10%만 학습에 넣어(`neg_frame_sampling_rate 0.1`) 불균형을 맞춘다.
(선택지로 `binary_decision_head`(은닉 상태 → 시그모이드, BCE)도 코드에 있지만 공개 모델은 쓰지 않는다.)

## 4. 추론 — 프레임 하나 = 한 스텝
`StreamInferenceRunner.run_inference_on_video` (`stream_inference.py:273-385`):
1. 새 프레임의 `<image>` 토큰(+ 그 사이 들어온 user/system 메시지)만 만든다 (`get_input_sequence`).
2. `joint_embed` → `fast_greedy_generate(input_embeds, past_key_values)`: 이전 KV 캐시 위에 이어서 forward.
3. 첫 토큰에서 침묵 확률로 결정한다:
```python
# modeling_proact.py:242-278 (fast_greedy_generate, 요약)
if i == 0:
    not_talk_prob = outputs.w2t_probs[0, -1]          # = softmax(logits)[<|eot_id|>]
    if isinstance(not_talk_threshold, str) and self.last_not_talk_prob is not None:
        diff = self.last_not_talk_prob - not_talk_prob  # "diff0.x": 직전 프레임보다 침묵 확률이 x 이상 떨어지면 말함
        not_talk_threshold = 1.0 if diff > float(not_talk_threshold[4:]) else 0.5
    if not_talk_threshold > 0:
        v = 1e4 if not_talk_prob > not_talk_threshold else -1e4
        outputs.logits[:, -1, not_talk_id] = v        # 임계값으로 침묵/발화를 강제
new_token_id = outputs.logits[:, -1:].argmax(dim=-1)
if new_token_id == self.config.eos_token_id or (i == 0 and new_token_id == not_talk_id):
    break                                             # 침묵이면 토큰 1개로 끝
inputs_embeds = self.get_input_embeddings()(new_token_id)
```
- P(침묵) > 임계값(평가 설정 예: 0.5) → `<|eot_id|>` 1토큰으로 끝 = 아무 말 안 함.
- 아니면 `<|eot_id|>`를 금지하고 greedy로 이어 생성 → `<|start_header_id|>assistant<|end_header_id|>\n\n 문장 <|eot_id|>` = 발화.
- 생성된 문장은 KV 캐시에 남아 **다음 프레임 판단의 문맥**이 된다 (같은 말 반복 억제 · 진행 상황 추적).
4. 문맥 관리 (`manage_kv_cache`): 캐시 길이 ≥ `eval_max_seq_len − 128`이면
   - `DROP_ALL`(공개 설정): 캐시 전부 버리고 새로 시작
   - `DROP_MIDDLE`: 첫 user 입력까지 + 최근 512 토큰만 유지
   - `SUMMARIZE_AND_DROP`: "Please summarize the progress."로 요약 생성 → 시스템 프롬프트 + 요약 + 작업 지식을 새 system 턴으로 넣고 재시작 (학습 데이터 `dialog-klg-sum`, `summary_*`가 이 동작용)

## 5. 학습 데이터 (공개 I1 `train_datasets`)
Ego4D 내레이션 · Something-Something v2 · LLaVA 캡션 · EgoObjects 검출 (보조) + 6개 1인칭 작업 데이터(Ego4D · HoloAssist · EPIC-KITCHENS · EgoExoLearn · WTaG · Assembly101)에 **LLM으로 생성한 보조 대화**(`dialog-klg-sum`)와 요약. 전처리 데이터 152 GB. 모두 **요리·조립 등 손 작업 안내 영어 대화**이고 보행·위험 경고는 없다.

## 6. 우리 과제에 대입하면
| 항목 | ProAssist | 우리 (보행 알림) | 비고 |
|---|---|---|---|
| 언제 말할지 | LLM 다음 토큰 P(`<|eot_id|>`) | 규칙/히트박스 트리거 | ProAssist는 트리거를 LLM 안에서 학습 |
| 무엇을 말할지 | 같은 LLM이 이어서 생성 | Qwen2.5-VL → JSON → 템플릿 | |
| 프레임 정보 | I1: 프레임당 토큰 1개 (CLS) | YOLO 박스 · 거리 · 방향 | 1토큰으로는 방향·위치가 거의 사라짐 → 최소 I10 필요할 가능성 |
| 언어 | 영어 | 한국어 TTS | 출력에서 대상·방향 추출 후 템플릿 |
| 학습 형식 | frames 턴 + 알림 시각에 assistant 턴 | 우리 라벨 = 구간 + 종류 | 라벨 시작 시각에 assistant 턴 하나를 넣으면 같은 형식 → 미세조정 가능 (공식 학습 코드 = slurm 전용) |
| 제로샷 기대 | 작업 안내 도메인 | 보행 위험 | 단계 1(A4)에서 제로샷 성능은 낮을 가능성이 높음 — 실측 필요 |

주의: 공개 저장소 `scripts/train/I1_8n_4096_1s.sh`는 `IMG_PATCH_NUM=3`(= 10토큰)으로 되어 있어 파일 이름과 다르다. 실제 공개 I1 가중치 설정은 `img_patch_token_size: 0`(= CLS 1개)로 확인했다.

## 7. 학습 데이터 라벨 형식 (코드 기준, 10/23 추가)
HF `594zyc/ProAssist-Dataset` main 브랜치는 10/23 현재 README · .gitattributes만 있음 → 실제 파일 대신 생성 · 전처리 코드로 확인.

**단계 A — 원본 주석 → LLM 대화 생성** (`datasets/generate/dialog_simulation.py`): 각 데이터셋의 단계 설명(시작–끝 s, 텍스트)을 LLaMA-3.1-70B에 넣고 "assistant가 다음 단계를 먼저 알려 주는 대화"를 `[time] Role: content` 형식으로 생성 → `parse.py`가 파싱. 사용자 유형 3종(no_talk · talk_some · talk_more)마다 1개씩, 턴 간격 ≥ 1 s(`adjust_time`), LLM이 assistant 턴마다 `initiative|responsive` · `instruction|correction|info_sharing|feedback|other` 라벨, 진행 요약(`progress`), LLM 채점(`auto_quality_eval.final_score`).

`generated_dialogs/{split}_filtered.json` 한 항목:
```json
{"video_uid": "...", "inferred_goal": "...", "inferred_knowledge": "[task]\n1. ...",
 "video_labels": {...},
 "conversations": [{"user_type": "talk_some",
   "auto_quality_eval": {"final_score": ...},
   "conversation": [
     {"role": "user", "time": 3.0, "content": "I want to make ..."},
     {"role": "assistant", "time": 3.0, "content": "Great! First, ...", "labels": "responsive|instruction", "progress": "The time elapsed ... is 3.0 seconds. ..."},
     {"role": "assistant", "time": 41.5, "content": "Now cut the tomato.", "labels": "initiative|instruction", "progress": "..."}]}],
 "parsed_video_anns": {"dataset": "...", "clips": [[st, et, "desc"], ...], "duration": ..., "video_start_time": 0.0, ...}}
```
→ **언제 말할지 정답 = assistant 턴의 시각 하나(점)**. 구간이 아님. 그 외 모든 프레임은 침묵.

**단계 B — 학습 샘플** (`datasets/prepare/prepare_dialogs.py`, `conversation.py`): 프레임은 **2 fps, 정사각 중앙 자르기 후 384×384** (`preprocess/extract_frames.py`), SigLIP 특징 미리 추출. 시각 → 프레임 번호 `floor(time × 2)`, 턴 사이를 `{"role":"frames","start":i,"end":j}`로 채움(같은 프레임이면 +1). 4,096 토큰 넘으면 assistant 턴 경계에서 자르고 다음 조각은 앞 5–20 s 프레임만 유지 + system에 진행 요약 · 작업 지식. 끝에 "Please summarize the progress." 요약 턴 추가(`-sum`).

`prepared/dialog-klg-sum_train_L4096_I1.jsonl` 한 줄 (`PreparedSample`):
```json
{"dataset": "wtag", "video_uid": "...", "clip_idx": 0, "frames_file": "frames/<uid>.arrow",
 "max_seq_len": 4096, "seq_len": 1830, "num_tokens_per_img": 1, "use_img_sep_token": false,
 "start_frame_idx": 0, "end_frame_idx": 412, "fps": 2,
 "conversation": [
   {"role": "system", "content": "You are a proactive assistant. ..."},
   {"role": "frames", "start": 0, "end": 6},
   {"role": "user", "time": 3.0, "content": "I want to make ..."},
   {"role": "system", "content": "Task knowledge: ..."},
   {"role": "frames", "start": 6, "end": 7},
   {"role": "assistant", "time": 3.0, "content": "Great! First, ...", "labels": "...", "progress": "..."},
   {"role": "frames", "start": 7, "end": 83},
   {"role": "assistant", "time": 41.5, "content": "Now cut the tomato.", ...}],
 "metadata": {"user_type": "...", "task_goal": "...", "knowledge": "...", "progress": "...", "quality": ...}}
```
(위 두 예시의 값은 코드 필드로 구성한 예시이며 실제 파일 값이 아님.)

**우리 데이터로 옮길 때 결정할 것**
1. 우리 라벨은 구간(시작–끝) → assistant 턴은 시각 하나. 구간 안 다른 프레임은 자동으로 "침묵" 정답이 됨 → 어느 시각을 쓸지(시작 · 시작−리드 등) 정해야 함.
2. 중앙 정사각 자르기는 16:9 영상의 좌우를 잘라냄 → 옆에서 다가오는 물체가 사라질 수 있음 (리사이즈만 하도록 바꿀지 결정).
3. 문장(content)은 영어 · 우리 템플릿에서 생성 가능. user 턴 없이 system 지시만으로 시작해도 형식상 문제없음.
