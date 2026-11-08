# 보행 보조 Trigger v12.1

팀 학습 모델 하나로 위험 후보를 검출·추적하고, 보행 통로·접근·중복 억제 조건에 따라 경고합니다. 이동 가능한 객체에는 정차 추정 / 이동 추정 / 판정 보류 상태를 붙입니다. 화면과 TTS 경고는 **“유의하세요”**를 사용합니다.

## 실행

Python 환경에 맞는 PyTorch / torchvision을 먼저 설치한 뒤 아래를 실행합니다. GPU 사용 시 CUDA에 맞는 버전이 필요합니다.

```bash
cd navigation_trigger/work/runtime/navigation_noaux_v12
python -m pip install -r requirements-noaux.txt
python run_single.py --source your_video.mp4 --device 0 --output events.jsonl
```

CPU는 `--device cpu`를 사용합니다. `run_single.py`는 경고 JSONL을 생성하며 영상에 음성을 합성하지는 않습니다. 영상 제작은 아래 내보내기 절차를 사용합니다.

## 앱 연동

저장소 루트 기준 예시입니다. 각 영상·카메라 세션에 독립적인 Pipeline을 사용하고 실제 촬영 시각과 증가하는 프레임 번호를 전달합니다.

```python
import sys
from pathlib import Path

runtime = Path('navigation_trigger/work/runtime/navigation_noaux_v12').resolve()
sys.path.insert(0, str(runtime / 'trigger'))
from single_model import Pipeline

pipeline = Pipeline(str(runtime / 'trigger/models/final_10class_best.pt'),
                    device='0', camera_mode='egocentric')
events, debug = pipeline.step(bgr_image, frame_number, capture_time_seconds)
for event in events:
    print(event['message'])
```

`motion_state`는 `parked`, `moving`, `unknown` 중 하나입니다. 정차에는 주차 및 신호 대기가 포함됩니다. 단안 영상의 규칙 기반 추정이며 실제 속도를 측정한 값이 아닙니다. 신호등은 색상 전환을 안내합니다.

## 포함 파일

| 경로 | 내용 |
| --- | --- |
| `work/runtime/navigation_noaux_v12/trigger/` | 카메라 보정, EgoMotion, 경로 추정, 추적, 위험 규칙, 이동 상태, 경고 문구 전체 소스 |
| `work/runtime/navigation_noaux_v12/trigger/models/` | 팀 10클래스 `final_10class_best.pt` |
| `work/runtime/navigation_noaux_v12/live_colab.py`, `camera_ui.js` | Colab 카메라 연동 |
| `colab_webcam_noaux_v12.ipynb`, `navigation_noaux_v12_runtime.zip` | Colab 실행 노트북과 수정된 런타임 |
| `privacy_v12/` | 오프라인 모자이크, Microsoft Edge TTS, 영상 합성 코드 |
| `privacy_v12/models/` | 영상 제작용 사람·얼굴 보조 모델 |
| `privacy_v12/results/`, `masks_review/` | 기존 15편의 경고·관측·얼굴 가림 기록 |
| `video_work/fonts/` | 한글 표시용 폰트와 라이선스 |
| `work/runtime/navigation_noaux_v12/validation/` | 이전 버전의 재현 입력 및 검증 기록. 과거 문구·수치를 보존한 자료 |

보조 모델은 영상 제작에만 사용합니다. 실시간 위험 판단은 팀 PT 하나를 사용합니다. 원본 및 완성 영상은 이 코드 패키지에 포함하지 않았습니다.

## 영상 내보내기

아래 명령은 `navigation_trigger` 폴더에서 실행합니다. 시스템에 ffmpeg와 ffprobe가 필요합니다.

```bash
python -m pip install -r work/runtime/navigation_noaux_v12/requirements-noaux.txt
python -m pip install -r privacy_v12/requirements-export.txt
python privacy_v12/make_speech.py
python privacy_v12/render_private.py --keys train/1 --workers 1
python privacy_v12/verify_private.py
```

원본을 `video_work/media/train/1.mp4`, `video_work/media/test/test_1.mp4` 등의 경로에 둡니다. `--keys`로 받은 영상만 선택합니다. 저장된 기록의 대상은 Train 1, 2, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20 및 Test 1, 2, 3입니다.

TTS는 `ko-KR-SunHiNeural`, 속도 `+15%`이며 인터넷 연결이 필요합니다. 같은 프레임의 경고는 합치고, 연속 음성이 겹치면 순서대로 재생합니다. “주의”로 읽던 이전 음성과 재생 계획은 제거했습니다. **새 음성은 `make_speech.py`로 생성해야 합니다.**

이미 모자이크된 영상은 기존 원본과 파일 해시가 다릅니다. 현재 재현 렌더러는 원본 해시를 검사하므로 그대로 대체 입력하면 중단됩니다. 해당 영상의 편집 여부·프레임·시각 대응을 확인한 뒤 별도로 처리해야 합니다. 아직 받지 않은 영상은 이번 작업에서 재처리하지 않았습니다.

새 원본의 얼굴 검출부터 실행하려면 별도 작업 사본에서 `detect_privacy.py --keys ...`, `finalize_privacy.py ...`를 사용합니다. 기존 마스크와 경고 기록은 다른 영상에 재사용하면 안 됩니다. 검출 기반 모자이크이므로 결과 영상의 얼굴 누락 여부를 직접 확인해야 합니다.

## 이번 변경 및 검증

- `risk_message.py`: 차량·이륜차 경고를 “유의하세요”로 통일.
- `make_speech.py`: “유의하세요”를 “주의”로 축약하던 처리를 제거하고 동시 경고 문구도 통일.
- 현재 내보내기 입력 92건의 경고 문구를 갱신. 경고 시각·대상·발생 조건은 유지.
- 관련 규칙 테스트 85개 통과. 저장된 경고 92건의 TTS 문구 및 Python 구문 검사 통과.
- 이번에는 원본 영상 재추론, GPU 성능 측정, 새 음성 합성 및 영상 렌더링을 완료하지 않았음.
- 과거 `validation/`의 테스트 개수·평가 보고서는 그 당시 버전의 기록이며 이번 검증 결과와 구분.

모델 출처와 제3자 라이선스는 `trigger/THIRD_PARTY_NOTICES.md`, `trigger/ULTRALYTICS_LICENSE.txt`, `privacy_v12/models/models.json`, 폰트 라이선스를 참고하세요.
