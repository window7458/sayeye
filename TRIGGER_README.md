# 보행 보조 Trigger v4

`run_video.py`가 보행 영상을 읽어 접근·급진입과 신호등 색 전환을 검출합니다. 검출에는 함께 제공하는 10클래스 YOLO 가중치와 ByteTrack을 사용합니다. 한 영상에서 무엇이 실행되는지 보려면 [run_video.py](run_video.py)의 `main()`부터 읽으면 됩니다.

## PowerShell에서 영상 한 개 실행

저장소를 읽을 수 있는 GitHub 계정으로 아래 명령을 실행하세요. 예시는 Python 3.12, CPU 기준입니다.

```powershell
git clone --single-branch --branch taegyu https://github.com/sangjune2001/A-Proactive-Egocentric-Streaming-Video-Assistant-for-Blind-Navigation.git
cd A-Proactive-Egocentric-Streaming-Video-Assistant-for-Blind-Navigation
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py download_surface_model.py --out models/surface
```

`download_surface_model.py`는 지정된 버전의 Mask2Former 바닥 분할 모델을 처음 한 번 내려받습니다. 객체 검출 가중치 [final_10class_best.pt](models/final_10class_best.pt)는 저장소에 포함되어 있습니다. 마지막 명령에서 영상 경로만 본인 파일로 바꾸세요.

```powershell
& $py run_video.py --source "C:\videos\input.mp4" --weights models/final_10class_best.pt --surface-model models/surface --config config.json --output outputs/events.jsonl --preview outputs/preview.mp4
```

- `events.jsonl`은 발생한 경고를 한 줄에 한 건씩 기록합니다. 이벤트가 없으면 빈 파일입니다.
- `preview.mp4`에는 추적 박스와 보행 사다리꼴이 표시됩니다. 이 명령의 출력 영상은 무음입니다.
- CUDA용 PyTorch를 설치한 환경에서는 같은 실행 명령에 `--device 0`을 추가합니다.

## 프레임 하나가 경고가 되기까지

아래 순서는 [run_video.py](run_video.py)의 호출 순서입니다. 영상 FPS에 맞춰 약 10회/초로 프레임을 샘플링하며, 속도 계산에는 영상의 타임스탬프를 씁니다.

| 순서 | 구현 | 해당 프레임에서 하는 일 |
| --- | --- | --- |
| 1 | [run_video.py](run_video.py), [vision_features.py](vision_features.py) | YOLO와 ByteTrack으로 클래스·박스·추적 ID를 얻습니다. 신호등은 박스 안의 색 픽셀도 셉니다. |
| 2 | [ego_motion.py](ego_motion.py)의 `FlowRecorder`, [camera.py](camera.py)의 `estimate_camera` | 검출 박스 영역을 제외한 배경 특징점을 피라미드 Lucas–Kanade로 앞뒤 추적합니다. 대응점에 RANSAC을 적용해 두 프레임 사이의 이동·회전·스케일을 추정합니다. |
| 3 | [ego_motion.py](ego_motion.py)의 `EgoMotion` | 카메라 변환의 팽창 중심을 이용해 지평선 위치를 갱신합니다. 화면 하단 특징점의 수직 이동과 지평선으로부터의 거리를 이용해 보행 속도를 추정합니다. 급격한 카메라 움직임에는 `camera_shock`을 표시합니다. 유효한 속도 관측이 2초 넘게 없으면 기본값 1.2 m/s를 씁니다. |
| 4 | [surface_model.py](surface_model.py)의 `SurfaceModel`, [replay.py](replay.py)의 `SurfaceCache`, [ego_motion.py](ego_motion.py)의 `PathEstimator` | 약 2초마다 바닥을 분할합니다. 중간 프레임에서는 유효한 카메라 변환으로 기존 라벨을 옮겨 최대 1.2초까지 재사용합니다. 보행 가능 영역의 중심선을 맞춰 진행 방향을 얻습니다. |
| 5 | [simple_trigger.py](simple_trigger.py), [bbox_evidence.py](bbox_evidence.py), [entry_rule.py](entry_rule.py), [config.json](config.json) | 속도와 진행 방향으로 보행 사다리꼴을 만듭니다. 박스 하단의 겹침, 카메라 보정 후의 이동·크기 이력, 영역 진입 여부를 확인하고 중복 경고를 억제합니다. |
| 6 | [vendor/light_online.py](vendor/light_online.py), [vendor/source_final.json](vendor/source_final.json) | 추적 ID별 안정색이 바뀌면 `light_red_to_green` 또는 `light_green_to_red`를 기록합니다. |

**어떤 EgoMotion인가?** 이 폴더의 [ego_motion.py](ego_motion.py)에 정의한 클래스입니다. 입력은 `FlowRecorder`가 만든 배경점 대응쌍과 `estimate_camera`가 구한 변환입니다. 카메라 높이 1.70 m와 평면 바닥을 가정하므로 `walk_mps`는 추정값입니다. `PathEstimator`는 이 값과 바닥 라벨을 받아 별도로 진행 방향을 계산합니다.

**“Park path box”는 어디에서 왔나?** 9주차 방식의 보행 속도·진행 방향 추정 원리를 사용합니다. v4에서 박스 포함 여부를 판단하는 도형은 [simple_trigger.py](simple_trigger.py)의 `path_polygon()`이 만드는 사다리꼴입니다. 비교용 원본의 물체별 미래 타원은 [vendor/park_original.py](vendor/park_original.py)의 `ellipse_ground()`에 있으며, v4 영상 실행 경로에서는 호출하지 않습니다.

## 테스트와 평가 영상

영상 없이 실행할 수 있는 규칙·음성 검사는 다음과 같습니다.

```powershell
& $py -m pytest -q test_rules.py test_replay.py
```

`test_replay.py`의 실제 영상 회귀 검사 3개는 `replay_inputs/test/test_1`부터 `test_3`까지의 관측 기록이 있어야 실행됩니다. 원본 영상과 미리 계산한 관측 기록은 별도 입력입니다. 팀 촬영본으로 평가와 음성 포함 검토 영상을 다시 만들려면 FFmpeg를 PATH에 설치하고, `labels/train.json` 및 `labels/test.json`의 영상 ID에 맞춰 `videos/train/<ID>.mp4`, `videos/test/<ID>.mp4`를 준비합니다.

```powershell
& $py collect.py --videos videos --weights models/final_10class_best.pt --out outputs/detections
& $py collect_surface.py --videos videos --model models/surface --out outputs/surfaces
& $py prepare_replay.py --cache outputs/detections --surface outputs/surfaces --out replay_inputs
& $py export_park.py --cache outputs/detections --surface outputs/surfaces --out outputs/park
& $py compare.py --inputs replay_inputs --park outputs/park --config config.json --out outputs/eval
& $py render_review.py --inputs replay_inputs --videos videos --evaluation outputs/eval/evaluation.json --config config.json --out outputs/review
```

[replay.py](replay.py)는 비교 규칙 [vendor/online_rules.py](vendor/online_rules.py), [vendor/spatial_rule.py](vendor/spatial_rule.py), 점수 계산 [evaluation.py](evaluation.py)도 가져옵니다. 음성 렌더링은 [speech.py](speech.py)와 동봉된 [음성 파일](assets/voice/), [한글 글꼴](assets/fonts/)을 사용합니다. 음성 캐시를 다시 생성하는 [prepare_voice.py](prepare_voice.py)를 쓸 때만 `edge-tts`가 추가로 필요합니다.

## 포함 버전과 검증 범위

CPU에서 위 두 모델로 합성 입력 22프레임을 처리하고 22프레임짜리 MP4와 이벤트 로그가 생성되는 것을 확인했습니다. 규칙·음성 테스트는 43개 통과했고, 촬영본의 관측 캐시가 필요한 회귀 검사 3개는 건너뛰었습니다.

첨부한 v4 ZIP의 Python 소스 28개, 설정, 라벨, 음성·폰트 자산을 포함합니다. 당시 발표용 영상에 따로 적용한 수동 경고 시각·문구 수정과 박스 보간은 이 실행 경로에 들어 있지 않습니다. 신호등 전이 종류는 로그의 `event` 필드로 확인할 수 있습니다.

동봉한 검출 가중치의 SHA-256은 `5e3261f034f84fb3631eefe3e67451a10f8e2b0671cd1114346865fdd1c293d4`입니다. 도로 분할 모델의 리비전은 `4772b6bf101d91f2534c106dc524d906aeb3c68a`입니다.
