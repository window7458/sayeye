# SayEye 점자블록 찾기 V6

SayEye의 설정 메뉴에 **점자블록 찾기**를 추가하는 설치형 모듈입니다. 한 번 시작하면 사진 촬영 → 영역 검출 → 방향 안내 → 약 3초 후 새 사진 촬영을 자동으로 반복합니다. 음성 완료나 사용자의 반복 조작을 기다리지 않습니다.

이 폴더는 전체 SayEye 서버가 아닙니다. [같은 저장소의 `final` 브랜치](https://github.com/sangjune2001/A-Proactive-Egocentric-Streaming-Video-Assistant-for-Blind-Navigation/tree/final)에 있는 `code/app`에 적용합니다. 기존 `navigation_trigger/`의 규칙과 메인 검출 가중치는 수정하지 않습니다. 점자블록 모드에서는 일반 장애물 Trigger 처리를 일시 정지하고, **기본 안내**로 돌아가면 다시 실행합니다.

## 구현

- **검출:** GuideTWSI 공개 YOLO11n-seg 가중치. 추가 학습 없이 해상도 960, confidence 0.40, 원본 이미지 한 번 추론.
- **목표 선택:** 마스크의 연결 영역을 나누고, 화면 아래쪽의 점자블록 끝부분을 목표로 선택.
- **안내:** 목표의 가로 위치에 따라 왼쪽/오른쪽 회전 또는 정면 한 걸음 접근 안내.
- **촬영:** 한 번에 한 장만 요청. 방향 결과 수신 후 3초, 미검출 시 1초, 근접 확인 시 0.5초 후 재촬영.
- **근접:** 화면 아래 중앙의 마스크 점유를 여러 관측에서 확인. 실제 도착은 사용자가 직접 확인.
- **복구:** 오래된 결과를 버리고 새 사진으로 재시도. 일시적인 연결 끊김과 화면 복귀 시 자동 재개. 사용자가 중지한 경우에는 재개하지 않음.
- **음성:** 브라우저 음성 합성을 보조 출력으로 사용. 음성 성공 여부는 자동 촬영 조건이 아님.

## 설치

먼저 `final/code/app`의 기존 서버를 실행할 수 있는 Python 환경을 준비합니다. 필요한 라이브러리는 그 앱의 `requirements.txt`를 사용합니다. 이 설치기는 패키지를 설치하거나 다운그레이드하지 않습니다.

실행 중인 `server.py`는 종료합니다. 아래 PowerShell 명령은 **이 저장소의 `taegyu` 브랜치 루트**에서 실행합니다. `$sayeyeApp`을 실제 SayEye 앱 위치로 바꿉니다.

```powershell
$sayeyeApp = "$env:USERPROFILE\SayEye\code\app"

# 파일을 변경하지 않고 호환성 확인
& "$sayeyeApp\.venv\Scripts\python.exe" .\tactile_paving\install.py --app "$sayeyeApp" --check

# [CHECK OK]가 나오면 적용
& "$sayeyeApp\.venv\Scripts\python.exe" .\tactile_paving\install.py --app "$sayeyeApp"
```

서버 연결 코드와 웹 화면에 기능을 추가하고, `payload/`를 앱으로 복사합니다. 변경 전 파일은 앱의 `tactile_patch_backups/`에 보관하며, 쓰기 실패 시 되돌립니다. 이미 적용된 V6에 다시 실행하면 변경하지 않습니다. 기존 앱이 예상 구조와 다르면 설치 전에 오류를 반환합니다.

## 실행

첫 번째 PowerShell:

```powershell
cd "$env:USERPROFILE\SayEye\code\app"
$env:TTS_OFF = "1"
$sayeyeKey = & .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(24))"
.\.venv\Scripts\python.exe server.py --host 127.0.0.1 --port 8080 --device 0 --imgsz 960 --key $sayeyeKey
```

두 번째 PowerShell에서는 기존에 설치한 `cloudflared`를 실행합니다.

```powershell
cd "$env:USERPROFILE\SayEye\code\app"
.\cloudflared.exe tunnel --url http://127.0.0.1:8080
```

생성된 HTTPS 주소 뒤에 서버가 출력한 `?k=접속키`를 한 번 붙여 폰에서 엽니다. 두 PowerShell 창은 켜 둡니다. **설정 → 점자블록 찾기 → 시작** 후 `자동 안내 V6` 표시를 확인합니다.

## 가정과 범위

카메라가 몸의 정면을 향하고 사용자가 안내 후 이동한다고 가정합니다. 실제 이동량·거리·회전각·걸음 수를 측정하지 않으며, 매 사진에서 현재 방향을 새로 판단합니다. 화면 속 사진이나 모니터의 점자블록도 검출될 수 있습니다. 점자블록 모드에서 장애물 경고는 일시 정지되며, 이 기능은 현장 보행 안전성이 검증된 완성 시스템이 아닙니다.

## 검증

```bash
node tactile_paving/verification/test_auto.cjs
```

자동 반복, 음성 오류, 한 장씩 전송, 응답 지연, 재연결, 화면 복귀, 명시적 중지 보존 등을 검사하는 18개 모의 테스트입니다. 카메라·GPU·네트워크·실제 음성 엔진 없이 실행됩니다. 설치 호환성은 위 `--check` 명령으로 확인합니다. 실제 기기의 인식 성능과 현장 보행 평가는 별도입니다.

`install_v*.py`와 `camera_patch.py`는 이전 패치 상태를 V6로 올리는 호환성 모듈이므로 함께 유지해야 합니다. 실행 진입점은 `install.py`입니다.

## 모델 출처

가중치와 출처·라이선스 고지를 함께 제공합니다.

- [GuideTWSI](https://github.com/DARoSLab/GuideTWSI)
- [서드파티 고지](payload/tactile_feature/THIRD_PARTY_NOTICES.md)
- 가중치 SHA-256: `79f0bb39a354dd66d367bb5b97184df626c85f91568456e099e49a8cdbfcd878`

이 배포에는 개인 테스트에 사용했던 사진을 포함하지 않습니다.
