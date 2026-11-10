#!/bin/bash
# 데모 서버 실행 (Qwen 서버가 먼저 떠 있어야 함: serve_qwen.sh)
#   bash run_demo.sh            → http://<이 컴퓨터>:7860
# 바꿀 수 있는 값 (환경 변수):
#   VLLM_URL       Qwen 서버 주소           기본 http://localhost:8000/v1
#   WHISPER_DEVICE cuda | cpu              기본 cuda (Qwen이 남긴 GPU 약 1.9 GB에 8비트로 올라감, 모자라면 cpu = 인식 약 7 s)
#   SAMPLE_DIR     예시 사진 폴더            기본 <저장소>/data/docci_urban/images (없어도 됨)
#   LIVE_DIR       사용 기록 저장 폴더        기본 <저장소>/results/voice_demo/live
#   CORS_ORIGINS   허용할 앱 주소 (쉼표)      기본 *
export WHISPER_DEVICE=${WHISPER_DEVICE:-cuda}
cd "$(dirname "$0")"
echo "DEMO on $(hostname):7860 (whisper on $WHISPER_DEVICE)"
exec uvicorn server:app --host 0.0.0.0 --port 7860
