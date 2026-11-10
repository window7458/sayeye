#!/bin/bash
# Qwen3.5-9B를 vLLM OpenAI 호환 서버로 띄움 (포트 8000). GPU 24 GB 한 장 기준 설정.
#   pip install vllm   (Qwen3.5 지원 버전, 우리는 0.32.0)
#   bash serve_qwen.sh
# - 가중치 17.6 GB → gpu-memory-utilization 0.92 (0.6이면 메모리 부족). 남는 약 1.9 GB에 Whisper가 올라감
# - 사진 1장만 받음(영상 0) · 동시 요청 8개 · 입력 최대 8192 토큰 (사진은 서버가 긴 변 1280 px로 줄여 보냄)
exec vllm serve Qwen/Qwen3.5-9B --host 0.0.0.0 --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.92 \
  --enforce-eager --max-num-seqs 8 --max-num-batched-tokens 4096 --limit-mm-per-prompt '{"image":1,"video":0}'
