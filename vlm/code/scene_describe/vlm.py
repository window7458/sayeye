"""Qwen(vLLM OpenAI 호환 서버)에 사진 + 글을 보내는 공용 도구. desc_only.py · evaluate.py가 씀.

예)
    vlm = VLM("http://localhost:8000/v1", "Qwen/Qwen3.5-9B")
    text = vlm.chat([img_msg("photo.jpg", "풍경을 설명해 줘")], max_tokens=400)
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

MAX_SIDE = 1280  # 고해상도 사진(DOCCI)은 입력 한도 8192 토큰을 넘김 → 긴 변을 1280 px로 줄여 보냄


class VLM:
    def __init__(self, base_url, model, dry=False):
        self.model, self.dry = model, dry  # dry=True면 서버 없이 흐름만 시험 (고정된 가짜 답)
        if not dry:
            from openai import OpenAI
            self.client = OpenAI(base_url=base_url, api_key="local")

    def chat(self, messages, max_tokens=400):
        if self.dry:
            return '{"long_description": "가짜 응답", "medium_description": "가짜", "short_description": "가짜"}'
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, max_tokens=max_tokens, temperature=0.7, top_p=0.8,
            extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}})  # Qwen3.5 생각 모드 끔 (느려짐)
        return r.choices[0].message.content.strip()


def img_msg(path, text):
    """사진 파일 + 지시문 → OpenAI 형식 user 메시지 (사진은 base64로 넣음)"""
    raw, ext = Path(path).read_bytes(), Path(path).suffix.lower().lstrip(".").replace("jpg", "jpeg")
    from PIL import Image
    im = Image.open(io.BytesIO(raw))
    if max(im.size) > MAX_SIDE:
        im = im.convert("RGB"); im.thumbnail((MAX_SIDE, MAX_SIDE))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=90); raw, ext = buf.getvalue(), "jpeg"
    b64 = base64.b64encode(raw).decode()
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}},
        {"type": "text", "text": text}]}
