"""풍경 묘사만 만들기 (소리 없음). 사용자는 실제 소리를 직접 들으므로 묘사만 시험한다.

  python desc_only.py --images <dir> --out <dir> --prompt v2 [--length 자세히] [--limit N]
결과: <out>/results.jsonl  ({"image", "speech", "prompt", "time_s"}) — evaluate.py desc 가 그대로 읽음
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import prompts as P
from vlm import VLM, img_msg

def parse_desc(s):
    """SceneScout JSON → {long, medium, short}; 깨지면 None"""
    import re
    m = re.search(r"\{.*\}", s, re.S)
    try:
        j = json.loads(m.group(0)) if m else None
    except Exception:
        return None
    if not j or not j.get("long_description"):
        return None
    return {"long": j["long_description"], "medium": j.get("medium_description", ""), "short": j.get("short_description", "")}


def clean_ko(t):
    """한자 섞임 제거: '금속製' 같은 꼬리는 지우고, 남은 한자도 지움 (간판 글씨는 한글·영어라 영향 없음)"""
    import re
    t = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf]+(的)?|[\u0400-\u04ff]+", "", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


PROMPTS = {"v1": P.SPEECH, "v2": P.SPEECH_V2, "v3": P.SPEECH_V3, "v4": P.SPEECH_V4, "v5": P.SPEECH_V5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="v2", choices=list(PROMPTS))
    ap.add_argument("--length", default="자세히", choices=list(P.LENGTH))
    ap.add_argument("--base-url", default="http://localhost:8000/v1"); ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    imgs = sorted(p for p in glob.glob(os.path.join(a.images, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png")))[: a.limit or None]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = {json.loads(l)["image"] for l in res.open(encoding="utf-8")} if res.exists() else set()
    todo = [p for p in imgs if p not in done]
    vlm, text = VLM(a.base_url, a.model), PROMPTS[a.prompt].format(length=P.LENGTH[a.length])

    def one(img):
        t = time.perf_counter()
        js = a.prompt in ("v3", "v4", "v5")  # SceneScout 형식: long / medium / short JSON → 채점은 long(= 예전 '자세히'와 같은 자리)
        for tries in range(3):  # 형식이 깨지면 다시 물음 (v4에서 2/150장)
            s = vlm.chat([img_msg(img, text)], 1500 if js else 600)
            rec = {"image": img, "speech": s, "prompt": a.prompt}
            if not js:
                break
            j = parse_desc(s)
            if j:
                rec.update(speech=j["long"], medium=j["medium"], short=j["short"], raw=s, tries=tries + 1)
                break
            rec["parse_error"] = True
        if a.prompt == "v5":
            for k in ("speech", "medium", "short"):
                if rec.get(k):
                    rec[k] = clean_ko(rec[k])
        rec["time_s"] = {"vlm_speech": round(time.perf_counter() - t, 2)}
        return rec

    from concurrent.futures import ThreadPoolExecutor  # vLLM이 여러 요청을 같이 처리 → 동시에 보냄
    with res.open("a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for i, rec in enumerate(ex.map(one, todo)):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(f"[{i+1}/{len(todo)}] {Path(rec['image']).name} {rec['time_s']}", flush=True)


if __name__ == "__main__":
    main()
