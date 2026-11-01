"""정답 라벨로 채점 (docs/9주차-2_풍경묘사_방법_조사.md §11-2). GPU 서버에서 Qwen(vLLM)으로 돌림. --dry-run이면 노트북에서 흐름만 시험.

  desc  : DOCCI — 사람 묘사(영어)에서 물체 목록 → 우리 한국어 묘사에 있는지 (찾은 비율), 우리에게만 있는 물체 (지어낸 후보) + 규칙 확인
  qa    : EgoBlind — 질문 시점 사진 + 질문 → 우리 답 → EgoBlind 공식 채점 프롬프트 (GPT-4o-mini → Qwen)

예)
  python evaluate.py desc  --run results/scene_describe/docci --meta <docci_urban>/meta.json
  python evaluate.py qa    --csv <egoblind>/scene_qa_train_frames.csv --frames <egoblind>/frames --out results/scene_describe/egoblind_qa
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import prompts as P
from vlm import VLM, img_msg


def ask_json(vlm, text, default):
    """글만 질문 → JSON 응답 파싱 (실패하면 default)"""
    out = vlm.chat([{"role": "user", "content": text}], 800)
    m = re.search(r"[\[{].*[\]}]", out, re.S)
    try:
        return json.loads(m.group(0)) if m else default
    except Exception:
        return default


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).open(encoding="utf-8")]


# ---------- ① 풍경 묘사 vs DOCCI ----------
RULES = {
    "clock": lambda t: bool(re.search(r"\d{1,2}\s*시", t)),
    "no_banned": lambda t: not re.search(r"보이시죠|아름다운|사진 (왼쪽|오른쪽|위|아래)", t),
    "sent_6_8": lambda t: 6 <= len([s for s in re.split(r"[.!?。]\s*", t) if s.strip()]) <= 8,
}


def eval_desc(a, vlm):
    meta = {m["image_file"]: m for m in json.load(open(a.meta, encoding="utf-8"))}
    rows = []
    for r in load_jsonl(Path(a.run) / "results.jsonl"):
        f = Path(r["image"]).name
        if f not in meta:
            continue
        gold, ours = meta[f]["description"], r["speech"]
        q = ("REFERENCE (human, English):\n" + gold + "\n\nCANDIDATE (Korean, for a blind person):\n" + ours +
             "\n\n1) List the distinct physical objects/text/signs in REFERENCE (max 15, short English nouns). "
             "2) For each, is it mentioned (same meaning, any language) in CANDIDATE? "
             "3) List objects mentioned in CANDIDATE that are NOT in REFERENCE. "
             'Return JSON only: {"ref": [{"obj": "bench", "in_cand": true}], "extra": ["..."]}')
        j = ask_json(vlm, q, {"ref": [], "extra": []}) if not a.dry_run else {"ref": [{"obj": "tree", "in_cand": True}, {"obj": "bench", "in_cand": False}], "extra": ["bird"]}
        ref = j.get("ref", [])
        rows.append({"image": f, "scene": meta[f].get("scene"), "recall": sum(bool(x.get("in_cand")) for x in ref) / max(len(ref), 1),
                     "n_ref": len(ref), "extra": j.get("extra", []), **{k: fn(ours) for k, fn in RULES.items()}})
    summ = {"n_images": len(rows)}
    for sc in ["all", "outdoor_urban", "indoor"]:
        rr = [x for x in rows if sc == "all" or x["scene"] == sc]
        if rr:
            summ[sc] = {"recall": round(sum(x["recall"] for x in rr) / len(rr), 3),
                        "extra_per_img": round(sum(len(x["extra"]) for x in rr) / len(rr), 2),
                        **{k: round(sum(x[k] for x in rr) / len(rr), 3) for k in RULES}}
    return rows, summ


# ---------- ② EgoBlind 질문 답변 ----------
def eval_qa(a, vlm):
    import pandas as pd
    d = pd.read_csv(a.csv)
    if a.limit:
        d = d.head(a.limit)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for q in d.itertuples():
        img = Path(a.frames) / q.frame
        ko = vlm.chat([{"role": "user", "content": "Translate to natural Korean, output only the translation:\n" + q.question}], 100) \
            if not a.dry_run else q.question
        pred = vlm.chat([img_msg(img, P.QA.format(question=ko))], 150) if not a.dry_run else "잘 안 보여요."
        ans = [str(getattr(q, f"answer{i}")) if str(getattr(q, f"answer{i}")) != "nan" else "" for i in range(4)]
        jt = P.JUDGE_USER.format(q=q.question, a0=ans[0], a1=ans[1], a2=ans[2], a3=ans[3], pred=pred)
        raw = vlm.chat([{"role": "system", "content": P.JUDGE_SYSTEM}, {"role": "user", "content": jt}], 100) \
            if not a.dry_run else "{'pred': 'no', 'score': 1}"
        try:
            jd = ast.literal_eval(re.search(r"\{.*\}", raw, re.S).group(0))
        except Exception:
            jd = {"pred": "no", "score": 0}
        rows.append({"question_id": q.question_id, "type": q.type, "question": q.question, "question_ko": ko,
                     "pred": pred, "answers": ans, "judge": jd.get("pred"), "score": float(jd.get("score", 0))})
    df = pd.DataFrame(rows)
    df["correct"] = df.judge.astype(str).str.lower().eq("yes")
    summ = {"n": len(df), "acc": round(df.correct.mean(), 3), "score": round(df.score.mean(), 2),
            "by_type": df.groupby("type").agg(n=("correct", "size"), acc=("correct", "mean"), score=("score", "mean")).round(3).to_dict("index")}
    return rows, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["desc", "qa"])
    ap.add_argument("--run"); ap.add_argument("--meta")
    ap.add_argument("--csv"); ap.add_argument("--frames"); ap.add_argument("--out")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    vlm = VLM(a.base_url, a.model, a.dry_run)
    rows, summ = {"desc": eval_desc, "qa": eval_qa}[a.task](a, vlm)
    out = Path(a.out or a.run); out.mkdir(parents=True, exist_ok=True)
    (out / f"eval_{a.task}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (out / f"eval_{a.task}_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
