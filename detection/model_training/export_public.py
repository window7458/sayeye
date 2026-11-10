"""공개 브랜치용 export: 사진(데이터 이미지) 제거, 그래프만 유지. 사용: python export_public.py <대상 폴더>"""
import re
import shutil
import sys
from pathlib import Path

src = Path(__file__).resolve().parent
dst = Path(sys.argv[1])
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)

CODE = [p for p in src.iterdir() if p.suffix in (".py", ".sh") and p.name not in ("export_public.py", "fix_lost.py")]
for p in CODE + [src / "HANDOFF.md", src / "rank.csv", src / ".gitattributes"]:
    shutil.copy(p, dst / p.name)
shutil.copytree(src / "trees", dst / "trees")
charts = ["det_results.png", "det_confusion_matrix_normalized.png", "det_BoxPR_curve.png",
          "cls_confusion_matrix_normalized.png", "cls_results.png"]
(dst / "docs" / "img" / "results").mkdir(parents=True)
for c in charts:
    if (src / "docs" / "img" / "results" / c).exists():
        shutil.copy(src / "docs" / "img" / "results" / c, dst / "docs" / "img" / "results" / c)

NOTE = "*(사진 생략: AI Hub/외부 데이터 이미지는 공개 저장소에 올리지 않음 → 비공개 저장소 `window7458/aihub-ped-signal-kickboard` 또는 드라이브 `aihub_traffic_code/docs/img` 참고)*"


def strip(md):
    out = []
    for line in md.splitlines():
        imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", line)
        keep = [i for i in imgs if any(c in i for c in charts)]
        drop = [i for i in imgs if i not in keep]
        if drop:
            for i in drop:
                line = re.sub(r"!\[[^\]]*\]\(" + re.escape(i) + r"\)", "", line)
            if not line.strip(" |") and not keep:
                if out and out[-1] == NOTE:
                    continue
                line = NOTE
            elif "|" not in line and not line.strip():
                line = NOTE
        out.append(line)
    return "\n".join(out) + "\n"


for name in ("README.md",):
    (dst / name).write_text(strip((src / name).read_text(encoding="utf-8")), encoding="utf-8")
(dst / "docs" / "RESULTS.md").write_text(strip((src / "docs" / "RESULTS.md").read_text(encoding="utf-8")),
                                         encoding="utf-8")
left = [i for f in (dst / "README.md", dst / "docs" / "RESULTS.md")
        for i in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", f.read_text(encoding="utf-8"))]
print("남은 이미지 링크:", left)
