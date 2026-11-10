"""단일 PT 전달 묶음 갱신: 수정 보고서 복사 → SHA256SUMS 재작성 → ZIP 재생성."""
import hashlib
import shutil
import zipfile
from pathlib import Path

o = Path(r"C:\Users\windo\Documents\Codex\2026-10-10\durl\outputs")
b = o / "YOLO_단일PT_전체묶음"
for f in ("YOLO_단일PT_결과_방법론_검수기록.docx", "YOLO_단일PT_결과_방법론_검수기록.pdf"):
    shutil.copy(o / f, b / "documents" / f)
files = sorted(p for p in b.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(b).as_posix()}" for p in files]
(b / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
z = o / "YOLO_단일PT_전체묶음.zip"
z.unlink(missing_ok=True)
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(b.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(b).as_posix())
print("files", len(files) + 1, "zip MB", round(z.stat().st_size / 1e6, 1))
