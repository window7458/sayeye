"""saved_188.txt 에서 실제 완성된 shard(로컬 staging 또는 업로드 완료)에 없는 항목을 뺀다."""
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
z = BASE / "staging/188_신호등표지판/Validation/shard_188_20261009_153304_87223.zip"
up = {"188_신호등표지판/Validation/" + n for n in zipfile.ZipFile(z).namelist()}
p = BASE / "saved_188.txt"
lines = [l for l in p.read_text(encoding="utf-8").split("\n") if l.strip()]
keep = [l for l in lines if l in up]
p.write_text("\n".join(keep) + "\n", encoding="utf-8")
print(len(lines), "->", len(keep))
