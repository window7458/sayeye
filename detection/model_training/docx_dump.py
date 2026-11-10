"""DOCX 구조/텍스트/표/이미지 개요 출력. 사용: python docx_dump.py <docx>"""
import sys

import docx
from docx.oxml.ns import qn

d = docx.Document(sys.argv[1])
body = d.element.body
pi = ti = 0
for child in body.iterchildren():
    tag = child.tag.split("}")[1]
    if tag == "p":
        p = d.paragraphs[pi]
        pi += 1
        has_img = bool(child.findall(".//" + qn("w:drawing")))
        has_br = any(br.get(qn("w:type")) == "page" for br in child.iter(qn("w:br")))
        t = p.text.strip()
        if t or has_img or has_br:
            print(f"P{pi:03d} [{p.style.name}]{' [IMG]' if has_img else ''}{' [PAGEBREAK]' if has_br else ''} {t[:200]}")
    elif tag == "tbl":
        t = d.tables[ti]
        ti += 1
        print(f"T{ti:02d} rows={len(t.rows)} cols={len(t.columns)}")
        for r in t.rows[:12]:
            print("    | " + " | ".join(c.text.strip()[:40] for c in r.cells))
sec = d.sections[0]
print("page", sec.page_width, sec.page_height, "margins", sec.left_margin, sec.right_margin)
for i, s in enumerate(d.inline_shapes):
    print("img", i, s.width, s.height)
