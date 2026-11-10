"""PPTX 개요: 슬라이드 크기, 레이아웃, 슬라이드별 텍스트/도형 수. 사용: python pptx_dump.py <pptx> [최대 슬라이드]"""
import sys

from pptx import Presentation
from pptx.util import Emu

p = Presentation(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 99
print("size", Emu(p.slide_width).pt, Emu(p.slide_height).pt, "slides", len(p.slides))
for i, m in enumerate(p.slide_masters):
    print("master", i, [l.name for l in m.slide_layouts])
for i, s in enumerate(p.slides):
    if i >= n:
        break
    kinds = {}
    texts = []
    for sh in s.shapes:
        kinds[sh.shape_type] = kinds.get(sh.shape_type, 0) + 1
        if sh.has_text_frame and sh.text_frame.text.strip():
            texts.append(sh.text_frame.text.strip().replace("\n", " / ")[:90])
    print(f"S{i + 1} layout={s.slide_layout.name} shapes={dict((str(k), v) for k, v in kinds.items())}")
    for t in texts[:6]:
        print("    ", t)
