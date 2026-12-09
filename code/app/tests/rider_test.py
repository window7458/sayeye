"""12/6 자전거 · 킥보드 탄 사람: 버려진(veto) 탈것 상자가 사람 상자 아래쪽과 겹치면 "자전거 탄 사람" (nav_trigger.RiderFuse)."""
import sys, pathlib
APP = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(APP))
import pipeline  # noqa: F401  (sys.path)
from nav_trigger import RiderFuse

r = RiderFuse()
P = [100, 100, 200, 400]
cases = {"정면 자전거": ([("bicycle", [110, 250, 190, 410])], "자전거 탄 사람"),
         "킥보드(좁음)": ([("scooter", [130, 300, 170, 405])], "킥보드 탄 사람"),
         "옆에 세운 자전거": ([("bicycle", [300, 300, 450, 400])], None),
         "뒤 멀리 자전거": ([("bicycle", [120, 180, 180, 250])], None),
         "탈것 없음": ([], None)}
for i, (k, (dets, want)) in enumerate(cases.items()):
    ev = [dict(class_id=0, box=P, track_id=10 + i, message="1시 방향, 사람에 유의하세요.", event="approach", rule_group="approach")]
    out = r.step(0.0, ev, [dict(box=b, confidence=.6, **{"class": c}) for c, b in dets])[0]["message"]
    print(k, "→", out)
    assert (want in out) if want else ("탄 사람" not in out), (k, out)
ev = [dict(class_id=0, box=P, track_id=10, message="12시 방향, 사람에 유의하세요.", event="approach", rule_group="approach")]
m = r.step(1.5, ev, [])[0]["message"]; print("2초 기억 →", m); assert "자전거 탄 사람" in m
m = r.step(5.0, [dict(ev[0], message="12시 방향, 사람에 유의하세요.")], [])[0]["message"]; print("기억 끝 →", m); assert "탄" not in m
ev = [dict(class_id=0, box=P, track_id=99, message="12시 방향, 사람에 유의하세요.", event="approach", rule_group="fast_frontal_approach")]
m = r.step(6, ev, [])[0]["message"]; print("빠름 →", m); assert "빠르게 다가오는 사람" in m
car = [dict(class_id=4, box=P, track_id=3, message="1시 방향, 차량에 유의하세요.", event="approach")]
assert r.step(7, car, [dict(box=[110, 250, 190, 410], confidence=.9, **{"class": "bicycle"})])[0]["message"] == "1시 방향, 차량에 유의하세요."
# Facing: 탄 사람은 얼굴(앞 · 뒷모습)로 거르지 않음
from pipeline import Facing
from core import Event
f = Facing(); e = Event(0.0, "person", "x", 1, tuple(P), 640, 480, extra=dict(text="1시 방향, 자전거 탄 사람에 유의하세요.", prio=1, rider="자전거"))
f.h[1] = [(0.0, False)] * 5          # 뒷모습으로 보이는 상태
assert f.adjust(e) and e.extra["prio"] == 2 and "자전거 탄 사람" in e.extra["text"]
print("rider ok")
