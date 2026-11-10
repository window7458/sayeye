"""단일 PT 보고서 수정: 버스 수치 불일치 원인 확정 반영 + 신호 상태 분류 모델 사실 정정. 문체 ~함/~임 유지.
사용: python fix_report.py <입력 docx> <출력 docx>"""
import sys

import docx

src, dst = sys.argv[1], sys.argv[2]
d = docx.Document(src)


def set_text(p, text):
    """첫 run에 텍스트를 넣고 나머지 run은 비워 서식 유지"""
    runs = p.runs
    if not runs:
        p.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r.text = ""


def find_par(startswith):
    for p in d.paragraphs:
        if p.text.strip().startswith(startswith):
            return p
    raise KeyError(startswith)


def set_cell(table, row_first, col, text):
    for r in table.rows:
        if r.cells[0].text.strip().startswith(row_first):
            c = r.cells[col]
            set_text(c.paragraphs[0], text)
            for extra in c.paragraphs[1:]:
                set_text(extra, "")
            return
    raise KeyError(row_first)


BUS_SUMMARY = ("189 검증에서 전체 mAP50은 기존 0.646에서 단일 PT 0.698로 집계됨. 버스는 단일 PT 0.221(기존 0.249)이나 "
               "검증 GT가 2개뿐이라 신뢰도가 낮음. 별도 화면의 버스 0.000은 단일 PT가 아니라 이전 v1 모델을 혼합 검증 6,406장으로 "
               "평가한 값으로 확인되어 최종 PT 성능과 무관함.")
set_text(find_par("189 검증에서 전체 mAP50은"), BUS_SUMMARY)

set_text(find_par("최종 모델은 10개 클래스"),
         "최종 모델은 10개 클래스 이름을 가진 YOLO11n-seg 체크포인트 1개임. 실제 추론에서는 segmentation mask를 쓰지 않고 "
         "bbox 좌표만 출력함. 계단 성능은 검증 정답이 없어 포함하지 않음. 신호등 색상 상태는 단일 PT가 아닌 별도 분류 모델이 판정함.")

t1 = d.tables[0]
set_cell(t1, "중요한 한계", 1, "계단 점수 없음 · 버스 검증 GT 2개 · 신호등 색상은 별도 분류 모델(단일 PT 미포함)")

set_text(find_par("* 버스 0.221은"),
         "* 버스 0.221은 evaluation.json의 189 검증(181장) 결과이며 같은 목록에서 기존 PT는 0.249임. 189 검증의 버스 GT는 "
         "2개뿐이라 한 개의 탐지 여부로 점수가 크게 변함. 별도 화면의 0.000은 다른 모델·다른 검증셋의 값으로 확인됨(5절).")

set_text(find_par("5. 버스 점수 차이"), "5. 버스 점수 차이의 원인")
set_text(find_par("최종 결과표에 넣은 수치는 단일 PT 0.221"),
         "최종 결과표의 버스 수치는 단일 PT 0.221, 기존 PT 0.249이며 출처는 최종 묶음의 evaluation.json(189 검증 181장)임. "
         "별도 화면의 버스 행 mAP50 0.002 / 0.000, mAP50–95 0.001 / 0.000은 6주차 v1 결과 문서(docs/RESULTS.md)의 "
         "'전체: 검증 6,406장' 표와 네 값이 모두 일치함.")
set_text(find_par("현재 파일만으로는 두 표가"),
         "해당 표는 단일 PT가 아닌 v1 모델(부분 라벨로 학습한 이전 버전)과 기존 seg10을 188·614·Roboflow·189가 섞인 6,406장으로 "
         "평가한 결과임. 이 혼합 검증셋에서 버스 정답은 189 이미지의 2개뿐이고, 188·614 이미지에 찍힌 버스는 라벨이 없어 "
         "탐지되더라도 오탐으로 계산됨. 따라서 기존 seg10도 0.002로 낮게 나타남. 두 수치는 모델과 검증셋이 모두 달라 충돌이 "
         "아니며, 최종 PT의 버스 성능은 189 검증 기준 0.221로 기록함. 다만 GT가 2개뿐이므로 버스 성능은 추가 검증 데이터로 "
         "다시 확인해야 함.")
t6 = d.tables[5]
rows = [("검증 이미지", "단일 PT: 189 검증 181장 / 0.000 표: 혼합 검증 6,406장"),
        ("정답 라벨", "버스 GT는 두 표 모두 189의 2개. 혼합셋은 다른 이미지의 버스가 미라벨"),
        ("모델", "단일 PT: singlept_10class_best.pt / 0.000 표: v1 (seg10_plus_tl_scooter)"),
        ("평가 설정", "두 표 모두 Ultralytics val, imgsz 1280, bbox 기준"),
        ("수치 원본", "단일 PT: evaluation.json / 0.000 표: 6주차 docs/RESULTS.md")]
for first, text in rows:
    set_cell(t6, first, 1, text)
set_text(t6.rows[0].cells[1].paragraphs[0], "확인 결과")

t7 = d.tables[6]
set_cell(t7, "신호등 상태", 1,
         "단일 PT는 신호등 위치만 탐지함. 빨강·초록·꺼짐·차량신호 판정은 6주차에 별도로 학습한 분류 모델(yolo11n-cls, "
         "top-1 0.913)이 탐지 영역을 잘라 수행함. 시간에 따른 전환 판별은 학습·검증하지 않음.")

set_text(find_par("원본·교사 가중치와 데이터 경로는"),
         "원본·교사 가중치와 데이터 경로는 Google Drive의 aihub_ped_kick_yolo 프로젝트 안에서 관리함. 신호 상태 분류 모델은 "
         "Google Drive의 aihub_ped_kick_yolo/runs_server/signal_state_cls에 보관함. 전체 이미지와 교사 PT는 최종 배포 "
         "폴더에 포함되지 않음.")
d.save(dst)
print("saved", dst)
