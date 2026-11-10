"""Format evaluation and data audit JSON as a Korean delivery note."""
import argparse
import json
from pathlib import Path


def fmt(v):
    return f"{v:.3f}" if isinstance(v, (int, float)) else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evaluation", type=Path)
    ap.add_argument("counts", type=Path)
    ap.add_argument("audit", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    ev = json.loads(a.evaluation.read_text(encoding="utf-8"))
    counts = json.loads(a.counts.read_text(encoding="utf-8"))
    audit = json.loads(a.audit.read_text(encoding="utf-8"))
    lines = [
        "# 단일 PT 학습·검증 결과",
        "",
        "## 결과 파일",
        "",
        "- 파일: `singlept_10class_best.pt` (Google Drive의 `aihub_ped_kick_yolo/runs_server/seg10_singlept_pseudo_v1/`)",
        "- 구조: YOLO11n-seg 체크포인트 한 개. 추론에서는 segmentation mask를 사용하지 않고 10개 클래스의 bounding box만 출력합니다.",
        "- 클래스 순서: person, bicycle, scooter, motorcycle, car, bus, other_vehicle, obstacle, stairs, traffic_light",
        "",
        "## 학습 데이터 준비",
        "",
        f"- 학습 이미지: {audit['unique_ready_images']:,}장, 반복 목록 {audit['ready_train_list_lines']:,}줄",
        f"- 614 장치 박스로 교체: {counts['614_scooter_reboxing'].get('matched', 0) + counts['614_scooter_reboxing'].get('crop_matched', 0):,}개",
        f"- 자동 재박스 미해결: {counts['614_scooter_reboxing'].get('unresolved', 0):,}개 / {audit['excluded_unresolved_614_images']:,}장 제외",
        f"- 라벨 형식 검사: 잘못된 줄 {len(audit['invalid_label_rows']):,}개",
        "- 학습은 조기 종료 조건으로 17회차에 끝났고, 최적 체크포인트는 9회차입니다.",
        "- 자동 라벨 검수 예시와 614 재박스 CSV는 `singlept_review_bundle.tar`에 있습니다.",
        "",
        "## 검증 결과 (박스 mAP)",
        "",
        ev.get("note", ""),
        "",
    ]
    labels = {
        "189_full": "189 전체 클래스 검증",
        "188_traffic_light": "188 신호등 검증",
        "roboflow_scooter_device": "Roboflow 킥보드 장치 검증",
        "roboflow_traffic_light": "Roboflow 신호등 검증",
    }
    for key, title in labels.items():
        entry = ev["sets"].get(key, {})
        lines += [f"### {title} ({entry.get('images', 0):,}장)", "",
                  "| 모델 | mAP50 | mAP50–95 |", "|---|---:|---:|"]
        for result in entry.get("results", []):
            lines.append(f"| {result['model']} | {fmt(result['mAP50'])} | {fmt(result['mAP50_95'])} |")
        if key == "189_full" and entry.get("results"):
            old = next((r for r in entry["results"] if r["model"] == "original"), None)
            new = next((r for r in entry["results"] if r["model"] == "single_pt"), None)
            if old and new:
                lines += ["", "클래스별 mAP50 비교:", "", "| 클래스 | 기존 PT | 단일 PT |", "|---|---:|---:|"]
                for name in old.get("per_class", {}):
                    lines.append(f"| {name} | {fmt(old['per_class'][name]['mAP50'])} | {fmt(new.get('per_class', {}).get(name, {}).get('mAP50'))} |")
        lines.append("")
    lines += [
        "## 실행 예시",
        "",
        "```powershell",
        "python .\\infer_singlept.py .\\singlept_10class_best.pt \"C:\\images\" --save \"C:\\results\" --conf 0.25",
        "```",
        "",
        "결과 폴더에 상자가 그려진 이미지와 `detections.json`이 생성됩니다. JSON 좌표는 픽셀 기준 `[왼쪽, 위, 오른쪽, 아래]`입니다.",
        "",
        "## 해석할 때 주의할 점",
        "",
        "- 교사 모델의 자동 라벨은 초안입니다. 함께 제공한 검수 그림을 눈으로 확인하고, 필요하면 CSV의 미해결 614 상자를 직접 수정해야 합니다.",
        "- 614의 남은 440개 상자가 든 380개 이미지는 킥보드가 배경으로 학습되지 않도록 이번 학습 목록에서 제외했습니다.",
        "- 614 검증 상자는 탑승자까지 포함하는 기준이라 장치만 감싸는 새 모델의 박스 mAP와 직접 비교하지 않았습니다.",
        "",
    ]
    a.out.write_text("\n".join(lines), encoding="utf-8")
    print(a.out, flush=True)


if __name__ == "__main__":
    main()
