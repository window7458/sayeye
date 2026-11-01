# g1_e2e_10clips — E2E 채점 (영상 10편, 9.1분)

## 요약

| 항목 | 값 |
|---|---|
| 정답 경고 | 23개 → 맞힌 것(PDR, 2 s 앞 허용) **3/23** |
| 트리거 이벤트 (분배기 통과) | 33개 = 정탐 3 · 오탐 15 · 중립 15 · 오탐/분 1.65 |
| 즉시 경고 재생 | 32/33 · 지연 중앙 0.06 s |
| VLM 호출 | 33회 · 호출 시간 중앙 1.51 s |
| VLM "위험" 답 | 전체 4/33 |
| 설명 재생 | 4/33 · 지연 중앙 3.62 s |
| 인식 프레임당 (편별 중앙값) | 18.8–26.8 ms |
| 프레임 지연 최대 (편별) | 0.40–2.38 s |

## G2 — VLM 위험 걸러내기

| 트리거 판정 | 이벤트 | VLM "위험" (설명 감) | VLM "위험 아님" (설명 안 함) |
|---|---|---|---|
| 정탐 (말해야 함) | 3 | 0 | **3** ← 놓침 |
| 오탐 (말하면 안 됨) | 15 | **1** ← 못 거름 | 14 ← 걸러냄 |
| 중립 | 15 | 3 | 12 |

정탐에서 VLM 내용: 대상 맞음 3/3 · 움직임 맞음 1/3

## 이벤트별

| 영상 | 시각 | 트리거 | 판정 | 경고 | VLM (위험 · 대상 · 움직임 · 시간) | 설명 |
|---|---|---|---|---|---|---|
| c01 | 26.53 | S1 car #585 | 중립 | 재생 0.05s | 위험 아님 · other_vehicle · approaching · 1.60s | 위험 아님→안 함 |
| c02 | 40.07 | S1 motorcycle #247 | 오탐 | 재생 0.06s | 위험 아님 · parked_bicycle · static · 1.59s | 위험 아님→안 함 |
| c02 | 71.69 | S1 motorcycle #494 | 오탐 | 재생 0.06s | 위험 아님 · parked_bicycle · static · 1.56s | 위험 아님→안 함 |
| c02 | 133.69 | S1 motorcycle #1339 | 중립 | 재생 0.07s | 위험 아님 · motorcycle · approaching · 1.59s | 위험 아님→안 함 |
| c03 | 53.02 | S2 obstacle #473 | 오탐 | 재생 0.06s | 위험 아님 · tree · static · 1.57s | 위험 아님→안 함 |
| c04 | 7.53 | S1 car #85 | 오탐 | 재생 0.06s | 위험 아님 · car · approaching · 1.56s | 위험 아님→안 함 |
| c04 | 9.87 | S1 car #98 | 오탐 | 재생 0.40s | 위험 아님 · car · approaching · 1.49s | 위험 아님→안 함 |
| c04 | 16.27 | S2 obstacle #196 | 오탐 | 재생 0.07s | 위험 아님 · car · static · 1.47s | 위험 아님→안 함 |
| c04 | 16.40 | S1 car #182 | 오탐 | 재생 0.82s | 위험 아님 · car · static · 1.44s | 위험 아님→안 함 |
| c04 | 31.33 | S1 car #639 | 오탐 | 재생 0.05s | 위험 아님 · car · static · 1.46s | 위험 아님→안 함 |
| c04 | 32.67 | S1 car #670 | 오탐 | 재생 0.32s | 위험 아님 · motorcycle · approaching · 1.51s | 위험 아님→안 함 |
| c04 | 35.13 | S2 obstacle #737 | 오탐 | 재생 0.46s | 위험 아님 · sign · static · 1.47s | 위험 아님→안 함 |
| c05 | 2.20 | S2 obstacle #3 | 중립 | 재생 0.45s | 위험 아님 · pole · static · 1.26s | 위험 아님→안 함 |
| c05 | 2.80 | S2 obstacle #231 | 중립 | 재생 0.80s | 위험 · tree · static · 1.23s | 재생 4.53s |
| c05 | 10.61 | S1 car #801 | 오탐 | 재생 1.55s | 위험 아님 · car · static · 1.45s | 위험 아님→안 함 |
| c05 | 11.08 | S2 obstacle #855 | 정탐 | 늦어서 버림 | 위험 아님 · scooter · static · 1.51s | 위험 아님→안 함 |
| c06 | 2.27 | S2 obstacle #2 | 중립 | 재생 0.06s | 위험 · traffic_light · static · 1.34s | 재생 3.62s |
| c06 | 8.01 | S1 car #62 | 중립 | 재생 0.16s | 위험 아님 · bus · approaching · 1.51s | 위험 아님→안 함 |
| c06 | 14.81 | S1 car #262 | 중립 | 재생 0.05s | 위험 아님 · car · static · 1.49s | 위험 아님→안 함 |
| c06 | 22.09 | S2 obstacle #458 | 중립 | 재생 0.05s | 위험 아님 · person · static · 1.50s | 위험 아님→안 함 |
| c06 | 29.16 | S1 bicycle #581 | 중립 | 재생 0.05s | 위험 아님 · bicycle · static · 1.53s | 위험 아님→안 함 |
| c06 | 32.70 | S1 car #648 | 중립 | 재생 0.04s | 위험 아님 · car · approaching · 1.53s | 위험 아님→안 함 |
| c06 | 35.87 | S2 obstacle #637 | 중립 | 재생 0.04s | 위험 아님 · traffic_light · static · 1.52s | 위험 아님→안 함 |
| c06 | 45.28 | S3 traffic_light #897 | 정탐 | 재생 0.05s | 위험 아님 · traffic_light · red · 1.55s | 위험 아님→안 함 |
| c06 | 51.35 | S3 traffic_light #583 | 중립 | 재생 0.05s | 위험 아님 · car · approaching · 1.52s | 위험 아님→안 함 |
| c07 | 6.61 | S2 obstacle #36 | 오탐 | 재생 0.06s | 위험 아님 · traffic_light · static · 1.52s | 위험 아님→안 함 |
| c07 | 23.22 | S3 traffic_light #62 | 정탐 | 재생 0.06s | 위험 아님 · traffic_light · red · 1.52s | 위험 아님→안 함 |
| c09 | 1.13 | S1 motorcycle #10 | 오탐 | 재생 0.16s | 위험 · scooter · approaching · 1.31s | 재생 1.49s |
| c09 | 3.07 | S2 obstacle #15 | 오탐 | 재생 0.27s | 위험 아님 · scooter · static · 1.32s | 위험 아님→안 함 |
| c09 | 11.33 | S2 obstacle #96 | 중립 | 재생 0.05s | 위험 아님 · scooter · static · 1.50s | 위험 아님→안 함 |
| c09 | 23.00 | S2 obstacle #285 | 중립 | 재생 0.05s | 위험 아님 · parked_scooter · static · 1.53s | 위험 아님→안 함 |
| c09 | 28.20 | S1 motorcycle #482 | 오탐 | 재생 0.06s | 위험 아님 · person · static · 1.45s | 위험 아님→안 함 |
| c09 | 34.33 | S1 motorcycle #621 | 중립 | 재생 0.04s | 위험 · scooter · approaching · 1.54s | 재생 1.63s |
