# 넓은 레일 단절 소방 PPO 2개 종료 기록

2026년 12월 5일 KST에 **넓게 끊어진 레일 여러 곳 우회 PPO**와 **넓은 레일 단절 우회·적중 복구 PPO**를 종료했다. 두 정책 모두 고정 검증 30개 중 29개를 완전 진압한 체크포인트를 남겼다. 이후 성능이 내려갔고, 최신 검증에서는 둘 다 22개를 진압했다. 종료 시점의 가중치·옵티마이저·환경 상태와 최고 체크포인트를 보존했다.

2026년 12월 6일 KST에 두 실험을 웹 대시보드에서 제거했다.

| 실험 | 출발 체크포인트 | 종료 스텝 | 완료한 검증 | 최고 검증 | 종료 시 마지막 완료 검증 | 최근 8회 평균 |
|---|---:|---:|---:|---|---|---:|
| 넓게 끊어진 레일 여러 곳 우회 · 전체 배치 PPO | 15,273,984 | 21,889,024 | 202회 | 20,807,680스텝 · 29/30 | 21,889,024스텝 · 22/30 | 77.1% |
| 넓은 레일 단절 · 우회·적중 복구 PPO | 15,597,568 | 19,718,144 | 125회 | 18,350,080스텝 · 29/30 | 19,693,568스텝 · 22/30 | 67.1% |

두 실험은 20×16m 창고, 가로·세로 3줄 천장 레일, 폭 1.4m의 임의 단절 1~3곳, 최대 5곳에서 발생하는 화재를 사용했다. 전체 배치를 섞어 학습했다. 검증은 32,768 학습 스텝마다 열린 배치 15개, 장애물이 있는 배치 15개를 평가했다. 물 적중률은 실제 분사한 에피소드의 적중률 평균이고, 나머지 물 사용 지표는 전체 평가 에피소드의 평균이다.

## 보상 설계

| 항목 | 공통 보상 또는 환경 조건 |
|---|---|
| 화재 세기 | 분사로 감소한 화재 세기에 8을 곱해 가점. 번져서 새로 점화된 패치당 1.36점 감점 |
| 진압 | 화재 한 곳 진압 +6점, 전부 진압 +32점. 물 고갈로 실패 종료 시 −8점 |
| 레일과 조준 | 현재 불의 분사 위치까지 우회 거리의 최고 기록을 줄인 만큼 0.65배 가점. 분사 위치 근처에서 사선이 열리고 조준 오차의 최고 기록을 줄이면 1.2배 가점 |
| 레일 감점 | 끊어진 구간 진입 시도당 −0.15점. 레일 밖 방향 입력에도 감점 |
| 물과 시간 | 사용한 물 −0.025점/L, 빗나간 물 −0.30점/L, 천장에 닿은 물 추가 −0.40점/L, 시간 −0.004점/스텝 |
| 분사 제한 | 요청한 압력의 예상 적중률이 10% 미만이면 분사를 차단. 차단량은 실제 사용한 물과 별도로 기록 |

- **여러 곳 우회 PPO**는 분사가 10스텝 연속 차단된 뒤 25cm 이상 이동해 다시 목표 불을 맞힐 수 있는 자세가 되면 화재당 한 번 **+0.75점**을 줬다.
- **우회·적중 복구 PPO**는 최근 10스텝 중 8스텝 이상 레일 진입, 이동 방향 또는 분사가 막히고 현재 불에 분사할 수 없을 때 복구를 추적했다. 이후 끊어진 레일을 반영한 경로 거리를 25cm 줄이면 **+0.25점**, 같은 불을 실제로 맞혀 세기를 낮추면 **+0.50점**을 각각 화재당 한 번 줬다.

[창고 보상](../simulation/fire_warehouse.py) · [경로·조준 보상](../simulation/fire_warehouse_route.py) · [분사와 재조준](../simulation/fire_warehouse_spray_preview.py) · [단절과 복구](../simulation/fire_warehouse_damaged_rails.py)

## 종료 판단

| 마지막 완료 검증 | 열린 배치 | 장애물 뒤 화재 | 물 적중률 | 사용한 물 | 빗나간 물 | 첫 진압 후 시간 초과 | 평균 단절 진입 시도 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 여러 곳 우회 | 13/15 | 4/10 | 43.9% | 7.57 L | 4.05 L | 8/30 | 114.6회 |
| 우회·적중 복구 | 14/15 | 4/10 | 44.9% | 9.10 L | 5.10 L | 6/30 | 193.8회 |

- **여러 곳 우회**는 최근 8회 중 마지막 5회가 22~23/30에 머물렀다. 마지막 검증의 실패 8건 모두 첫 불을 끈 뒤 시간 초과됐다. 18·29·30번에서는 레일 단절 진입 시도가 각각 1,184회, 1,081회, 1,172회였다. 30번은 첫 불을 끈 뒤 4곳이 남았고 물 35.35L를 남겼다.
- **우회·적중 복구**는 최근 17/30에서 22/30까지 회복했지만 최고 29/30 수준은 유지하지 못했다. 마지막 검증의 실패 8건 가운데 2건은 처음 불도 끄지 못했다. 최고 체크포인트에서도 실패했던 19번 배치는 마지막 검증에서 단절 진입을 1,126회 시도한 뒤 두 곳을 남겼다. 27번 등 단절 진입 시도 없이 시간 초과한 사례도 있었다. 이 사례들에서는 조준과 분사 차단 기록을 함께 살펴야 한다.
- 두 모델의 최근 8회 검증에서 물 고갈은 0건이었다. 기록상 우선 병목은 다음 화재까지 이동해 다시 분사하는 과정이었다. 정체 감지 조건이 충족되기 전까지 복구 보상이 주어지지 않은 점이 가능한 원인이다. 보상식의 인과 효과는 동일한 조건에서 별도 비교가 필요하다.
- 후속 보상은 첫 불을 끈 뒤 우회 거리와 예상 적중률의 변화에 매 스텝 가감점을 주고, 새 목표에 유효 분사가 0.10L 누적되면 한 번 +0.50점을 준다. 여러 곳 우회 실험의 최고 정책은 후속 단계별 PPO와 전체 배치 PPO의 공통 출발점으로 사용했다. 새 어블레이션은 같은 보상을 PPO·A2C·SAC에 적용해 시드 41에서 처음부터 학습한다.

## 그래프와 원본 기록

[최근 40회 검증 그래프 PNG](../../runs/archives/fire_wide_rail_stopped_2026_12_05/validation_history.png) · [SVG](../../runs/archives/fire_wide_rail_stopped_2026_12_05/validation_history.svg) · [전체 검증 327회 CSV](../../runs/archives/fire_wide_rail_stopped_2026_12_05/validation_history.csv)

| 실험 | 종료 체크포인트 | 최고 체크포인트 | 검증 원본 | 학습 로그 |
|---|---|---|---|---|
| 여러 곳 우회 | [latest](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_unified/ppo/latest/metadata.json) | [best](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_unified/ppo/best_stage_1_3x3/metadata.json) | [최고](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_unified/ppo/validation_20807680.json) · [마지막](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_unified/ppo/validation_21889024.json) | [업데이트](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_unified/ppo/metrics.csv) · [에피소드](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_unified/ppo/episodes.csv) |
| 우회·적중 복구 | [latest](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_recovery_unified/ppo/latest/metadata.json) | [best](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_recovery_unified/ppo/best_stage_1_3x3/metadata.json) | [최고](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_recovery_unified/ppo/validation_18350080.json) · [마지막](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_recovery_unified/ppo/validation_19693568.json) | [업데이트](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_recovery_unified/ppo/metrics.csv) · [에피소드](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_recovery_unified/ppo/episodes.csv) |
