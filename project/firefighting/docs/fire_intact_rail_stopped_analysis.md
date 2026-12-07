# 단절 없는 레일 소방 PPO 6개 종료 기록

2026년 12월 5일 KST. **훈련 환경의 레일에 단절이 없어서 종료했다.** 여섯 모델 모두 20×16m 창고와 가로·세로 3줄 레일을 사용했고, 학습 중 끊어진 구간을 보거나 다른 레일로 돌아갈 필요가 없었다. 최종 체크포인트를 검증했고 웹 목록에서도 여섯 항목을 삭제했다. 장애물과 분사 조건은 모델에 따라 달랐다. 아래 수치는 각 실행의 마지막 완료 검증 10회에서 집계했다. 검증은 같은 30개 고정 배치를 반복한다.

| 웹 실험명 | 최종 스텝 | 도달 단계 | 학습 에피소드 | 검증 횟수 | 마지막 진압 | 최고 진압 | 최근 10회 진압 | 적중률 | 사용량 | 빗나간 양 | 시간 초과 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 적중률 10% 분사 제한 · 단계별 PPO | 21,102,592 | 5단계 | 145,673 | 333 | 0/30 | 30/30 | 0/300 | 27.5% | 0.10 L | 0.07 L | 300 |
| 적중률 10% 분사 제한 · 전체 배치 PPO | 21,897,216 | 전체 배치 | 304,285 | 357 | 30/30 | 30/30 | 299/300 | 48.6% | 6.82 L | 3.39 L | 1 |
| 분사 차단 후 이동·재조준 · 단계별 PPO | 19,978,240 | 5단계 | 144,192 | 292 | 30/30 | 30/30 | 300/300 | 53.2% | 5.51 L | 2.55 L | 0 |
| 분사 차단 후 이동·재조준 · 전체 배치 PPO | 20,234,240 | 전체 배치 | 301,534 | 300 | 29/30 | 30/30 | 288/300 | 51.7% | 5.78 L | 2.81 L | 12 |
| 벽·장애물 분사 감점 · 단계별 PPO | 20,832,256 | 5단계 | 128,304 | 318 | 28/30 | 30/30 | 283/300 | 49.6% | 6.47 L | 3.15 L | 17 |
| 벽·장애물 분사 감점 · 전체 배치 PPO | 21,417,984 | 전체 배치 | 306,519 | 336 | 30/30 | 30/30 | 299/300 | 51.1% | 5.61 L | 2.62 L | 1 |

물 사용량과 빗나간 양은 모든 평가 에피소드의 평균이다. 물 적중률은 물을 실제로 쓴 에피소드별 적중률의 평균이다. 최근 검증에서 물 고갈은 여섯 실행 모두 0건이었다. 분사 제한 단계별 PPO는 마지막 구간에서 에피소드당 0.10L만 사용했고, 300회 모두 시간 초과였다. 물 사용량만 보면 절약으로 보일 수 있으니 완전 진압률과 함께 읽어야 한다.

[최근 검증 80회의 비교 그래프](../../runs/archives/fire_intact_rail_stopped_2026_12_05/validation_history.png) · [SVG](../../runs/archives/fire_intact_rail_stopped_2026_12_05/validation_history.svg) · [전체 검증 수치 CSV](../../runs/archives/fire_intact_rail_stopped_2026_12_05/validation_history.csv)

## 사용한 보상과 후속 실험

- 공통으로 실제 불 세기 감소와 확산 억제, 화재 한 곳 진압 +6점, 완전 진압 +32점을 사용했다. 물 사용 −0.025점/L, 빗나간 물 −0.30점/L, 천장에 닿은 물 추가 −0.40점/L, 시간 −0.004점/스텝을 적용했다. 경로 거리의 최고 개선분에는 0.65를, 분사 위치 근처에서 사선이 열렸을 때 조준 오차의 최고 개선분에는 1.2를 곱했다. 약·중·강 압력별 예상 적중률을 관측에 넣고, 요청한 압력의 예상 적중률이 10% 미만이면 분사를 차단했다.
- **분사 차단 후 이동·재조준** 두 모델은 10스텝 연속 차단 후 25cm 이상 이동해 목표에 다시 분사할 수 있으면 화재당 한 번 +0.75점을 받았다.
- **벽·장애물 분사 감점** 두 모델은 벽·장애물에 닿은 물에 추가 −0.20점/L을 받았다.
- 후속 비교의 공통 보상은 최근 300/300 완전 진압과 53.2% 적중률을 기록한 **분사 차단 후 이동·재조준 단계별 PPO**를 기준으로 삼는다. 새 실험에서는 레일 단절 상태를 관측에 포함하고 단절 진입을 −0.15점으로 감점한다. 최근 10스텝 중 8스텝 이상 막힌 뒤 실제 우회 거리를 25cm 줄이면 +0.25점, 목표 불에 맞혀 세기를 줄이면 +0.50점을 화재당 각각 한 번 준다. PPO·A2C·SAC 모두 같은 보상을 사용한다.

[창고 보상](../simulation/fire_warehouse.py) · [레일 접근·조준 보상](../simulation/fire_warehouse_route.py) · [분사 제한과 추가 보상](../simulation/fire_warehouse_spray_preview.py) · [단절 우회 보상](../simulation/fire_warehouse_damaged_rails.py)

## 체크포인트와 로그

| 실험 | 종료 체크포인트 | 마지막 검증 | 최고 검증 | 학습 기록 |
|---|---|---|---|---|
| 분사 제한 · 단계별 | [체크포인트](../../runs/experiments/fire_warehouse_route_preview_gate10_curriculum/ppo/latest/metadata.json) | [21,102,592](../../runs/experiments/fire_warehouse_route_preview_gate10_curriculum/ppo/validation_21102592.json) | [18,776,064](../../runs/experiments/fire_warehouse_route_preview_gate10_curriculum/ppo/validation_18776064.json) | [업데이트](../../runs/experiments/fire_warehouse_route_preview_gate10_curriculum/ppo/metrics.csv) · [에피소드](../../runs/experiments/fire_warehouse_route_preview_gate10_curriculum/ppo/episodes.csv) |
| 분사 제한 · 전체 배치 | [체크포인트](../../runs/experiments/fire_warehouse_route_preview_gate10_unified/ppo/latest/metadata.json) | [21,889,024](../../runs/experiments/fire_warehouse_route_preview_gate10_unified/ppo/validation_21889024.json) | [18,579,456](../../runs/experiments/fire_warehouse_route_preview_gate10_unified/ppo/validation_18579456.json) | [업데이트](../../runs/experiments/fire_warehouse_route_preview_gate10_unified/ppo/metrics.csv) · [에피소드](../../runs/experiments/fire_warehouse_route_preview_gate10_unified/ppo/episodes.csv) |
| 이동·재조준 · 단계별 | [체크포인트](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_curriculum/ppo/latest/metadata.json) | [19,955,712](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_curriculum/ppo/validation_19955712.json) | [18,055,168](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_curriculum/ppo/validation_18055168.json) | [업데이트](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_curriculum/ppo/metrics.csv) · [에피소드](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_curriculum/ppo/episodes.csv) |
| 이동·재조준 · 전체 배치 | [체크포인트](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_unified/ppo/latest/metadata.json) | [20,217,856](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_unified/ppo/validation_20217856.json) | [11,042,816](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_unified/ppo/validation_11042816.json) | [업데이트](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_unified/ppo/metrics.csv) · [에피소드](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_unified/ppo/episodes.csv) |
| 벽·장애물 감점 · 단계별 | [체크포인트](../../runs/experiments/fire_warehouse_route_preview_gate10_wall_curriculum/ppo/latest/metadata.json) | [20,807,680](../../runs/experiments/fire_warehouse_route_preview_gate10_wall_curriculum/ppo/validation_20807680.json) | [13,238,272](../../runs/experiments/fire_warehouse_route_preview_gate10_wall_curriculum/ppo/validation_13238272.json) | [업데이트](../../runs/experiments/fire_warehouse_route_preview_gate10_wall_curriculum/ppo/metrics.csv) · [에피소드](../../runs/experiments/fire_warehouse_route_preview_gate10_wall_curriculum/ppo/episodes.csv) |
| 벽·장애물 감점 · 전체 배치 | [체크포인트](../../runs/experiments/fire_warehouse_route_preview_gate10_wall_unified/ppo/latest/metadata.json) | [21,397,504](../../runs/experiments/fire_warehouse_route_preview_gate10_wall_unified/ppo/validation_21397504.json) | [12,451,840](../../runs/experiments/fire_warehouse_route_preview_gate10_wall_unified/ppo/validation_12451840.json) | [업데이트](../../runs/experiments/fire_warehouse_route_preview_gate10_wall_unified/ppo/metrics.csv) · [에피소드](../../runs/experiments/fire_warehouse_route_preview_gate10_wall_unified/ppo/episodes.csv) |
