# 다음 불 우회·조준 PPO 2개 종료 기록

2026년 12월 6일 KST에 사용자 요청으로 **소방 · 다음 불 우회·조준 · 단계별 PPO**와 **소방 · 다음 불 우회·조준 · 전체 배치 PPO**를 종료했다. 두 실행 모두 20,807,680스텝의 넓은 레일 여러 곳 우회 PPO 최고 체크포인트에서 가중치와 옵티마이저를 이어받았다. 마지막 학습 업데이트와 재개에 필요한 환경 상태를 보존했다. 두 실행은 웹 대시보드에서 제거했다. 같은 날 웹에서 함께 내린 앞선 두 실험의 결과는 별도 문서에 있다. [넓은 레일 우회·복구 PPO 종료 기록](fire_wide_rail_stopped_analysis.md)

| 실험 | 마지막 학습 체크포인트 | 추가 학습 스텝 | 학습 에피소드 | 완료 검증 | 최고 완전 진압 | 마지막 완전 진압 |
|---|---:|---:|---:|---:|---|---|
| 단계별 PPO | 21,684,224 | 876,544 | 3,345회 | 26회 | 29/30 · 20,840,448스텝 | 20/30 · 21,659,648스텝 |
| 전체 배치 PPO | 21,696,512 | 888,832 | 3,007회 | 27회 | 29/30 · 21,069,824스텝 | 25/30 · 21,692,416스텝 |

## 환경과 보상

- 20×16m 창고에서 가로·세로 3줄의 천장 레일을 사용했다. 단절 폭은 1.4m, 물탱크는 42L였다. 단계별 학습은 화재 2곳과 단절 1곳에서 시작해 화재 3곳과 단절 1~2곳을 거쳤다. 마지막 단계와 전체 배치 학습은 화재 1~5곳, 단절 1~3곳, 장애물 유무를 섞었다.
- 동일한 고정 배치 30개를 32,768 학습 스텝마다 검증했다. 단계별 초반 승급에는 별도 검증 12개를 사용했다. 단계별 PPO는 1단계에서 12/12를 두 번, 2단계에서 10/12를 두 번 달성해 20,938,752스텝에 3단계로 올라갔다.
- 첫 불을 끌 때까지 기존 접근·조준·재조준 보상을 썼다. 첫 진압 뒤 다음 목표에는 실제 레일을 따라가는 우회 거리가 줄어든 만큼 0.65를 곱하고, 분사 위치 근처에서 현재 불의 예상 적중률이 올라간 만큼 2.0을 곱했다. 두 항목 모두 값이 악화되면 감점된다. 다음 불에 유효 분사가 0.10L 누적되면 그 불에 한 번 +0.50점을 줬다.
- 화재 한 곳을 끄면 +6점, 완전 진압은 +32점이다. 단절 진입 시도당 −0.15점, 빗나간 물 −0.30점/L, 천장에 닿은 물 추가 −0.40점/L를 적용했다. 요청한 분사의 예상 적중률이 10% 미만이면 차단했다. 레일 이동과 노즐 행동은 정책이 직접 결정했다.

[다음 불 보상 구현](../simulation/fire_warehouse_transition.py) · [레일 거리 계산](../simulation/fire_warehouse_damaged_rails.py) · [창고 공통 보상](../simulation/fire_warehouse.py)

## 종료 시점 분석

| 마지막 완료 검증 | 열린 배치 | 장애물 뒤 | 물 적중률 | 평균 사용량 | 평균 빗나감 | 첫 진압 후 시간 초과 | 평균 단절 진입 시도 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 단계별 | 13/15 | 3/10 | 44.6% | 7.42L | 4.28L | 9/30 | 212.3회 |
| 전체 배치 | 15/15 | 5/10 | 44.4% | 8.44L | 4.49L | 4/30 | 132.3회 |

- **단계별 PPO**는 3단계에서 최고 27/30, 마지막 20/30이었다. 마지막 실패 10건 중 9건은 첫 불을 끈 뒤 시간 초과됐다. 고정 배치 29번은 26회 검증에서 모두 실패했다. 마지막 배치 18번과 29번은 각각 단절 진입을 1,185회, 1,077회 반복했다.
- **전체 배치 PPO**는 같은 26개 학습 지점의 고정 배치에서 평균 완전 진압률 **89.5%**, 단계별 PPO는 **83.6%**였다. 전체 배치는 평균 단절 진입 시도도 **69.2회**로 단계별의 **113.2회**보다 적었다. 전체 배치도 30번 배치에서 27회 모두 실패했다. 마지막 검증의 30번은 첫 불을 0.60초에 끄고 4곳을 남겼으며, 물 35.81L가 남은 상태에서 단절 진입을 991회 시도했다.
- 두 실행 모두 마지막 검증에서 물 고갈이 0건이었다. 다음 불 전환 보상으로 일부 배치의 진압과 물 효율은 개선됐지만, 레일 끝을 벗어나야 하는 특정 배치의 시간 초과는 계속됐다. 후속 PPO는 후진으로 교차점에 접근한 진전과 교차점에서 실제 우회 방향으로 진입한 동작에 각각 보상을 추가했다.

## 보존한 자료

[검증 그래프 PNG](../../runs/archives/fire_next_fire_transition_stopped_2026_12_06/validation_history.png) · [SVG](../../runs/archives/fire_next_fire_transition_stopped_2026_12_06/validation_history.svg) · [전체 검증 53회 CSV](../../runs/archives/fire_next_fire_transition_stopped_2026_12_06/validation_history.csv)

| 실험 | 종료 체크포인트 | 최고 체크포인트 | 마지막 검증 | 학습 기록 |
|---|---|---|---|---|
| 단계별 | [latest](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_curriculum/ppo/latest/metadata.json) | [1단계](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_curriculum/ppo/best_stage_1_3x3/metadata.json) · [2단계](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_curriculum/ppo/best_stage_2_3x3/metadata.json) · [3단계](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_curriculum/ppo/best_stage_3_3x3/metadata.json) | [21,659,648스텝](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_curriculum/ppo/validation_21659648.json) | [업데이트](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_curriculum/ppo/metrics.csv) · [에피소드](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_curriculum/ppo/episodes.csv) |
| 전체 배치 | [latest](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_unified/ppo/latest/metadata.json) | [best](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_unified/ppo/best_stage_1_3x3/metadata.json) | [21,692,416스텝](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_unified/ppo/validation_21692416.json) | [업데이트](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_unified/ppo/metrics.csv) · [에피소드](../../runs/experiments/fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_unified/ppo/episodes.csv) |
