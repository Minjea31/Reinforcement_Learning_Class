# 물 적중률이 낮은 소방 PPO 7개 종료 기록

2026-12-04 23:10 KST 기준. 사진에 지정된 7개 모델을 종료했으며 최종 체크포인트와 로컬 기록을 보존했다. 이후 해당 웹 항목 7개가 목록에서 삭제된 것을 확인했다.

**종료 이유는 낮은 물 적중률과 큰 물 낭비다.** 30개 고정 검증에서 불을 모두 끈 에피소드도 물 효율 기준에 포함했다. 최근 지표는 각 모델의 마지막 완료 검증 10회를 사용했다. 물 적중률은 물을 사용한 에피소드마다 (사용량 − 빗나간 양) ÷ 사용량을 계산한 뒤 평균했다. 물 사용량과 빗나간 양은 300개 에피소드 전체의 평균이다.

| 소방 PPO 실험 | 체크포인트 스텝 | 마지막 진압 | 최근 진압 | 물 적중률 | 사용량 | 빗나간 물 |
|---|---:|---:|---:|---:|---:|---:|
| 레일 접근·조준 · 전체 배치 PPO | 29,343,744 | 29/30 | 296/300 | 31.7% | 10.41 L | 7.29 L |
| 레일 접근·조준 · 단계별 PPO | 28,725,248 | 27/30 | 286/300 | 26.2% | 14.13 L | 10.64 L |
| 예상 적중률 입력 · 단계별 PPO | 19,601,408 | 28/30 | 289/300 | 29.8% | 11.22 L | 8.13 L |
| 예상 적중률 입력 · 전체 배치 PPO | 19,963,904 | 30/30 | 300/300 | 35.3% | 9.23 L | 6.08 L |
| 빗나감·천장 감점 강화 · 단계별 PPO | 19,939,328 | 29/30 | 299/300 | 31.4% | 9.34 L | 6.49 L |
| 빗나감 −0.35 · 단계별 PPO | 19,607,552 | 30/30 | 297/300 | 32.9% | 10.02 L | 6.95 L |
| 빗나감 −0.35 · 전체 배치 PPO | 19,746,816 | 29/30 | 298/300 | 28.9% | 12.83 L | 9.26 L |

![최근 물 적중률과 미적중량](../../runs/archives/fire_low_hit_stopped_2026_12_04/water_efficiency.png)

## 같은 스텝에서의 비교

18,546,688~18,841,600스텝에 공통으로 수행한 10회 검증을 비교했다. 최종 단계의 단계별 모델과 전체 배치 모델 검증은 동일하게 3×3 레일의 창고 배치를 강제한다. 모든 검증은 화재가 1~5곳 있는 동일 고정 배치 30개씩을 사용했다.

| 실험 | 완전 진압 | 평균 물 적중률 | 평균 빗나간 물 |
|---|---:|---:|---:|
| 레일 접근·조준 · 전체 배치 PPO | 280/300 | 27.0% | 10.40 L |
| 레일 접근·조준 · 단계별 PPO | 288/300 | 27.1% | 10.43 L |
| 예상 적중률 입력 · 단계별 PPO | 297/300 | 29.9% | 8.49 L |
| 예상 적중률 입력 · 전체 배치 PPO | 298/300 | 33.0% | 6.36 L |
| 빗나감·천장 감점 강화 · 단계별 PPO | 300/300 | 31.4% | 6.58 L |
| 빗나감 −0.35 · 단계별 PPO | 300/300 | 31.2% | 7.15 L |
| 빗나감 −0.35 · 전체 배치 PPO | 294/300 | 30.3% | 8.11 L |
| 비교 기준 · 10% 분사 제한 + 벽 감점 · 전체 배치 PPO | 300/300 | 53.6% | 2.52 L |

## 실험별 보상 설정

- **공통**으로 불 세기 감소·확산 억제, 불 한 곳 진압 +6점, 완전 진압 +32점, 물 사용 −0.025점/L, 시간 −0.004점/스텝을 썼다. 새 목표로 전환할 때까지 가장 많이 줄인 경로 거리의 개선분에 0.65, 사선이 열린 상태에서 분사 위치 근처의 조준 오차 개선분에 1.2를 곱했다. [창고 보상](../simulation/fire_warehouse.py) · [접근·조준 보상](../simulation/fire_warehouse_route.py)
- **레일 접근·조준**은 빗나간 물에 −0.25점/L을 줬다. **예상 적중률 입력**은 이 비용에 천장 충돌 추가 −0.20점/L를 더했고, 약·중·강 압력별 예상 적중률 세 값을 관측에 넣었다.
- **빗나감·천장 감점 강화**의 비용은 빗나간 물 −0.30점/L와 천장 추가 −0.40점/L이었다. **빗나감 −0.35** 두 실행은 빗나간 물 −0.35점/L와 천장 추가 −0.40점/L이었다. 이 7개 실험의 분사는 예상 적중률에 따른 차단 없이 실행했다. [예상 적중률과 감점 코드](../simulation/fire_warehouse_spray_preview.py)

## 마지막 체크포인트와 검증 원본

### 레일 접근·조준 · 전체 배치 PPO

마지막 검증 29,327,360스텝의 적중률은 30.1%였다. 최근 10회에서 296/300회 완전 진압했고, 시간 초과 0건과 물 고갈 4건이 있었다. 해당 학습 조건에서 완전 진압률이 가장 높았던 검증은 5,177,344스텝이었다.

[마지막 검증](../../runs/experiments/fire_warehouse_route_unified/ppo/validation_29327360.json) · [최고 진압 검증](../../runs/experiments/fire_warehouse_route_unified/ppo/validation_5177344.json) · [종료 체크포인트](../../runs/experiments/fire_warehouse_route_unified/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_warehouse_route_unified/ppo/best_stage_1_3x3/metadata.json) · [학습 로그](../../runs/experiments/fire_warehouse_route_unified/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_warehouse_route_unified/ppo/episodes.csv)

### 레일 접근·조준 · 단계별 PPO

마지막 검증 28,704,768스텝의 적중률은 25.4%였다. 최근 10회에서 286/300회 완전 진압했고, 시간 초과 0건과 물 고갈 14건이 있었다. 해당 학습 조건에서 완전 진압률이 가장 높았던 검증은 15,040,512스텝이었다.

[마지막 검증](../../runs/experiments/fire_warehouse_route_curriculum/ppo/validation_28704768.json) · [최고 진압 검증](../../runs/experiments/fire_warehouse_route_curriculum/ppo/validation_15040512.json) · [종료 체크포인트](../../runs/experiments/fire_warehouse_route_curriculum/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_warehouse_route_curriculum/ppo/best_stage_5_3x3/metadata.json) · [학습 로그](../../runs/experiments/fire_warehouse_route_curriculum/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_warehouse_route_curriculum/ppo/episodes.csv)

### 예상 적중률 입력 · 단계별 PPO

마지막 검증 19,595,264스텝의 적중률은 28.6%였다. 최근 10회에서 289/300회 완전 진압했고, 시간 초과 3건과 물 고갈 8건이 있었다. 해당 학습 조건에서 완전 진압률이 가장 높았던 검증은 13,139,968스텝이었다.
최근 10회의 에피소드당 천장 충돌량은 평균 0.35L였다.

[마지막 검증](../../runs/experiments/fire_warehouse_route_preview_curriculum/ppo/validation_19595264.json) · [최고 진압 검증](../../runs/experiments/fire_warehouse_route_preview_curriculum/ppo/validation_13139968.json) · [종료 체크포인트](../../runs/experiments/fire_warehouse_route_preview_curriculum/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_warehouse_route_preview_curriculum/ppo/best_stage_5_3x3/metadata.json) · [학습 로그](../../runs/experiments/fire_warehouse_route_preview_curriculum/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_warehouse_route_preview_curriculum/ppo/episodes.csv)

### 예상 적중률 입력 · 전체 배치 PPO

마지막 검증 19,955,712스텝의 적중률은 35.5%였다. 최근 10회에서 300/300회 완전 진압했고, 시간 초과 0건과 물 고갈 0건이 있었다. 해당 학습 조건에서 완전 진압률이 가장 높았던 검증은 14,090,240스텝이었다.
최근 10회의 에피소드당 천장 충돌량은 평균 0.47L였다.

[마지막 검증](../../runs/experiments/fire_warehouse_route_preview_unified/ppo/validation_19955712.json) · [최고 진압 검증](../../runs/experiments/fire_warehouse_route_preview_unified/ppo/validation_14090240.json) · [종료 체크포인트](../../runs/experiments/fire_warehouse_route_preview_unified/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_warehouse_route_preview_unified/ppo/best_stage_1_3x3/metadata.json) · [학습 로그](../../runs/experiments/fire_warehouse_route_preview_unified/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_warehouse_route_preview_unified/ppo/episodes.csv)

### 빗나감·천장 감점 강화 · 단계별 PPO

마지막 검증 19,922,944스텝의 적중률은 31.0%였다. 최근 10회에서 299/300회 완전 진압했고, 시간 초과 0건과 물 고갈 1건이 있었다. 해당 학습 조건에서 완전 진압률이 가장 높았던 검증은 11,599,872스텝이었다.
최근 10회의 에피소드당 천장 충돌량은 평균 0.77L였다.

[마지막 검증](../../runs/experiments/fire_warehouse_route_preview_conservation_curriculum/ppo/validation_19922944.json) · [최고 진압 검증](../../runs/experiments/fire_warehouse_route_preview_conservation_curriculum/ppo/validation_11599872.json) · [종료 체크포인트](../../runs/experiments/fire_warehouse_route_preview_conservation_curriculum/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_warehouse_route_preview_conservation_curriculum/ppo/best_stage_5_3x3/metadata.json) · [학습 로그](../../runs/experiments/fire_warehouse_route_preview_conservation_curriculum/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_warehouse_route_preview_conservation_curriculum/ppo/episodes.csv)

### 빗나감 −0.35 · 단계별 PPO

마지막 검증 19,595,264스텝의 적중률은 33.6%였다. 최근 10회에서 297/300회 완전 진압했고, 시간 초과 0건과 물 고갈 3건이 있었다. 해당 학습 조건에서 완전 진압률이 가장 높았던 검증은 18,219,008스텝이었다.
최근 10회의 에피소드당 천장 충돌량은 평균 1.09L였다.

[마지막 검증](../../runs/experiments/fire_warehouse_route_preview_miss35_curriculum/ppo/validation_19595264.json) · [최고 진압 검증](../../runs/experiments/fire_warehouse_route_preview_miss35_curriculum/ppo/validation_18219008.json) · [종료 체크포인트](../../runs/experiments/fire_warehouse_route_preview_miss35_curriculum/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_warehouse_route_preview_miss35_curriculum/ppo/best_stage_5_3x3/metadata.json) · [학습 로그](../../runs/experiments/fire_warehouse_route_preview_miss35_curriculum/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_warehouse_route_preview_miss35_curriculum/ppo/episodes.csv)

### 빗나감 −0.35 · 전체 배치 PPO

마지막 검증 19,726,336스텝의 적중률은 28.2%였다. 최근 10회에서 298/300회 완전 진압했고, 시간 초과 0건과 물 고갈 2건이 있었다. 해당 학습 조건에서 완전 진압률이 가장 높았던 검증은 19,693,568스텝이었다.
최근 10회의 에피소드당 천장 충돌량은 평균 0.88L였다.

[마지막 검증](../../runs/experiments/fire_warehouse_route_preview_miss35_unified/ppo/validation_19726336.json) · [최고 진압 검증](../../runs/experiments/fire_warehouse_route_preview_miss35_unified/ppo/validation_19693568.json) · [종료 체크포인트](../../runs/experiments/fire_warehouse_route_preview_miss35_unified/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_warehouse_route_preview_miss35_unified/ppo/best_stage_1_3x3/metadata.json) · [학습 로그](../../runs/experiments/fire_warehouse_route_preview_miss35_unified/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_warehouse_route_preview_miss35_unified/ppo/episodes.csv)
