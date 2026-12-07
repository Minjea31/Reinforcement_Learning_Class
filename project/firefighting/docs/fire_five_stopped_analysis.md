# 초기 소방 PPO 5개 종료 분석

2026-12-04 22:52 KST 기준. 사용자가 사진에서 지정한 다섯 실행을 종료했다. 저장 스텝과 종료 상태를 대조했고, 로컬 모델·검증·학습 로그를 보존했다. 이후 다섯 실행의 웹 항목을 삭제하고 목록에서 제거된 것을 확인했다.

공통으로 30개 고정 배치에서 PPO를 검증했다. 표의 최고·최근 수치는 종료 당시 단계와 레일 규격으로 필터링했다. 고정 배치를 반복 사용한 검증이며, 10×8m 공장과 20×16m 창고 사이에는 화재 수·시간·물 탱크 차이가 있다.

| 웹 실험 이름 | 저장 스텝 | 종료 단계 | 마지막 검증 | 최고 검증 | 최근 10회 |
|---|---:|---|---:|---:|---:|
| 소방 · 다음 화재 전환 · PPO | 44,564,480 | 전체 배치 | 9/30 | 10/30 | 81/300 |
| 소방 · 격자 레일 · 전체 배치 PPO | 53,160,960 | 전체 배치 | 0/30 | 10/30 | 0/300 |
| 소방 · 격자 레일 · 단계별 PPO | 51,691,520 | 3단계 | 0/30 | 10/30 | 0/300 |
| 소방 · 대형 물류창고 · 단계별 PPO | 24,223,744 | 2단계 | 0/30 | 3/30 | 0/300 |
| 소방 · 대형 물류창고 · 전체 배치 PPO | 26,650,624 | 전체 배치 | 0/30 | 2/30 | 5/300 |

![종료 전 완전 진압률 추이](../../runs/archives/fire_five_stopped_2026_12_04/validation_trends.png)

## 보상과 실험 조건

- **격자 레일 두 실행**은 10×8m 구역, 3×3 레일, 물 12L, 20초 제한을 썼다. 불 세기 감소량에는 8배 보상을 주고 새로 점화된 구역에는 구역당 −2.72점을 줬다. 조준·접근 잠재함수 차이, 레일에서 허용되지 않는 방향 입력 비용과 함께 물 사용 −0.09점/L, 시간 −0.009점/스텝, 완전 진압 +18점, 물 고갈 −5점을 썼다. [보상 코드](../simulation/fire_suppression.py)
- **다음 화재 전환**은 격자 PPO 체크포인트를 가져와 선반 장애물이 있는 공장에서 학습했다. 여러 불이 있는 학습 배치 중 일부는 한 곳을 진압한 상태로 시작했다. 남은 불의 사격 지점까지 이동·조준하는 잠재함수 차이와 진압·확산 보상의 0.5배를 더했고, 전환 후 실제로 끈 불에 곳당 +8점을 추가했다. 고정 평가는 모든 불이 켜진 상태에서 시작했다. [전환 보상](../simulation/fire_retarget.py) · [공장 환경](../simulation/fire_factory.py)
- **초기 대형 물류창고 두 실행**은 20×16m 구역, 종료 시 3×3 레일, 물 42L, 60초 제한을 썼다. 불 세기 감소, 확산 억제, 목표를 향한 최대 조준 진행도 개선을 보상했다. 불 한 곳 +6점, 완전 진압 +32점이었다. 물 사용 −0.025점/L, 빗나간 물 −0.25점/L, 시간 −0.004점/스텝, 물 고갈 −8점을 적용했다. [창고 보상 코드](../simulation/fire_warehouse.py)

## 모델별 종료 지표

### 소방 · 다음 화재 전환 · PPO

학습 에피소드 128,311회를 마쳤다. 마지막 평가는 44,564,480스텝, 현재 조건의 최고 평가는 37,289,984스텝이었다.
최근 평가의 실패는 시간 초과 193건, 물 고갈 26건이었다. 초기 화재 수별 완전 진압은 1곳 81/100, 2곳 0/100, 3곳 0/100이었다.
15,515,648스텝의 격자 PPO를 출발점으로 사용했다. 다중 화재 배치의 시간 초과 187건 중 107건은 첫 불을 끄기 전에, 80건은 한 곳 이상 끈 뒤에 발생했다.

[마지막 검증](../../runs/experiments/fire_grid_followup/ppo/validation_44564480.json) · [최고 검증](../../runs/experiments/fire_grid_followup/ppo/validation_37289984.json) · [종료 체크포인트](../../runs/experiments/fire_grid_followup/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_grid_followup/ppo/best_stage_3/metadata.json) · [학습 로그](../../runs/experiments/fire_grid_followup/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_grid_followup/ppo/episodes.csv)

### 소방 · 격자 레일 · 전체 배치 PPO

학습 에피소드 208,548회를 마쳤다. 마지막 평가는 53,149,696스텝, 현재 조건의 최고 평가는 17,711,104스텝이었다.
최근 평가의 실패는 물 고갈 300건이었다. 초기 화재 수별 완전 진압은 1곳 0/100, 2곳 0/100, 3곳 0/100이었다.
종료 조건에서 마지막 17회 검증이 연속 0/30이었다.

[마지막 검증](../../runs/experiments/fire_grid_unified/ppo/validation_53149696.json) · [최고 검증](../../runs/experiments/fire_grid_unified/ppo/validation_17711104.json) · [종료 체크포인트](../../runs/experiments/fire_grid_unified/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_grid_unified/ppo/best_stage_1/metadata.json) · [학습 로그](../../runs/experiments/fire_grid_unified/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_grid_unified/ppo/episodes.csv)

### 소방 · 격자 레일 · 단계별 PPO

학습 에피소드 186,487회를 마쳤다. 마지막 평가는 51,691,520스텝, 현재 조건의 최고 평가는 21,708,800스텝이었다.
최근 평가의 실패는 물 고갈 210건, 시간 초과 90건이었다. 초기 화재 수별 완전 진압은 1곳 0/100, 2곳 0/100, 3곳 0/100이었다.
종료 조건에서 마지막 1,729회 검증이 연속 0/30이었다.
이전 단계 통과는 1단계 98,304스텝 · 2단계 2,375,680스텝이었다.

[마지막 검증](../../runs/experiments/fire_grid_curriculum/ppo/validation_51691520.json) · [최고 검증](../../runs/experiments/fire_grid_curriculum/ppo/validation_21708800.json) · [종료 체크포인트](../../runs/experiments/fire_grid_curriculum/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_grid_curriculum/ppo/best_stage_3/metadata.json) · [학습 로그](../../runs/experiments/fire_grid_curriculum/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_grid_curriculum/ppo/episodes.csv)

### 소방 · 대형 물류창고 · 단계별 PPO

학습 에피소드 25,865회를 마쳤다. 마지막 평가는 24,215,552스텝, 현재 조건의 최고 평가는 10,125,312스텝이었다.
최근 평가의 실패는 물 고갈 291건, 시간 초과 9건이었다. 초기 화재 수별 완전 진압은 1곳 0/100, 2곳 0/100, 3곳 0/100이었다.
최근 평가에서 에피소드당 평균 41.55L를 썼고 그중 41.34L가 빗나갔다. 사용한 물의 99.5%가 유효하게 적중하지 않은 셈이다.
종료 조건에서 마지막 105회 검증이 연속 0/30이었다.
이전 1단계는 65,536스텝에 통과했다.

[마지막 검증](../../runs/experiments/fire_warehouse_curriculum/ppo/validation_24215552.json) · [최고 검증](../../runs/experiments/fire_warehouse_curriculum/ppo/validation_10125312.json) · [종료 체크포인트](../../runs/experiments/fire_warehouse_curriculum/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_warehouse_curriculum/ppo/best_stage_2_3x3/metadata.json) · [학습 로그](../../runs/experiments/fire_warehouse_curriculum/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_warehouse_curriculum/ppo/episodes.csv)

### 소방 · 대형 물류창고 · 전체 배치 PPO

학습 에피소드 67,000회를 마쳤다. 마지막 평가는 26,640,384스텝, 현재 조건의 최고 평가는 17,399,808스텝이었다.
최근 평가의 실패는 물 고갈 295건이었다. 초기 화재 수별 완전 진압은 1곳 5/60, 2곳 0/60, 3곳 0/60, 4곳 0/60, 5곳 0/60이었다.
최근 평가에서 에피소드당 평균 41.76L를 썼고 그중 38.48L가 빗나갔다. 사용한 물의 92.1%가 유효하게 적중하지 않은 셈이다.
종료 조건에서 마지막 3회 검증이 연속 0/30이었다.

[마지막 검증](../../runs/experiments/fire_warehouse_unified/ppo/validation_26640384.json) · [최고 검증](../../runs/experiments/fire_warehouse_unified/ppo/validation_17399808.json) · [종료 체크포인트](../../runs/experiments/fire_warehouse_unified/ppo/latest/metadata.json) · [최고 체크포인트](../../runs/experiments/fire_warehouse_unified/ppo/best_stage_1_3x3/metadata.json) · [학습 로그](../../runs/experiments/fire_warehouse_unified/ppo/metrics.csv) · [에피소드 기록](../../runs/experiments/fire_warehouse_unified/ppo/episodes.csv)

## 종료 판단

격자·초기 창고 네 실행에서는 물 고갈이 반복됐고 완전 진압이 드물었다. 다음 화재 전환 모델은 최근 검증에서 불 한 곳은 81/100을 진압했지만, 두 곳 이상은 0/200이었다. 다섯 실행은 사용자가 지정해 종료했으며, 보상 조건과 원본 기록을 후속 실험 비교 자료로 남겼다.
