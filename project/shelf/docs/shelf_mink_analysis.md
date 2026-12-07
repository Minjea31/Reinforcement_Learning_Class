# Mink 역기구학 책장 PPO·A2C 종료 보고서

2026년 12월 2일 02:46 KST에 **책장 · Mink 팔 제어 · 깊은 파지** 실험의 PPO와 A2C를 체크포인트 저장 후 종료했다. 두 모델 모두 1단계에서 마지막 수십 회의 검증 성공이 0건이었다. 책장 삽입 실험에 CPU를 배정하기 위해 이 두 학습을 종료했다.

## 실험 구성

- 한 팔이 1kg 물체를 잡아 들어 올린 뒤, 물체와 같은 색의 3×3 책장 칸에 놓는 과제다. PPO와 A2C는 각각 MuJoCo CPU 환경 하나에서 독립적으로 학습했다.
- 관측은 68개였다. 기본 상태 64개에 집게 양쪽 패드의 접촉력 2개, 실제 집게 벌림 1개, 테이블 낙하 후 복구 경과 시간 1개를 더했다. 정책의 연속 행동 7개는 집게 위치 변화 3개, 집게가 닫히는 축의 방향 변화 3개, 집게 벌림 변화 1개였다.
- Mink가 집게의 목표 위치와 방향을 관절 명령으로 변환했다. 관절 속도와 팔·책장 간격을 제한하고, 실제 관절은 PD 제어기로 움직였다. 집게 제어기는 양쪽 패드의 물체 접촉력이 0.5N을 초과한 뒤 접촉력 피드백으로 벌림을 조절했다. [Mink 제어 코드](../simulation/shelf_mink_ik.py) · [집게 제어 및 보상 코드](../simulation/shelf_cartesian.py)
- 두 모델 모두 rollout당 2,048스텝을 사용했다. PPO는 학습률 0.00003과 클립 범위 0.1을, A2C는 학습률 0.0001을 사용했다. 32,768스텝마다 고정 배치 18개를 결정론적으로 평가했다. 승급에는 연속 두 번 **15/18 이상**이 필요했다. [학습 설정](../../training/algorithms.py) · [검증 및 승급 코드](../training/shelf_worker.py)

## 보상과 1단계 성공 조건

에피소드에서 가장 높은 진행도가 갱신될 때 접근·정렬, 안정 파지, 들기의 개선량에 각각 **6, 8, 14**를 곱해 지급했다. 양쪽 패드로 0.1초간 잡은 뒤에는 중앙에 깊게 잡을수록 최고 품질이 갱신될 때 최대 **3점**을 더했다. 목표 달성은 **+120점**, 바닥 낙하는 **−25점**이다. 행동마다 시간 비용 **−0.004점**과 접촉·토크·집게 힘 비용을 적용했다.

1단계 난도 0은 **0.1초 파지 → 1cm 들기 → 3cm 들기 → 3cm 높이에서 1초 유지** 순서였다. 난도 1은 물체에서 더 멀리 시작해 잡고, 3cm 이상 들고, 1초 유지하는 전 과정을 평가했다. 검증 기록의 별도 들기 지표는 3cm 기준이다. [상태·보상·종료 판정](../simulation/shelf_sorting.py) · [중앙 파지 품질 계산](../../simulation/grasp_quality.py)

## 종료 결과

| 항목 | PPO | A2C |
|---|---:|---:|
| 마지막 저장 스텝 | 5,462,016 | 5,146,624 |
| 완료 학습 에피소드 | 4,233 | 2,760 |
| 종료 지점 | 1단계 난도 1 · 잡고 3cm 들기·유지 | 1단계 난도 0 · 1cm 들기 |
| 마지막 난도에서 학습한 스텝 | 2,611,200 | 4,458,496 |
| 마지막 목표에서 검증 최고 | 7/18, 3,768,320스텝 | 10/18, 786,432스텝 |
| 마지막 완료 검증 스텝 | 5,439,488 | 5,144,576 |
| 마지막 검증 성공 | 0/18 | 0/18 |
| 마지막 검증 안정 파지 | 9/18 | 0/18 |
| 마지막 검증 3cm 들기 | 0/18 | 0/18 |
| 종료 직전 연속 0/18 검증 | 23회 | 133회 |

### PPO

425,984스텝에 파지, 2,097,152스텝에 1cm 들기, 2,719,744스텝에 3cm 들기를 통과했다. 2,850,816스텝에는 1초 유지까지 통과해 난도 1로 올라갔다. 난도 1 최고 성적은 7/18이었다. 마지막 검증에서는 9개가 안정 파지에 실패했고, 잡은 9개도 3cm 들기에 실패했다. 마지막 성공이 포함된 검증은 4,685,824스텝이었다. [난도 0 통과](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/ppo/validation_2850816.json) · [난도 1 최고](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/ppo/validation_3768320.json) · [마지막 검증](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/ppo/validation_5439488.json)

### A2C

655,360과 688,128스텝에 각각 파지 16/18, 17/18을 달성해 1cm 들기로 넘어갔다. 786,432스텝에 1cm 들기 10/18을 기록한 뒤, 이후 검증 133회에서 성공이 0건이었다. 마지막 검증의 18개 모두 0.1초 안정 파지에 도달하지 못해 들기 전에 막혔다. [파지 통과](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/a2c/validation_688128.json) · [1cm 최고](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/a2c/validation_786432.json) · [마지막 검증](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/a2c/validation_5144576.json)

## 종료 판단

이 비교에서 **PPO가 더 높은 단계까지 진행했다**. PPO는 난도 1에서 파지 후 들어 올리는 연결 동작이, A2C는 1cm 들기 목표로 넘어간 뒤 안정적으로 잡는 동작이 병목이었다. 집게 힘 피드백과 깊은 파지 보상은 각각 접촉과 안정 파지 뒤에 작동하므로, 잡기 전에 실패한 에피소드에서는 이러한 보조 신호를 받기 어렵다.

판단 근거는 고정 배치에서 반복된 실패다. 접근 경로, 집게 닫는 시점, 들기 도중 미끄러짐 가운데 어느 요인이 원인인지는 이 검증 요약으로 특정하기 어렵다. 이 결과의 비교 범위는 해당 Mink 환경에서 학습한 PPO·A2C 각 한 번이다.

## 저장 자료

- PPO [종료 체크포인트](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/ppo/latest/metadata.json) · [학습 에피소드 CSV](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/ppo/episodes.csv) · [학습 그래프](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/ppo/reports/stage1/figures/training_overview.png)
- A2C [종료 체크포인트](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/a2c/latest/metadata.json) · [학습 에피소드 CSV](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/a2c/episodes.csv) · [학습 그래프](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/a2c/reports/stage1/figures/training_overview.png)
