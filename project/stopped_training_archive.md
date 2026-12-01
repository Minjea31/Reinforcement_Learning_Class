# 웹 목록에서 정리한 종료 실험의 보존 기록

2026년 12월 1일 KST에 웹에 표시되던 실험을 로컬 학습 프로세스, 실행 상태, 마지막 체크포인트와 대조했다. 완전히 종료한 실험 5개와 센서 책장의 종료 A2C 한 개를 웹에서 삭제해, 종료 모델 13개의 웹 기록을 정리했다. 종료 모델의 설정, 학습·검증 원본, 체크포인트와 그래프는 각 실행 폴더에서 확인할 수 있다.

| 웹 항목 | 정리 대상 | 보존 자료 |
|---|---|---|
| 모방+강화학습 · 센서 책장 | PPO, A2C | [종료 분석과 발표용 그래프](demonstration_study_analysis.md), [책장 A2C 상세](shelf_demo_a2c_analysis.md) |
| 모방+강화학습 · 양팔 | PPO, A2C | [종료 분석과 발표용 그래프](demonstration_study_analysis.md) |
| three_models_1kg | PPO, A2C, SAC | [세 모델의 단계별 실패 분석과 그래프](three_models_1kg_analysis.md) |
| 한 팔 마스크 · 장시간 학습 | PPO, A2C, SAC | 아래 종료 분석과 모델별 그래프 |
| 책장 · 단계별 · 장애물 없음 | PPO, A2C | [책장 장애물 없음 종료 분석](shelf_no_obstacles_analysis.md) |
| 책장 · 단계별 · 장애물 없음 · 접촉력 센서 | A2C | [책장 접촉력 센서 A2C 종료 분석](shelf_tactile_a2c_analysis.md) |

## 한 팔 마스크 장시간 학습

세 모델은 2026년 11월 28일 10:00 KST에 1단계 난도 0에서 종료했다. CPU MuJoCo로 1kg 물체를 사용했고, 모델별 환경 1개와 시드 31로 실행했다. 입력 107개에는 어느 팔이 활성화됐는지를 나타내는 2개 값이 들어간다. 1단계에서는 시작 배치에 해당하는 팔 하나의 동작만 물리에 적용했다. 진급 기준은 고정 검증 50회에서 성공률 80% 이상을 두 번 연속 달성하는 것이었다. [마스크 동작](simulation/study_curriculum.py)

보상은 `reviewed_v4`를 사용했다. 첫 단계의 진행도에는 접근·정렬, 0.1초 연속 파지, 물체 높이, 들어 올린 뒤의 안정성과 유지가 반영된다. 최종 성공은 물체를 테이블에서 3cm 이상 들어 0.5초간 안정시키는 것이며 성공은 +100점, 낙하는 −25점이다. 시간과 충돌 비용이 적용되고 토크·집게 힘·두 팔 사용 비용은 4단계에서 적용되는 설정이었다. [보상 코드](simulation/reward_design.py)

| 모델 | 종료 스텝 | 완료 학습 에피소드 | 최고 검증 | 마지막 검증 | 마지막 파지 → 안정 들기 → 성공 |
|---|---:|---:|---|---|---|
| PPO | 1,610,873 | 3,439 | 122,880스텝 · 34/50 (68%) | 1,597,440스텝 · 23/50 (46%) | 27 → 23 → 23 |
| A2C | 1,600,968 | 2,677 | 909,312스텝 · 22/50 (44%) | 1,597,440스텝 · 5/50 (10%) | 27 → 5 → 5 |
| SAC | 629,106 | 1,147 | 172,032스텝 · 11/50 (22%) | 614,400스텝 · 4/50 (8%) | 43 → 8 → 4 |

어느 모델도 80%에 도달하지 못했다. PPO는 마지막 실패의 대부분이 안정 파지 이전 23회에 집중됐다. A2C는 파지한 27회 중 22회가 안정 들기까지 이어지지 않았다. SAC는 43회 파지했지만 35회가 안정 들기에 미달했고, 안정 들기 8회 중 4회만 최종 성공했다. 마스크는 선택 가능한 팔을 제한하므로 이 결과에서 남은 병목은 한 팔로 파지와 들기를 연결하는 구간이었다. 시뮬레이션을 다시 재생하지 않은 상태에서 접촉 손실, 높이 부족, 속도 초과의 개별 기여도를 확정할 수 없다.

기존 비마스크 3모델 실험과 초기화 및 수집 설정이 달랐다. 두 실행의 최고 성공률 차이만으로 마스크 자체의 효과를 추정하기는 어렵다. [기존 비마스크 모델 비교](three_models_1kg_analysis.md)

| 모델 | 성공률 그래프 | 총보상 그래프 | 원본과 체크포인트 |
|---|---|---|---|
| PPO | [PNG](runs/studies/three_models_1kg_masked_full/ppo/reports/stage1/figures/success_rate.png) | [PNG](runs/studies/three_models_1kg_masked_full/ppo/reports/stage1/figures/reward_curve.png) | [마지막 검증](runs/studies/three_models_1kg_masked_full/ppo/validation_1597440.json) · [체크포인트](runs/studies/three_models_1kg_masked_full/ppo/latest/metadata.json) |
| A2C | [PNG](runs/studies/three_models_1kg_masked_full/a2c/reports/stage1/figures/success_rate.png) | [PNG](runs/studies/three_models_1kg_masked_full/a2c/reports/stage1/figures/reward_curve.png) | [마지막 검증](runs/studies/three_models_1kg_masked_full/a2c/validation_1597440.json) · [체크포인트](runs/studies/three_models_1kg_masked_full/a2c/latest/metadata.json) |
| SAC | [PNG](runs/studies/three_models_1kg_masked_full/sac/reports/stage1/figures/success_rate.png) | [PNG](runs/studies/three_models_1kg_masked_full/sac/reports/stage1/figures/reward_curve.png) | [마지막 검증](runs/studies/three_models_1kg_masked_full/sac/validation_614400.json) · [체크포인트](runs/studies/three_models_1kg_masked_full/sac/latest/metadata.json) |

과거에 웹에서 이미 정리한 통합 운반은 [통합 운반 보존 기록](runs/unified/README.md)에 있다. 1단계부터 시작한 목표 칸 위치 PPO는 32,768스텝에 2단계 체크포인트를 이어 쓰는 실험으로 전환하기 위해 종료했다. 첫 검증이 끝나기 전에 중단했으므로 학습 결과 표에는 넣지 않았다. [목표 칸 위치 PPO 종료 체크포인트](runs/studies/shelf_goal_delta/ppo_shelf_curriculum/ppo/latest/metadata.json)

## 2026년 12월 2일 책장 실험 정리

웹에 남은 종료 항목 4개를 로컬 학습 프로세스와 체크포인트로 확인했다. Mink PPO·A2C의 종료 스텝과 검증 결과는 별도 보고서에 있다. 아래 나머지 세 실험은 12월 1일 10:31~10:32 KST 무렵 마지막 상태를 기록했다. 마지막 웹 상태는 학습 또는 검증으로 표시됐으나 확인 시점에 해당 작업과 실행 잠금이 모두 해제돼 있었다. 이들의 실제 종료 원인은 기록에서 확인할 수 없어, 표에는 마지막으로 확인된 체크포인트와 완료 검증을 적었다. [Mink PPO·A2C 종료 보고서](shelf_mink_analysis.md)

| 웹 실험·모델 | 마지막 저장 스텝 | 정체 구간 | 해당 구간 최고 검증 | 마지막 완료 검증 |
|---|---:|---|---:|---|
| 2단계 목표 칸 위치 입력 PPO | 15,466,496 | 2단계 난도 1 | 6/18 | 15,433,728스텝 · 0/18 |
| 깊은 파지와 양쪽 접촉력 PPO | 3,096,576 | 1단계 난도 0 · 1cm 들기 | 0/18 | 3,080,192스텝 · 0/18 |
| 전체 팔 제어 · 깊은 파지 PPO | 2,924,544 | 1단계 난도 0 · 1cm 들기 | 10/18 | 2,916,352스텝 · 0/18 |
| 전체 팔 제어 · 깊은 파지 A2C | 3,031,040 | 1단계 난도 0 · 1cm 들기 | 2/18 | 3,014,656스텝 · 0/18 |

### 2단계 목표 칸 위치 입력 PPO

중앙 파지·낙하 복구 PPO의 10,846,208스텝 체크포인트를 이어받아, 물체에서 목표 칸까지의 위치 차이 3개를 관측에 추가했다. 운반 진행 보상과 중앙 파지 상태에서의 운반 개선 보상을 사용했고, 테이블에 떨어뜨린 뒤 1초 동안 재파지하지 못하면 에피소드를 종료했다. 11,206,656스텝에 난도 0을 통과했다. 난도 1 마지막 검증의 18개 모두 파지와 3cm 들기 이력이 있었고, 8개는 테이블 낙하 후 복구 시간 초과, 10개는 삽입 실패였다. 15,466,496스텝 검증은 시작 상태만 남아 있다. [마지막 완료 검증](runs/experiments/shelf_stage2_grasp_recovery_goal_delta/ppo/validation_15433728.json) · [그래프](runs/experiments/shelf_stage2_grasp_recovery_goal_delta/ppo/reports/stage2/figures/training_overview.png) · [체크포인트](runs/experiments/shelf_stage2_grasp_recovery_goal_delta/ppo/latest/metadata.json)

### 깊은 파지와 양쪽 접촉력 PPO

전체 팔 제어 보상에 집게 접근·정렬, 깊은 파지, 양쪽 중 약한 패드의 힘 보상을 더했다. 각 항목의 최고값이 개선될 때 최대 6, 10, 6점을 받는다. 힘 보상은 패드 힘 12N에서 포화하고, 얕은 파지는 에피소드당 최대 8점을 감점한다. 1cm 들기 검증 94회에서 성공이 0건이었고, 마지막 검증은 18개 모두 안정 파지 이전에 멈췄다. [보상 코드](simulation/shelf_grasp_strength.py) · [마지막 검증](runs/studies/shelf_grasp_strength/ppo_shelf_curriculum/ppo/validation_3080192.json) · [그래프](runs/studies/shelf_grasp_strength/ppo_shelf_curriculum/ppo/reports/stage1/figures/training_overview.png) · [체크포인트](runs/studies/shelf_grasp_strength/ppo_shelf_curriculum/ppo/latest/metadata.json)

### 전체 팔 제어 · 깊은 파지 PPO·A2C

정책이 집게 위치와 방향 증분을 정하면 감쇠 역기구학과 관절 PD가 팔을 움직였다. 공통 접근·정렬, 파지, 들기 보상에 중앙·깊은 파지 보상을 더했다. 두 모델 모두 65,536스텝에 파지를 통과했다. 마지막 1cm 검증에서 PPO는 14개를 안정적으로 잡았으나 모두 들기에 실패했고, A2C는 18개 모두 안정 파지에 실패했다. [제어·보상 코드](simulation/shelf_cartesian.py)

- PPO [마지막 검증](runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/ppo/validation_2916352.json) · [그래프](runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/ppo/reports/stage1/figures/training_overview.png) · [체크포인트](runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/ppo/latest/metadata.json)
- A2C [마지막 검증](runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/a2c/validation_3014656.json) · [그래프](runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/a2c/reports/stage1/figures/training_overview.png) · [체크포인트](runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/a2c/latest/metadata.json)
