# 웹 목록에서 정리한 종료 실험의 보존 기록

2026년 12월 1일 KST에 웹에 표시되던 실험을 로컬 학습 프로세스, 실행 상태, 마지막 체크포인트와 대조했다. 완전히 종료한 실험 5개와 센서 책장의 종료 A2C 한 개를 웹에서 삭제해, 종료 모델 13개의 웹 기록을 정리했다. 종료 모델의 설정, 학습·검증 원본, 체크포인트와 그래프는 각 실행 폴더에서 확인할 수 있다.

| 웹 항목 | 정리 대상 | 보존 자료 |
|---|---|---|
| 모방+강화학습 · 센서 책장 | PPO, A2C | [종료 분석과 발표용 그래프](demonstration_study_analysis.md), [책장 A2C 상세](../shelf/docs/shelf_demo_a2c_analysis.md) |
| 모방+강화학습 · 양팔 | PPO, A2C | [종료 분석과 발표용 그래프](demonstration_study_analysis.md) |
| three_models_1kg | PPO, A2C, SAC | [세 모델의 단계별 실패 분석과 그래프](../dual_arm/docs/three_models_1kg_analysis.md) |
| 한 팔 마스크 · 장시간 학습 | PPO, A2C, SAC | 아래 종료 분석과 모델별 그래프 |
| 책장 · 단계별 · 장애물 없음 | PPO, A2C | [책장 장애물 없음 종료 분석](../shelf/docs/shelf_no_obstacles_analysis.md) |
| 책장 · 단계별 · 장애물 없음 · 접촉력 센서 | A2C | [책장 접촉력 센서 A2C 종료 분석](../shelf/docs/shelf_tactile_a2c_analysis.md) |

## 한 팔 마스크 장시간 학습

세 모델은 2026년 11월 28일 10:00 KST에 1단계 난도 0에서 종료했다. CPU MuJoCo로 1kg 물체를 사용했고, 모델별 환경 1개와 시드 31로 실행했다. 입력 107개에는 어느 팔이 활성화됐는지를 나타내는 2개 값이 들어간다. 1단계에서는 시작 배치에 해당하는 팔 하나의 동작만 물리에 적용했다. 진급 기준은 고정 검증 50회에서 성공률 80% 이상을 두 번 연속 달성하는 것이었다. [마스크 동작](../dual_arm/simulation/study_curriculum.py)

보상은 `reviewed_v4`를 사용했다. 첫 단계의 진행도에는 접근·정렬, 0.1초 연속 파지, 물체 높이, 들어 올린 뒤의 안정성과 유지가 반영된다. 최종 성공은 물체를 테이블에서 3cm 이상 들어 0.5초간 안정시키는 것이며 성공은 +100점, 낙하는 −25점이다. 시간과 충돌 비용이 적용되고 토크·집게 힘·두 팔 사용 비용은 4단계에서 적용되는 설정이었다. [보상 코드](../dual_arm/simulation/reward_design.py)

| 모델 | 종료 스텝 | 완료 학습 에피소드 | 최고 검증 | 마지막 검증 | 마지막 파지 → 안정 들기 → 성공 |
|---|---:|---:|---|---|---|
| PPO | 1,610,873 | 3,439 | 122,880스텝 · 34/50 (68%) | 1,597,440스텝 · 23/50 (46%) | 27 → 23 → 23 |
| A2C | 1,600,968 | 2,677 | 909,312스텝 · 22/50 (44%) | 1,597,440스텝 · 5/50 (10%) | 27 → 5 → 5 |
| SAC | 629,106 | 1,147 | 172,032스텝 · 11/50 (22%) | 614,400스텝 · 4/50 (8%) | 43 → 8 → 4 |

어느 모델도 80%에 도달하지 못했다. PPO는 마지막 실패의 대부분이 안정 파지 이전 23회에 집중됐다. A2C는 파지한 27회 중 22회가 안정 들기까지 이어지지 않았다. SAC는 43회 파지했지만 35회가 안정 들기에 미달했고, 안정 들기 8회 중 4회만 최종 성공했다. 마스크는 선택 가능한 팔을 제한하므로 이 결과에서 남은 병목은 한 팔로 파지와 들기를 연결하는 구간이었다. 시뮬레이션을 다시 재생하지 않은 상태에서 접촉 손실, 높이 부족, 속도 초과의 개별 기여도를 확정할 수 없다.

기존 비마스크 3모델 실험과 초기화 및 수집 설정이 달랐다. 두 실행의 최고 성공률 차이만으로 마스크 자체의 효과를 추정하기는 어렵다. [기존 비마스크 모델 비교](../dual_arm/docs/three_models_1kg_analysis.md)

| 모델 | 성공률 그래프 | 총보상 그래프 | 원본과 체크포인트 |
|---|---|---|---|
| PPO | [PNG](../runs/studies/three_models_1kg_masked_full/ppo/reports/stage1/figures/success_rate.png) | [PNG](../runs/studies/three_models_1kg_masked_full/ppo/reports/stage1/figures/reward_curve.png) | [마지막 검증](../runs/studies/three_models_1kg_masked_full/ppo/validation_1597440.json) · [체크포인트](../runs/studies/three_models_1kg_masked_full/ppo/latest/metadata.json) |
| A2C | [PNG](../runs/studies/three_models_1kg_masked_full/a2c/reports/stage1/figures/success_rate.png) | [PNG](../runs/studies/three_models_1kg_masked_full/a2c/reports/stage1/figures/reward_curve.png) | [마지막 검증](../runs/studies/three_models_1kg_masked_full/a2c/validation_1597440.json) · [체크포인트](../runs/studies/three_models_1kg_masked_full/a2c/latest/metadata.json) |
| SAC | [PNG](../runs/studies/three_models_1kg_masked_full/sac/reports/stage1/figures/success_rate.png) | [PNG](../runs/studies/three_models_1kg_masked_full/sac/reports/stage1/figures/reward_curve.png) | [마지막 검증](../runs/studies/three_models_1kg_masked_full/sac/validation_614400.json) · [체크포인트](../runs/studies/three_models_1kg_masked_full/sac/latest/metadata.json) |

과거에 웹에서 이미 정리한 통합 운반은 [통합 운반 보존 기록](../runs/unified/README.md)에 있다. 1단계부터 시작한 목표 칸 위치 PPO는 32,768스텝에 2단계 체크포인트를 이어 쓰는 실험으로 전환하기 위해 종료했다. 첫 검증이 끝나기 전에 중단했으므로 학습 결과 표에는 넣지 않았다. [목표 칸 위치 PPO 종료 체크포인트](../runs/studies/shelf_goal_delta/ppo_shelf_curriculum/ppo/latest/metadata.json)

## 2026년 12월 2일 책장 실험 정리

웹에 남은 종료 항목 4개를 로컬 학습 프로세스와 체크포인트로 확인했다. Mink PPO·A2C의 종료 스텝과 검증 결과는 별도 보고서에 있다. 아래 나머지 세 실험은 12월 1일 10:31~10:32 KST 무렵 마지막 상태를 기록했다. 마지막 웹 상태는 학습 또는 검증으로 표시됐으나 확인 시점에 해당 작업과 실행 잠금이 모두 해제돼 있었다. 이들의 실제 종료 원인은 기록에서 확인할 수 없어, 표에는 마지막으로 확인된 체크포인트와 완료 검증을 적었다. [Mink PPO·A2C 종료 보고서](../shelf/docs/shelf_mink_analysis.md)

| 웹 실험·모델 | 마지막 저장 스텝 | 정체 구간 | 해당 구간 최고 검증 | 마지막 완료 검증 |
|---|---:|---|---:|---|
| 2단계 목표 칸 위치 입력 PPO | 15,466,496 | 2단계 난도 1 | 6/18 | 15,433,728스텝 · 0/18 |
| 깊은 파지와 양쪽 접촉력 PPO | 3,096,576 | 1단계 난도 0 · 1cm 들기 | 0/18 | 3,080,192스텝 · 0/18 |
| 전체 팔 제어 · 깊은 파지 PPO | 2,924,544 | 1단계 난도 0 · 1cm 들기 | 10/18 | 2,916,352스텝 · 0/18 |
| 전체 팔 제어 · 깊은 파지 A2C | 3,031,040 | 1단계 난도 0 · 1cm 들기 | 2/18 | 3,014,656스텝 · 0/18 |

### 2단계 목표 칸 위치 입력 PPO

중앙 파지·낙하 복구 PPO의 10,846,208스텝 체크포인트를 이어받아, 물체에서 목표 칸까지의 위치 차이 3개를 관측에 추가했다. 운반 진행 보상과 중앙 파지 상태에서의 운반 개선 보상을 사용했고, 테이블에 떨어뜨린 뒤 1초 동안 재파지하지 못하면 에피소드를 종료했다. 11,206,656스텝에 난도 0을 통과했다. 난도 1 마지막 검증의 18개 모두 파지와 3cm 들기 이력이 있었고, 8개는 테이블 낙하 후 복구 시간 초과, 10개는 삽입 실패였다. 15,466,496스텝 검증은 시작 상태만 남아 있다. [마지막 완료 검증](../runs/experiments/shelf_stage2_grasp_recovery_goal_delta/ppo/validation_15433728.json) · [그래프](../runs/experiments/shelf_stage2_grasp_recovery_goal_delta/ppo/reports/stage2/figures/training_overview.png) · [체크포인트](../runs/experiments/shelf_stage2_grasp_recovery_goal_delta/ppo/latest/metadata.json)

### 깊은 파지와 양쪽 접촉력 PPO

전체 팔 제어 보상에 집게 접근·정렬, 깊은 파지, 양쪽 중 약한 패드의 힘 보상을 더했다. 각 항목의 최고값이 개선될 때 최대 6, 10, 6점을 받는다. 힘 보상은 패드 힘 12N에서 포화하고, 얕은 파지는 에피소드당 최대 8점을 감점한다. 1cm 들기 검증 94회에서 성공이 0건이었고, 마지막 검증은 18개 모두 안정 파지 이전에 멈췄다. [보상 코드](../shelf/simulation/shelf_grasp_strength.py) · [마지막 검증](../runs/studies/shelf_grasp_strength/ppo_shelf_curriculum/ppo/validation_3080192.json) · [그래프](../runs/studies/shelf_grasp_strength/ppo_shelf_curriculum/ppo/reports/stage1/figures/training_overview.png) · [체크포인트](../runs/studies/shelf_grasp_strength/ppo_shelf_curriculum/ppo/latest/metadata.json)

### 전체 팔 제어 · 깊은 파지 PPO·A2C

정책이 집게 위치와 방향 증분을 정하면 감쇠 역기구학과 관절 PD가 팔을 움직였다. 공통 접근·정렬, 파지, 들기 보상에 중앙·깊은 파지 보상을 더했다. 두 모델 모두 65,536스텝에 파지를 통과했다. 마지막 1cm 검증에서 PPO는 14개를 안정적으로 잡았으나 모두 들기에 실패했고, A2C는 18개 모두 안정 파지에 실패했다. [제어·보상 코드](../shelf/simulation/shelf_cartesian.py)

- PPO [마지막 검증](../runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/ppo/validation_2916352.json) · [그래프](../runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/ppo/reports/stage1/figures/training_overview.png) · [체크포인트](../runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/ppo/latest/metadata.json)
- A2C [마지막 검증](../runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/a2c/validation_3014656.json) · [그래프](../runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/a2c/reports/stage1/figures/training_overview.png) · [체크포인트](../runs/studies/shelf_cartesian/ppo_a2c_shelf_curriculum/a2c/latest/metadata.json)

## 2026년 12월 3일 책장 PPO 5개

충돌 예측, 이전 직각 삽입·낙하 복구, 접촉력 센서, 역순 삽입, 1단계 시작 최종보스 PPO를 저장 후 종료하고 웹 목록에서 삭제했다. 종료 난도의 최고·마지막 검증, 보상식, 실패 유형과 발표용 그래프는 [책장 PPO 5개 종료 분석](../shelf/docs/shelf_five_stopped_analysis.md)에 있다.

같은 날 03:32 KST에 목표 높이 정렬·파지 유지 1·2단계, 입구 정렬·직각 삽입, 여유 거리 보상 PPO를 저장 후 종료하고 웹 목록에서 삭제했다. [책장 PPO 4개 종료 분석](../shelf/docs/shelf_four_stopped_analysis.md)

## 2026년 12월 3일 책장 PPO 9개

07:52~07:53 KST에 칸별 경유점, 무충돌 정렬·삽입, 최종보스 2단계 기본·높은 칸, 혼합 시작 1단계 2개, 파지 정책 이전 2단계 3개를 체크포인트에 저장하고 종료했다. 08:02 KST에 9개의 웹 기록 삭제를 확인했다. 칸 높이 +3cm 모델의 최고 정책은 별도로 백업했다. [책장 PPO 9개 종료 분석과 발표 자료](../shelf/docs/shelf_nine_stopped_analysis.md)

## 책장 혼합 시작 PPO 256×256 · 시드 31

2026년 12월 3일 14:30 KST에 **2,162,688스텝** 체크포인트를 저장하고 종료했다. 589,824스텝에 0.1초 파지 목표를 통과했다. 이어진 1cm 들기 목표의 최고 검증은 622,592스텝의 9/18이었고, 마지막에는 42회 연속 0/18이었다. 마지막 18건은 모두 1cm 들기 전에 안정 파지에서 실패했다. 이 모델은 접근·정렬, 파지, 들기의 진행도, 중앙·깊은 파지 개선 보상을 사용했다. 웹에서 이 실험과 학습 기록을 제거했다. [마지막 검증](../runs/experiments/shelf_mixed_stage1_standard_31/ppo/validation_2129920.json) · [마지막 체크포인트](../runs/experiments/shelf_mixed_stage1_standard_31/ppo/latest/metadata.json) · [학습 그래프](../runs/experiments/shelf_mixed_stage1_standard_31/ppo/reports/stage1/figures/training_overview.png)

## 2026년 12월 4일 책장과 양팔 들어 올리기

22:42 KST까지 책장 혼합 시작 PPO 128×128·시드 31과 256×256·시드 41, 양팔 들어 올리기 PPO·A2C 네 모델의 종료를 확인했다. 웹의 해당 실험 세 개를 삭제했다. 최종 체크포인트와 검증 원본, 보상 조건과 그래프 위치를 기록했다. [책장과 양팔 종료 기록](shelf_and_dual_arm_stopped_analysis.md)

## 2026년 12월 4일 초기 소방 PPO 5개

사진에서 지정한 다음 화재 전환, 격자 레일 단계별·전체 배치, 초기 대형 물류창고 단계별·전체 배치 PPO를 종료하고 웹 목록에서 삭제했다. 보상 조건, 현재 조건의 최고·마지막 검증, 실패 유형, 최종 체크포인트와 진압률 그래프를 기록했다. [소방 PPO 5개 종료 분석](../firefighting/docs/fire_five_stopped_analysis.md)

## 2026년 12월 4일 물 적중률이 낮은 소방 PPO 7개

레일 접근·조준 2개, 예상 적중률 입력 2개, 빗나감·천장 감점 강화 1개, 빗나감 −0.35 감점 2개를 종료하고 웹 목록에서 삭제했다. 각 모델의 최근 물 적중률은 26.2~35.3%였고, 에피소드당 빗나간 물은 평균 6.08~10.64L였다. 같은 스텝 검증 비교, 보상 조건과 체크포인트를 기록했다. [물 적중률이 낮은 소방 PPO 7개 종료 분석](../firefighting/docs/fire_low_hit_stopped_analysis.md)

## 2026년 12월 5일 단절 없는 레일 소방 PPO 6개

훈련 환경의 레일에 단절이 없어서 분사 제한, 이동·재조준, 벽·장애물 감점의 단계별·전체 배치 모델을 각각 종료했다. 최종 체크포인트, 진압률, 물 적중률, 사용량, 실패 유형과 보상 항목을 정리했다. [단절 없는 레일 소방 PPO 6개 종료 기록](../firefighting/docs/fire_intact_rail_stopped_analysis.md)
