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
