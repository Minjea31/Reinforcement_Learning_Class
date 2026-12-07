# 책장 · 단계별 · 중앙 깊은 파지 종료 기록

2026년 12월 1일 14:52 KST에 PPO와 A2C의 학습을 종료했다. PPO는 1단계 난도 1까지 갔고 A2C는 1단계 난도 0의 1cm 들기에서 멈췄다. 두 모델의 마지막 검증에서 18개 배치 모두 안정 파지를 달성하지 못했다.

## 환경과 보상

장애물이 없는 3×3 책장과 1kg 물체를 MuJoCo CPU 환경에서 사용했다. 모델마다 환경 1개로 학습했다. 정책 입력은 기본 관측 64개와 집게의 양쪽 접촉력 2개로 구성된다. 연속 행동 7개는 두 관절의 회전과 집게 벌림 목표를 바꾼다. 초기 난도 0은 파지, 1cm 들기, 3cm 들기, 1초 유지 순으로 진행한다. 각 목표와 난도의 승급 조건은 18개 검증 배치에서 성공률 80% 이상을 두 번 연속 달성하는 것이다. [환경](../simulation/shelf_sorting.py) · [승급 조건](../training/shelf_worker.py)

접근·정렬, 파지, 들기, 운반, 삽입은 에피소드 내 최고 진행도가 새로 증가한 만큼 보상을 준다. 항목별 가중치는 각각 6, 8, 14, 16, 16이며 운반과 삽입은 2단계부터 적용된다. 성공은 +120, 실패로 판정된 바닥 낙하와 오분류는 −25다. 시간, 선반 접촉, 토크, 집게 힘에는 비용이 붙는다. 중앙 깊은 파지 보상은 양쪽 패드가 각각 0.5N을 넘는 접촉을 0.1초간 유지한 뒤 계산한다. 접촉점이 물체의 접촉면 중앙과 집게 안쪽에 가깝고 양쪽 법선이 마주 볼수록 점수가 오른다. 에피소드당 추가 보상 상한은 +3이다. [보상 계산](../simulation/shelf_sorting.py#L391) · [파지 품질 계산](../../simulation/grasp_quality.py#L34)

## 종료 시점

| 항목 | PPO | A2C |
|---|---:|---:|
| 마지막 저장 스텝 | 6,225,920 | 6,326,272 |
| 완료 학습 에피소드 | 3,454 | 3,314 |
| 마지막 목표 | 1단계 난도 1 · 3cm 들고 1초 유지 | 1단계 난도 0 · 1cm 들기 |
| 마지막 목표에서 학습한 스텝 | 5,603,328 | 6,227,968 |
| 같은 목표에서 최고 검증 | 12/18 (66.7%) · 5,177,344스텝 | 18/18 (100%) · 163,840스텝 |
| 마지막 완료 검증 | 0/18 · 6,193,152스텝 | 0/18 · 6,324,224스텝 |
| 종료 전 연속 0% 검증 | 13회 | 178회 |

PPO는 622,592스텝에서 1초 유지 목표를 통과해 난도 1로 올라갔다. 난도 1에서는 시작 자세에서 집게가 물체로 접근하는 거리가 늘어난다. 한때 18개 모두 안정 파지했고 12개가 들기와 유지를 마쳤다. 최근 10회 검증의 180개 에피소드 중 179개는 안정 파지에 도달하지 못했다. A2C는 98,304스텝에서 파지 목표를 통과했고, 1cm 들기에서 한 번 18/18을 기록했다. 이후 후반 178회에서 1cm 들기를 한 번도 재현하지 못했다. [PPO 최고 검증](../../runs/studies/shelf_centered_pickup/ppo_a2c_shelf_curriculum/ppo/validation_5177344.json) · [A2C 최고 검증](../../runs/studies/shelf_centered_pickup/ppo_a2c_shelf_curriculum/a2c/validation_163840.json)

두 정책 모두 종료 직전에는 깊게 잡는 보상을 받기 위한 안정 파지부터 실패했다. 이 보상은 이미 접촉이 성립한 뒤의 품질을 가르치므로, 접근과 집게를 닫는 동작이 무너지면 학습 신호가 드물어진다. 기록으로 확인한 병목은 안정 파지 실패까지이며, 접근 오차와 닫는 시점, 미끄러짐 각각의 기여도는 확인하지 못했다. 동일 목표에서 장기간 정체한 결과를 바탕으로 두 모델을 종료했다.

## 이 과제에서 PPO와 A2C 비교

별도의 Mink 팔 제어 실험에서 두 알고리즘의 동일 스텝 검증을 비교했다. 두 모델은 같은 제어기, 보상, 1단계 난도 0의 1cm 목표, 18개 검증 배치를 사용했다. 학습 시드 31과 수집량 2,048스텝도 같았다.

| 환경 스텝 | PPO | A2C |
|---:|---:|---:|
| 1,933,312 | 9/18 | 0/18 |
| 1,966,080 | 11/18 | 0/18 |
| 1,998,848 | 10/18 | 0/18 |

프로젝트의 PPO는 2,048스텝을 256개씩 나눠 최대 5회 순회하고, 클리핑과 목표 KL로 과도한 정책 업데이트를 줄인다. A2C는 수집분당 한 번 업데이트하므로 최적화 계산량이 작다. 성공적인 파지와 들기가 드문 구간에서 PPO가 그 경험을 여러 번 활용할 수 있다는 점과 위 결과를 함께 보면, 현재 책장 과제의 주 모델은 PPO가 적합하다. 같은 검증 배치를 반복한 단일 학습 시드 비교이며 알고리즘별 학습률도 달라, 관측된 차이를 클리핑 하나의 효과로 해석할 수는 없다. [프로젝트 학습 설정](../../training/algorithms.py#L37) · [Mink PPO 검증](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/ppo/validation_1998848.json) · [Mink A2C 검증](../../runs/studies/shelf_mink/ppo_a2c_shelf_curriculum/a2c/validation_1998848.json) · [PPO 논문](https://arxiv.org/abs/1707.06347) · [A2C 구현 설명](https://openai.com/index/openai-baselines-acktr-a2c/)

## 보존 자료

- PPO [종료 체크포인트](../../runs/studies/shelf_centered_pickup/ppo_a2c_shelf_curriculum/ppo/latest/metadata.json) · [학습 에피소드](../../runs/studies/shelf_centered_pickup/ppo_a2c_shelf_curriculum/ppo/episodes.csv) · [그래프](../../runs/studies/shelf_centered_pickup/ppo_a2c_shelf_curriculum/ppo/reports/stage1/figures/training_overview.png) · [마지막 검증](../../runs/studies/shelf_centered_pickup/ppo_a2c_shelf_curriculum/ppo/validation_6193152.json)
- A2C [종료 체크포인트](../../runs/studies/shelf_centered_pickup/ppo_a2c_shelf_curriculum/a2c/latest/metadata.json) · [학습 에피소드](../../runs/studies/shelf_centered_pickup/ppo_a2c_shelf_curriculum/a2c/episodes.csv) · [그래프](../../runs/studies/shelf_centered_pickup/ppo_a2c_shelf_curriculum/a2c/reports/stage1/figures/training_overview.png) · [마지막 검증](../../runs/studies/shelf_centered_pickup/ppo_a2c_shelf_curriculum/a2c/validation_6324224.json)
