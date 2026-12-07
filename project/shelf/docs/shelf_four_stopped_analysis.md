# 책장 PPO 4개 종료 분석

2026년 12월 3일 03:32 KST에 네 실험의 정책과 옵티마이저, 정규화 정보, 환경 상태를 로컬 체크포인트로 저장하고 종료했다. 아래 결과는 각 실행의 종료 난도에서 마지막으로 완료된 18개 고정 배치 검증을 기준으로 한다.

| 실행 | 종료 단계·난도 | 저장 스텝 | 이 난도에서 학습한 스텝 | 최고 검증 | 마지막 검증 |
|---|---|---:|---:|---:|---:|
| 목표 높이 정렬·파지 유지 · 2단계 시작 | 2·1 | 15,431,680 | 391,168 | 6/18 | 0/18 |
| 목표 높이 정렬·파지 유지 · 1단계 시작 | 1·1 | 923,648 | 497,664 | 12/18 | 0/18 |
| 입구 정렬·직각 삽입 | 2·1 | 15,708,160 | 1,716,224 | 8/18 | 1/18 |
| 여유 거리 보상 | 2·1 | 25,591,808 | 5,308,416 | 6/18 | 3/18 |

공통 과제는 1kg 물체를 한 팔로 집어, 2단계부터 같은 색 칸에 놓는 것이다. 각 PPO는 관측 77개와 관절·집게 목표 증분 7개를 사용했고, 모델당 MuJoCo 환경 한 개에서 2,048스텝을 모아 갱신했다. 32,768스텝마다 별도 18개 고정 배치를 검증했다. 승급에는 15/18 이상이 두 번 연속 필요했다. 2단계는 올바른 칸에서 선반 지지, 집게 분리, 위치·속도 조건을 처음 만족할 때 종료한다. 팔·집게가 책장과 접촉한 에피소드는 물리적으로 안착해도 무충돌 성공률에서 제외한다. [기본 판정과 보상](../simulation/shelf_sorting.py) · [무충돌 성공 판정](../simulation/shelf_clear_insertion.py)

## 목표 높이 정렬·파지 유지 · 2단계 시작 PPO

입구 정렬·직각 삽입 PPO의 15,040,512스텝 최고 저장본에서 2단계 난도 1로 시작했다. 집게와 물체의 높이·좌우 오차, 선반 입구까지의 여유를 상태 점수로 만들어 운반 진행에 반영했다. `0.999 × 다음 상태 점수 − 현재 상태 점수`를 운반 보상으로 사용했다. 올바른 칸에 놓을 수 있는 위치에 도달하기 전에 집게 목표가 열리는 방향으로 한 스텝 최대 **−0.15점**을 부과했다. 직각 전진과 내부 하강 보상은 부모 실험에서 이어받았다. 접촉 없는 안착은 +120점, 접촉 이력이 있는 올바른 안착의 훈련 점수는 +40점이다. [보상 구현](../simulation/shelf_height_aligned.py)

최고 6/18 이후 마지막 두 검증이 모두 0/18이었다. 마지막 검증은 테이블 낙하 복구 시간 초과 13건, 삽입 미완료 3건, 접촉 이력이 있는 올바른 안착 2건이었다. 가운데 줄 6건 모두 입구 정렬과 놓을 위치에 도달하지 못했다. 종료 시점까지 새 보상으로 개선하려던 목표 높이 운반이 진행되지 않았고 전체 성공률도 하락해 추가 장기 학습을 종료했다. [마지막 검증](../../runs/experiments/shelf_height_aligned_stage2/ppo/validation_15400960.json) · [학습 그래프](../../runs/experiments/shelf_height_aligned_stage2/ppo/reports/stage2/figures/training_overview.png) · [저장본](../../runs/experiments/shelf_height_aligned_stage2/ppo/latest/metadata.json)

## 목표 높이 정렬·파지 유지 · 1단계 시작 PPO

빈 집게에서 시작해 난도 0의 0.1초 파지, 1cm 들기, 3cm 들기, 3cm에서 1초 유지를 각각 131,072, 229,376, 327,680, 425,984스텝에 통과했다. 1단계에서는 접근·정렬 +6, 연속 파지 +8, 3cm 들기 +14, 안정 파지 후 중앙·깊은 파지 품질 개선 최대 +3의 진행 보상과 성공 +120을 사용했다. 높이 정렬 및 조기 개방 감점은 2단계 도달 후 활성화되는 설계였다. [1단계 보상 연결](../simulation/shelf_height_aligned.py#L69) · [기본 파지 보상](../simulation/shelf_sorting.py#L441)

시작 거리 6.5cm에서 9.5cm로 바뀌자 성공 횟수가 12, 7, 3으로 내려간 뒤 **12회 연속 0/18**이었다. 마지막 18건 모두 안정 파지에서 실패했다. 이전 최종보스 1단계 PPO와 458,752스텝 저장본의 정책 텐서가 동일해, 초반 성능 하락을 재현한 결과로 판단했다. 난도 전환의 초기 배치 설계를 바꾸기 위해 종료했다. [마지막 검증](../../runs/experiments/shelf_height_aligned_stage1/ppo/validation_917504.json) · [학습 그래프](../../runs/experiments/shelf_height_aligned_stage1/ppo/reports/stage1/figures/training_overview.png) · [저장본](../../runs/experiments/shelf_height_aligned_stage1/ppo/latest/metadata.json)

## 2단계 입구 정렬·직각 삽입 PPO

충돌 예측 PPO의 13,991,936스텝 정책을 이어받았다. 입구 정렬 최대 +8, 충돌 없이 책장 안쪽으로 유효한 전진에 최대 +16, 내부에서 내려놓는 진행에 최대 +6을 사용했다. 주변 여유가 최소 5mm이고 집게가 입구에 수직 가까운 방향으로 움직이면서 물체가 전진해야 삽입 보상을 받는다. 테이블 낙하는 −5점이며 복구 동작에 최대 +5점, 재파지해 3cm 들기까지 5초를 허용했다. 성공 점수는 무충돌 +120, 접촉 이력이 있는 올바른 안착 +40이었다. [직각 삽입 및 복구 코드](../simulation/shelf_insertion_variants.py#L237)

최고 8/18을 기록한 뒤 최근 10회 평균은 1.8/18이었다. 마지막 검증은 올바른 안착 7회 중 무충돌 안착 1회였고, 가운데 줄 안착은 0회였다. 테이블 낙하가 10회 있었고 재파지·들기 복구는 0회였다. 학습 난도를 넘길 수준으로 재현되지 않아 종료했다. 15,040,512스텝의 최고 저장본을 후속 비교에 쓸 수 있다. [최고 검증](../../runs/experiments/shelf_stage2_aligned_insertion/ppo/validation_15040512.json) · [마지막 검증](../../runs/experiments/shelf_stage2_aligned_insertion/ppo/validation_15695872.json) · [학습 그래프](../../runs/experiments/shelf_stage2_aligned_insertion/ppo/reports/stage2/figures/training_overview.png) · [최고 저장본](../../runs/experiments/shelf_stage2_aligned_insertion/ppo/level_checkpoints/stage-2/level-1/metadata.json)

## 2단계 여유 거리 보상 PPO

기존 무충돌 PPO의 11,337,728스텝 정책에서 분기했다. 자세와 좌우·상하 여유를 반영한 상태 점수 변화로 운반 최대 +16, 입구 정렬 +6, 삽입 +16, 안쪽 하강 +8에 해당하는 진행을 제공했다. 충분히 들어간 뒤에는 물체가 선반 지지를 받을 수 있게 하고, 집게의 여유와 물체 속도는 계속 평가했다. 기존 직선 운반 및 중앙 파지 운반 점수는 이 진행 보상으로 교체했다. [여유 거리 보상 코드](../simulation/shelf_clear_insertion.py#L216)

난도 1에서 530만 스텝 넘게 사용했다. 최고 6/18, 최근 10회 평균 3.3/18, 마지막 3/18이었다. 마지막 올바른 안착 8회 중 5회는 접촉 이력으로 무충돌 성공에 포함되지 않았고, 성공 3회는 모두 아래 줄이었다. 진행도 보상으로 가운데·위 줄의 안정적인 무충돌 안착까지 이어지지 않아 종료했다. [마지막 검증](../../runs/experiments/shelf_stage2_clearance_progress/ppo/validation_25559040.json) · [학습 그래프](../../runs/experiments/shelf_stage2_clearance_progress/ppo/reports/stage2/figures/training_overview.png) · [저장본](../../runs/experiments/shelf_stage2_clearance_progress/ppo/latest/metadata.json)
