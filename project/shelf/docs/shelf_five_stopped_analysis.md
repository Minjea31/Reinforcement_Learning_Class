# 책장 PPO 5개 종료 분석과 발표 자료

2026년 12월 3일 01:05 KST에 충돌 예측, 이전 직각 삽입·낙하 복구, 접촉력 센서, 역순 삽입, 1단계 시작 최종보스 PPO를 저장 후 종료했다. 각 실행의 마지막 저장본과 마지막으로 완료된 고정 검증을 대조했다.

## 발표용 그래프와 원본

- [같은 난도 내 성공률 추이 PNG](../../runs/archives/shelf_stopped_2026-12-03/validation_by_model.png) · [확대용 SVG](../../runs/archives/shelf_stopped_2026-12-03/validation_by_model.svg)
- [마지막 검증의 실패 유형 PNG](../../runs/archives/shelf_stopped_2026-12-03/last_validation_failures.png) · [확대용 SVG](../../runs/archives/shelf_stopped_2026-12-03/last_validation_failures.svg)
- [모델별 결과 요약 CSV](../../runs/archives/shelf_stopped_2026-12-03/summary.csv) · [종료 난도 검증 집계 CSV](../../runs/archives/shelf_stopped_2026-12-03/validation_current_level.csv)

성공률 그래프의 가로축은 종료 당시 난도에서 수집한 스텝이다. 옅은 선은 개별 검증, 굵은 선은 최근 10회 평균, 점선은 승급 기준 80%다. 실패 유형 그래프는 마지막 완료 검증의 에피소드 18개를 결과별로 표시한다.

## 공통 환경과 성공 기준

한 팔이 1kg 물체를 들어 올리고 장애물 없는 세로 3×3 책장의 같은 색 칸에 넣는 과제다. MuJoCo CPU 환경 하나에서 PPO 하나씩 학습했다. 연속 행동 7개는 어깨 3축, 팔꿈치 3축, 집게 벌림의 증분 목표다. rollout은 2,048스텝, 학습률은 0.00003, 할인율은 0.999, GAE는 0.95, 클립 범위는 0.1이었다. 행동 간격은 0.02초, 에피소드 제한은 2,000스텝이다. 고정 배치 18개는 9색을 두 번씩 포함하고, 32,768스텝마다 검증했다. 난도 승급에는 연속 두 번 **15/18 이상**이 필요했다. [시뮬레이터](../simulation/shelf_sorting.py) · [PPO 설정](../../training/algorithms.py) · [승급 로직](../training/shelf_worker.py)

- **1단계**는 빈 집게에서 시작한다. 양쪽 패드의 접촉력이 각각 0.5N을 초과하는 상태를 0.1초 유지해야 파지로 집계한다. 최종 목표는 물체 바닥을 테이블에서 3cm 이상 높인 상태로 1초 유지하는 것이다.
- **2단계**는 카탈로그에서 실제 파지 상태를 복원해 시작한다. 같은 색 칸에서 집게가 떨어지고, 물체가 선반 바닥에 지탱되며 속도가 안정 범위에 들어오면 안착이다. 종료 당시 설정은 이 조건을 첫 스텝에 만족하면 종료하며, 물체 중심이 입구에서 1cm 이상 안쪽에 있고 선반이 중심 앞뒤를 지탱하면 일부 돌출도 허용한다.
- **무충돌 성공**은 올바른 안착까지 팔·집게가 책장과 한 번도 접촉하지 않은 경우다. 충돌 예측, 이전 직각 삽입, 역순 삽입이 이 기준을 사용한다. 접촉력 센서 PPO는 일반 안착, 1단계 최종보스는 안정 파지·들기·유지로 평가한다.

관측은 접촉력 센서 66개, 나머지 네 모델 77개다. 77개 모델은 기본 상태 64개, 두 패드 접촉력, 목표 칸과 현재 물체의 상대 위치 3개, 입구 여유·접촉 이력·진행도 8개를 사용한다.

### 공통 보상

기본 진행 보상은 접근·정렬, 파지, 들기, 운반, 삽입에서 이전 최고 진행도를 넘긴 양에 각각 **6·8·14·16·16**을 곱해 합산했다. 운반·삽입 보상은 2단계부터 활성화된다. 성공은 **+120점**, 바닥 낙하·오분류·복구 타임아웃 등 실패는 **−25점**이다. 시간 비용은 행동당 **−0.004점**이고, 일반 충돌 비용은 `−0.5 × 0.02 × min(5, 접촉 쌍 수)`다. 토크와 집게 힘은 시간 적분값에 각각 `−0.30 × 힘 비용 배율`, `−0.025 × 힘 비용 배율`을 곱했다. 1·2단계의 배율은 0.2다.

무충돌 변형은 일반 접촉 비용에 더해 팔·집게가 책장에 닿기 시작한 행동에 **−0.50점**, 접촉이 이어지는 행동마다 **−0.05점**을 적용했다. 접촉 이력이 있는 안착은 종료되며, +120점 성공 보상과 무충돌 성공 집계에서 제외된다. [기본 보상](../simulation/shelf_sorting.py) · [무충돌 보상](../simulation/shelf_clear_insertion.py)

## 종료 시점 비교

| 실험 | 단계·난도 | 저장 스텝 | 이 난도 스텝 | 완료 학습 에피소드 | 이 난도 검증 수 | 최고 | 마지막 | 최근 10회 평균 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 충돌 예측 PPO | 2·1 | 17,717,248 | 5,101,568 | 16,380 | 155 | 8/18 | 0/18 | 0/18 |
| 이전 직각 삽입·낙하 복구 PPO | 2·1 | 17,498,112 | 3,735,552 | 4,856 | 113 | 7/18 | 1/18 | 0.4/18 |
| 접촉력 센서 PPO | 2·1 | 32,419,840 | 14,004,224 | 23,064 | 427 | 8/18 | 2/18 | 1.9/18 |
| 역순 삽입 PPO | 2·1 | 23,851,008 | 7,139,328 | 118,958 | 217 | 5/18 | 2/18 | 2/18 |
| 1단계 시작 최종보스 PPO | 1·1 | 13,856,768 | 13,430,784 | 7,509 | 409 | 12/18 | 7/18 | 2.4/18 |

저장 스텝에는 이어받은 체크포인트의 스텝이 포함된다. 학습 에피소드 수는 해당 실행 폴더의 완료 기록이다. 검증 횟수와 성공률은 종료 당시 단계·난도와 안착 조건을 맞춰 집계했다. 마지막 저장 스텝과 마지막 완료 검증 스텝을 각각 기록했다.

## 1. 충돌 예측 PPO

**보상과 제어.** 다음 0.02초의 명령을 별도 MuJoCo 상태에서 시험해, 책장과의 거리가 안전 여유 4mm보다 작거나 충돌이 예측되면 우회 명령을 검토했다. 행동을 바꾸면 **−0.02점**, 예측 충돌이 해소되지 않으면 추가 **−0.05점**을 적용했다. 목표 칸 입구로의 운반 진행은 최대 **+16점**, 중앙 파지를 유지하며 입구로 다가가는 진행은 최대 **+3점**이다. 입구 정렬 **+6**, 여유 있는 삽입 깊이 **+16**, 충분히 들어간 뒤 하강 **+8**은 최고 진행의 개선분으로 계산했다. 테이블에 떨어진 뒤 1초 동안 재파지하지 못하면 종료했다. [충돌 예측 코드](../simulation/shelf_insertion_variants.py#L21) · [정렬·삽입 보상](../simulation/shelf_clear_insertion.py)

**진행과 종료 이유.** 누적 11,337,728스텝의 무충돌 삽입 정책에서 시작해 12,615,680스텝에 난도 0을 통과했다. 난도 1 최고는 **8/18**, 마지막 75회는 **연속 0/18**이었다. 마지막 검증에서 **13개가 팔·책장 접촉을 피했고 안착은 0개**였다. 실패는 삽입 미완료 10개, 낙하 복구 타임아웃 8개였다. 접촉을 피한 횟수와 작업을 완주한 횟수가 크게 갈라진 상태가 이어져 종료했다. [최고 체크포인트 검증](../../runs/experiments/shelf_stage2_collision_preview/ppo/validation_13991936.json) · [마지막 완료 검증](../../runs/experiments/shelf_stage2_collision_preview/ppo/validation_17694720.json)

## 2. 이전 직각 삽입·낙하 복구 PPO

**보상과 제어.** 충돌 예측 PPO의 13,762,560스텝 정책을 2단계 난도 1에서 이어받았다. 전진 전 손바닥과 물체에 5mm 이상 여유가 있을 때, 실제 집게 이동의 안쪽 방향 코사인 `c`로 삽입 진행 보상에 `clip((c − 0.90) / 0.10, 0, 1)`을 곱했다. 직각에 가까울수록 점수가 커졌고 접촉·측면 이동·뒤로 이동에는 이 보상이 0점이었다.

테이블 낙하 시 **−5점**을 적용하고 복구 시간은 5초였다. 현재 물체로 접근 **+1**, 안정 파지 **+2**, 테이블에서 3cm 들기 **+2**의 진행도에 따라 에피소드당 최대 **+5점**을 지급했다. 훈련은 잡은 상태로 시작하는 기존 2단계 배치를 사용했다. [직각·복구 보상 코드](../simulation/shelf_insertion_variants.py#L161)

**진행과 종료 이유.** 최고는 **7/18**, 마지막은 **1/18**이었다. 최종 검증에서 15개가 접촉을 피했고 3개가 안착했으며, 안착한 3개 중 2개는 접촉 이력으로 탈락했다. 전체 검증의 테이블 낙하 **769회 중 3회**만 실제로 다시 잡아 들어 올렸다. 복구가 기록된 에피소드의 최종 성공은 0건이었다.

기본 삽입 최고 깊이를 먼저 올린 뒤 각도 계수를 적용했기 때문에, 보상이 0점인 비스듬한 동작도 기록을 차지했다. 이후 같은 깊이까지 직각으로 다시 들어가도 보상을 받을 수 있는 구간이 줄었다. 앞선 재생 점검에서 한 에피소드가 깊이 기록을 78번 올리는 동안 직각 삽입 보상은 한 번도 지급되지 않았다. 별도 입구 정렬 실험에서 유효한 전진만 기록에 반영하도록 변경했다. [최고 검증](../../runs/experiments/shelf_stage2_straight_insertion/ppo/validation_13991936.json) · [마지막 완료 검증](../../runs/experiments/shelf_stage2_straight_insertion/ppo/validation_17465344.json)

## 3. 접촉력 센서 PPO

**보상과 관측.** 기본 관측 64개에 집게 패드 두 곳의 물체 접촉 법선력을 추가해 **66개 입력**을 사용했다. 힘 `F`는 `log(1 + min(F, 200)) / log(201)`로 정규화했다. 2단계 운반·삽입은 공통 진행 보상을 사용했다. 1단계 전용인 중앙·깊은 파지 개선분 최대 **+3점**은 9,811,968스텝에 활성화됐다. 앞선 1단계 통과는 이 항목을 적용하기 전 기록이다. [접촉력 관측](../simulation/shelf_tactile.py) · [파지 품질 계산](../../simulation/grasp_quality.py)

**진행과 종료 이유.** 7,143,424스텝에 1단계 마지막 난도를, 18,415,616스텝에 2단계 난도 0을 통과했다. 난도 1 최고는 **8/18**, 마지막은 **2/18**이었다. 실패 16개 중 삽입 미완료 13개, 오분류 2개, 낙하 1개였다. 18개 모두 파지와 들기 이력이 있었으며, 2단계는 이미 파지한 상태에서 시작하므로 이 값에는 초기 상태가 반영된다. 같은 난도에서 약 1,400만 스텝을 사용한 뒤에도 성공률이 낮아 종료했다. [2단계 난도 0 통과](../../runs/studies/shelf_tactile/ppo_a2c_shelf_curriculum/ppo/validation_18415616.json) · [최고 검증](../../runs/studies/shelf_tactile/ppo_a2c_shelf_curriculum/ppo/validation_18710528.json) · [마지막 완료 검증](../../runs/studies/shelf_tactile/ppo_a2c_shelf_curriculum/ppo/validation_32407552.json)

## 4. 역순 삽입 PPO

**보상과 배치.** 물체를 든 상태에서 검증한 입구 근처와 선반 내부의 자세를 일부 훈련 초기 상태로 사용했다. 초반에는 선반 안에서 놓는 경험을 자주 주고, 전체 훈련 리셋이 쌓일수록 보조 시작을 줄였다. 난도 1에서 보조 시작 확률은 리셋 수에 따라 약 **59%에서 21%** 사이이며 후기에는 하한에 수렴한다. 평가는 일반 고정 배치를 사용했다.

보상은 상태 점수 Φ의 변화량 `0.999 × Φ(다음 상태) − Φ(현재 상태)`를 썼다. 바깥 접근과 정렬된 운반 **16**, 입구 정렬 **6**, 여유 있는 삽입 **16**, 안쪽 하강 **8**을 상태 점수의 상한으로 두었다. 하강 점수는 물체의 뒤쪽이 입구를 넘고 좌우 여유를 확보했을 때 바닥에 가까워지고 흔들림이 줄수록 커졌다. [보조 시작 배치](../simulation/shelf_insertion_variants.py#L335) · [상태 점수 보상](../simulation/shelf_clear_insertion.py#L216)

**진행과 종료 이유.** 11,337,728스텝에서 시작해 16,711,680스텝에 난도 0을 통과했다. 난도 1에서 약 714만 스텝을 사용했고, 최고는 **5/18**, 마지막 10회는 모두 **2/18**이었다. 최신 검증의 물리적 안착 8개 중 6개가 접촉 이력으로 실패했다. 나머지 실패는 삽입 미완료 4개, 복구 시간 초과 4개, 오분류 2개였다. 선반 안쪽에서 놓는 경험을 준 뒤에도 난도 1 일반 배치의 완주율이 정체돼 종료했다. [난도 0 통과](../../runs/experiments/shelf_stage2_reverse_insertion/ppo/validation_16711680.json) · [난도 1 최고](../../runs/experiments/shelf_stage2_reverse_insertion/ppo/validation_19365888.json) · [마지막 완료 검증](../../runs/experiments/shelf_stage2_reverse_insertion/ppo/validation_23822336.json)

## 5. 1단계 시작 최종보스 PPO

**보상과 난도.** 빈 집게에서 시작해 **0.1초 파지 → 1cm 들기 → 3cm 들기 → 3cm에서 1초 유지** 순으로 학습했다. 접근·정렬은 **+6**, 연속 파지는 **+8**, 파지를 유지한 채 3cm까지 드는 진행은 **+14**까지 받을 수 있었다. 안정 파지 이후 접촉점이 집게 안쪽과 물체 중앙에 가까워지고 양쪽 접촉 법선이 서로 마주 볼수록, 최고 파지 품질의 개선분에 최대 **+3점**을 더했다. 난도 1은 집게가 물체에서 더 멀리 시작해 전 과정을 한 번에 평가했다. [파지·들기 판정](../simulation/shelf_sorting.py#L424) · [깊은 파지 품질](../../simulation/grasp_quality.py)

**진행과 종료 이유.** 131,072스텝에 파지, 229,376스텝에 1cm, 327,680스텝에 3cm, 425,984스텝에 1초 유지를 통과했다. 난도 1 최고는 **12/18**이었다. 마지막 검증의 **7/18**은 종료 직전에 좋아진 기록이며, 최근 10회 평균은 **2.4/18**이었다. 마지막 18개 중 안정 파지에 도달한 건 9개, 3cm를 들고 최종 성공한 건 7개였다. 실패 11개 중 9개가 안정 파지에서 막혔다. 난도 1에서 약 1,343만 스텝을 사용했고, 먼 시작에서 전체 동작을 반복하는 능력이 승급 기준에 도달하지 못해 종료했다. [난도 0 통과](../../runs/experiments/shelf_final_boss_stage1/ppo/validation_425984.json) · [난도 1 최고](../../runs/experiments/shelf_final_boss_stage1/ppo/validation_458752.json) · [마지막 완료 검증](../../runs/experiments/shelf_final_boss_stage1/ppo/validation_13828096.json)

## 발표에서 강조할 결과

1. **충돌 회피, 맞는 칸 안착, 무충돌 안착을 각각 집계한다.** 충돌 예측 모델의 마지막 검증에서는 13개가 접촉을 피하고 0개가 안착했다. 역순 삽입은 8개가 안착하고 2개가 무충돌이었다.
2. **직각 삽입의 유효 전진과 실제 보상 지급을 같이 확인한다.** 이전 버전은 보상 0점인 동작에도 깊이 기록을 갱신했고, 낙하 뒤 재파지·들기 빈도도 낮았다.
3. **난도 전환점을 그래프에 표시한다.** 1단계 세부 목표의 성공과 더 먼 시작에서의 전체 파지를 따로 평가하고, 기준과 난도가 같은 구간의 추이를 비교한다.

## 모델별 저장 자료

| 모델 | 전체 학습 그래프 | 종료 체크포인트 | 마지막 완료 검증 |
|---|---|---|---|
| 충돌 예측 | [2단계 그래프](../../runs/experiments/shelf_stage2_collision_preview/ppo/reports/stage2/figures/training_overview.png) | [메타데이터](../../runs/experiments/shelf_stage2_collision_preview/ppo/latest/metadata.json) | [17,694,720스텝](../../runs/experiments/shelf_stage2_collision_preview/ppo/validation_17694720.json) |
| 이전 직각 삽입·낙하 복구 | [2단계 그래프](../../runs/experiments/shelf_stage2_straight_insertion/ppo/reports/stage2/figures/training_overview.png) | [메타데이터](../../runs/experiments/shelf_stage2_straight_insertion/ppo/latest/metadata.json) | [17,465,344스텝](../../runs/experiments/shelf_stage2_straight_insertion/ppo/validation_17465344.json) |
| 접촉력 센서 | [1단계 그래프](../../runs/studies/shelf_tactile/ppo_a2c_shelf_curriculum/ppo/reports/stage1/figures/training_overview.png) · [2단계 그래프](../../runs/studies/shelf_tactile/ppo_a2c_shelf_curriculum/ppo/reports/stage2/figures/training_overview.png) | [메타데이터](../../runs/studies/shelf_tactile/ppo_a2c_shelf_curriculum/ppo/latest/metadata.json) | [32,407,552스텝](../../runs/studies/shelf_tactile/ppo_a2c_shelf_curriculum/ppo/validation_32407552.json) |
| 역순 삽입 | [2단계 그래프](../../runs/experiments/shelf_stage2_reverse_insertion/ppo/reports/stage2/figures/training_overview.png) | [메타데이터](../../runs/experiments/shelf_stage2_reverse_insertion/ppo/latest/metadata.json) | [23,822,336스텝](../../runs/experiments/shelf_stage2_reverse_insertion/ppo/validation_23822336.json) |
| 1단계 시작 최종보스 | [1단계 그래프](../../runs/experiments/shelf_final_boss_stage1/ppo/reports/stage1/figures/training_overview.png) | [메타데이터](../../runs/experiments/shelf_final_boss_stage1/ppo/latest/metadata.json) | [13,828,096스텝](../../runs/experiments/shelf_final_boss_stage1/ppo/validation_13828096.json) |
