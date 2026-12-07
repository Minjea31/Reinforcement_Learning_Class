# 책장 PPO 9개 종료 분석

2026년 12월 3일 07:52~07:53 KST에 책장 PPO 9개를 저장한 뒤 종료했다. 각 실험의 마지막 정책과 옵티마이저, 정규화 정보, 환경 상태는 원래 실행 폴더의 `latest`에 있다. 종료 스텝과 저장 스텝이 일치하는지 확인했고, 칸 높이 +3cm PPO의 최고 체크포인트를 발표 자료 폴더에 별도로 복사했다.

## 종료 시점과 검증 결과

| 실험 | 단계·난도·목표 | 종료 스텝 | 해당 난도 스텝 | 완료 학습 에피소드 | 같은 조건 검증 횟수 | 최고·마지막 | 최근 10회 평균 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2단계 칸별 경유점 보상 PPO | 2·1 안착 | 28,948,480 | 4,274,176 | 179,231 | 130 | 6/18 · 3/18 | 3.2/18 |
| 2단계 무충돌 정렬·삽입 PPO | 2·1 안착 | 27,486,208 | 13,658,112 | 71,332 | 416 | 6/18 · 5/18 | 5.0/18 |
| 최종보스 · 2단계 시작 PPO | 2·1 안착 | 26,314,752 | 12,584,960 | 76,353 | 384 | 6/18 · 6/18 | 5.5/18 |
| 칸 높이 +3cm · 최종보스 2단계 PPO | 2·1 안착 | 24,723,456 | 10,108,928 | 96,376 | 308 | 8/18 · 8/18 | 7.9/18 |
| 혼합 시작 · 256×256×256 · 시드 31 | 1·0 1cm 들기 | 589,824 | 589,824 | 717 | 12 | 11/18 · 0/18 | 0/18 |
| 혼합 시작 · 256×256 · 시드 51 | 1·0 0.1초 파지 | 602,112 | 602,112 | 744 | 18 | 12/18 · 1/18 | 2.9/18 |
| 파지 정책 이전 · 2단계 · 시드 31 | 2·0 안착 | 589,824 | 589,824 | 802 | 17 | 0/18 · 0/18 | 0/18 |
| 파지 정책 이전 · 2단계 · 시드 41 | 2·0 안착 | 393,216 | 393,216 | 497 | 11 | 0/18 · 0/18 | 0/18 |
| 파지 정책 이전 · 2단계 · 시드 51 | 2·0 안착 | 374,784 | 374,784 | 423 | 11 | 0/18 · 0/18 | 0/18 |

종료 스텝에는 체크포인트에서 이어받은 학습 스텝이 포함될 수 있다. 검증 수와 점수는 종료 당시 단계, 난도, 하위 목표, 안착 조건을 맞춘 결과다. 학습이 멈춘 시점의 저장 스텝과 마지막 완료 검증 스텝은 [원본 요약 CSV](../../runs/archives/shelf_stopped_2026-12-03_followup/summary.csv)에 함께 기록했다.

## 발표 자료

- 검증 성공률 추이 [PNG](../../runs/archives/shelf_stopped_2026-12-03_followup/validation_by_model.png) · [SVG](../../runs/archives/shelf_stopped_2026-12-03_followup/validation_by_model.svg)
- 마지막 완료 검증의 실패 유형 [PNG](../../runs/archives/shelf_stopped_2026-12-03_followup/last_validation_failures.png) · [SVG](../../runs/archives/shelf_stopped_2026-12-03_followup/last_validation_failures.svg)
- [검증 회차별 원본 CSV](../../runs/archives/shelf_stopped_2026-12-03_followup/validation_current_level.csv) · [마지막 검증의 에피소드별 결과 CSV](../../runs/archives/shelf_stopped_2026-12-03_followup/last_validation_episodes.csv)
- [칸 높이 +3cm 모델 최고 체크포인트와 검증 백업](../../runs/archives/shelf_stopped_2026-12-03_followup/checkpoints/shelf_final_boss_stage2_tall_best/)

성공률 그래프는 마지막 난도와 하위 목표에 진입한 뒤의 스텝을 사용한다. 옅은 선은 개별 검증, 굵은 선은 최근 최대 10회 평균, 점선은 승급 기준 80%다. 각 검증은 같은 색 9가지를 두 번씩 평가한다. 같은 고정 배치에서 정책이 얼마나 재현성 있게 통과했는지를 보여준다.

## 공통 환경, 학습 및 보상

1kg 물체를 한 팔로 집어 세로 3×3 책장의 같은 색 칸에 안착시키는 과제다. 이 9개 PPO는 각각 MuJoCo CPU 환경 하나, 관측 77개, 어깨·팔꿈치 6축과 집게에 대한 연속 행동 7개를 사용했다. rollout은 2,048스텝, PPO 학습률은 0.00003, 할인율은 0.999, GAE는 0.95, 클립 범위는 0.1이었다. 에피소드는 최대 2,000스텝이고, 32,768스텝마다 18개 고정 배치를 검증했다. 동일 난도에서 15/18 이상을 두 번 연속 달성해야 승급한다. [PPO 설정](../../training/algorithms.py) · [책장 학습 및 승급 코드](../training/shelf_worker.py)

- 1단계에서는 빈 집게로 시작한다. 접근·정렬, 안정 파지, 들기의 진행도 최고값이 갱신될 때 각각 6·8·14를 곱한다. 중앙·깊은 파지는 안정 파지 후 품질 개선에 에피소드당 최대 **+3점**을 준다. 난도 0의 하위 목표는 0.1초 파지, 1cm 들기, 3cm 들기, 3cm에서 1초 유지 순이다.
- 2단계 검증은 카탈로그의 파지 상태를 복원해 시작한다. 초기 상태에 파지·들기 이력이 기록되므로 이후의 파지 유지 성능은 낙하, 삽입, 안착 등의 지표로 살펴야 한다. 종료 당시의 안착 판정은 목표 칸에서 집게가 물체와 떨어지고 선반 지지 및 속도 조건을 처음 충족한 시점이다. 물체 중심과 지지 조건을 충족한 일부 돌출도 허용하고, 팔·집게에 책장 접촉 이력이 있으면 무충돌 성공에서 제외한다.
- 기본 성공 **+120점**, 실패 **−25점**, 시간 행동당 **−0.004점**을 사용했다. 일반 충돌, 토크 적분, 집게 힘 적분도 감점했다. 아래 2단계 변형들은 별도로 팔·집게와 책장이 닿기 시작할 때 **−0.50점**, 연속 접촉에는 행동당 **−0.05점**을 적용했다. 접촉 이력이 있는 올바른 안착의 성공 보너스는 0점이며, 테이블 낙하 후 1초 동안 재파지 조건을 충족하지 못하면 종료된다. [기본 보상과 성공 조건](../simulation/shelf_sorting.py) · [무충돌 판정·보상](../simulation/shelf_clear_insertion.py) · [테이블 낙하 복구](../simulation/shelf_tactile.py)

## 모델별 종료 이유

### 1. 2단계 칸별 경유점 보상 PPO

무충돌 삽입 PPO의 11,337,728스텝 정책에서 분기했다. 목표 색 칸마다 입구 바깥에서 선반 안쪽까지 6개 경유점을 사용했다. 경로에 투영한 전진율이 높고 측면 오차가 작을수록 운반 잠재값이 최대 16점까지 커진다. 칸 안쪽에서는 입구 정렬 품질을 반영한다. 별도로 정렬·삽입·안쪽 하강 잠재값의 변화도 보상에 넣었다. [경유점과 보상 구현](../simulation/shelf_insertion_variants.py)

난도 0을 24,674,304스텝에 통과했다. 난도 1의 마지막 검증은 3/18이며, 삽입 이후를 포함해 테이블 복구 시간 초과 6건, 접촉 이력이 있는 올바른 안착 4건, 삽입 미완료 2건, 오분류 2건, 바닥 낙하 1건이었다. 최근 10회 성공 32건은 전부 아래 줄이었다. 경유점 보상으로 위·가운데 줄의 안착까지 개선되지 않아 종료했다. [최고 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_stage2_waypoint_insertion/best.json) · [마지막 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_stage2_waypoint_insertion/last.json)

### 2. 2단계 무충돌 정렬·삽입 PPO

목표 칸 위치 입력 PPO의 11,206,656스텝 정책에서 분기했다. 중앙 파지를 유지하며 운반 진행을 높이면 최대 **+3점**을 받는다. 입구 정렬, 최소 5mm 여유가 있는 삽입, 내부 하강에서 진행도의 최고값을 갱신하면 각 항목에 최대 **+6·+16·+8점**을 적용했다. [무충돌 정렬·삽입 보상](../simulation/shelf_clear_insertion.py)

13,828,096스텝에 난도 0을 통과했다. 난도 1은 약 1,366만 스텝 동안 최고 6/18, 최근 10회 모두 5/18이었다. 마지막 검증은 목표 칸 안착 8회 중 3회가 팔·집게의 접촉 이력으로 제외됐다. 오분류 5회, 복구 시간 초과 3회, 삽입 미완료 2회도 있었다. 아래 줄 밖으로 성능이 확장되지 않아 종료했다. [최고 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_stage2_clear_insertion/best.json) · [마지막 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_stage2_clear_insertion/last.json)

### 3. 최종보스 · 2단계 시작 PPO

무충돌 삽입 PPO의 12,648,448스텝 정책에서 시작했다. 1단계를 수행할 경우 중앙·깊은 파지를 보상하고, 이번에 실행한 2단계에서는 무충돌 정렬·삽입·하강 보상을 사용했다. 13,729,792스텝에 난도 0을 통과했다.

마지막은 6/18로 최고 성공 횟수에 도달했다. 다만 최근 10회의 성공 55건이 모두 아래 줄이었고 평균은 5.5/18이었다. 마지막 실패는 삽입 미완료 5건, 복구 시간 초과 3건, 접촉 이력이 있는 안착 2건, 오분류 2건이다. 난도 1에서 1,258만 스텝을 사용한 상태에서 추가 학습이 위·가운데 줄의 성과로 이어진 근거가 부족했다. [최고 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_final_boss_stage2/best.json) · [마지막 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_final_boss_stage2/last.json)

### 4. 칸 높이 +3cm · 최종보스 2단계 PPO

기본 높이 최종보스가 난도 0을 통과한 13,729,792스텝 정책을 이어받고, 칸 높이를 3cm 늘린 배치에서 같은 보상 계열을 사용했다. 14,614,528스텝에 난도 0을 통과했다. 난도 1에서 1,010만 스텝을 사용했고, 마지막 10회 평균은 7.9/18이었다.

최근 10회 합산 성공은 위 줄 **19/60**, 가운데 줄 **0/60**, 아래 줄 **60/60**이었다. 마지막 18회에서는 오분류 8건, 복구 시간 초과 2건이 발생했다. 마지막 2,500개 학습 에피소드 표본에서도 가운데 줄 목표를 아래 줄에 놓는 사례가 반복됐다. 높이를 늘린 결과는 이 실험군의 비교 기준으로 남기되, 가운데 줄에서 개선 없이 정체됐으므로 장기 학습을 종료했다. **24,182,784스텝**의 최고 정책과 검증을 아래 폴더에 독립적으로 보존했다. [최고 체크포인트 백업](../../runs/archives/shelf_stopped_2026-12-03_followup/checkpoints/shelf_final_boss_stage2_tall_best/metadata.json) · [마지막 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_final_boss_stage2_tall/last.json)

### 5. 혼합 시작 · PPO 256×256×256 · 시드 31

은닉층을 3개로 늘리고 동일한 중앙·깊은 파지 및 들기 보상을 적용했다. 파지 하위 목표를 163,840스텝에 통과했다. 1cm 들기에서 196,608스텝에 11/18을 기록했으나, 이후 최근 10회가 연속 0/18이었다. 마지막 검증 18회 모두 안정 파지에서 실패했다. 1cm 하위 목표에서 약 42.6만 스텝을 써도 초기 성과가 재현되지 않아 종료했다. [최고 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_mixed_stage1_deep_31/best.json) · [마지막 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_mixed_stage1_deep_31/last.json)

### 6. 혼합 시작 · PPO 256×256 · 시드 51

2개 은닉층과 동일한 1단계 보상을 사용한 시드 비교군이다. 파지 목표에서 229,376스텝에 12/18을 기록한 뒤, 종료 시점에는 1/18이었다. 최근 10회 평균이 2.9/18로 내려갔고 마지막 18개 중 17개가 안정 파지에 실패했다. 첫 하위 목표에서 지속적으로 성능이 떨어져 종료했다. [최고 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_mixed_stage1_standard_51/best.json) · [마지막 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_mixed_stage1_standard_51/last.json)

### 7. 1단계 파지 정책 이전 · 2단계 · 시드 31

세 이전 실험은 모두 1단계 마지막 난도에서 **17/18**을 기록한 7,143,424스텝 PPO에서 시작했다. 같은 256×256 구조에서 기존 입력 66개에 대응하는 가중치를 복사하고, 추가한 11개 관측 항목의 입력 가중치는 0으로 초기화했다. 학습에서는 약 절반의 에피소드를 선반 안쪽 파지 상태로 시작했고, 검증은 표준 난도 0 파지 배치를 사용했다. 2단계에는 최종보스의 무충돌 정렬·삽입 보상을 적용했다. [정책 이전 코드](../training/shelf_pickup_transfer.py) · [혼합 초기 상태 코드](../simulation/shelf_mixed_starts.py)

시드 31은 17회 검증에서 모두 0/18이었다. 마지막 검증은 삽입 미완료 8건, 테이블 복구 시간 초과 6건, 바닥 낙하 4건이었다. 칸 안에서 잡고 시작한 학습 381회에서도 성공은 0회였다. [마지막 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_mixed_stage2_pickup_standard_31/last.json)

### 8. 1단계 파지 정책 이전 · 2단계 · 시드 41

같은 정책 이전과 보상 설정으로 검증 11회가 모두 0/18이었다. 마지막 18회는 바닥 낙하 7건, 삽입 미완료 6건, 복구 시간 초과 4건, 접촉 이력이 있는 목표 칸 안착 1건이었다. 칸 안 시작 학습 229회에서 성공이 없었다. [마지막 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_mixed_stage2_pickup_standard_41/last.json)

### 9. 1단계 파지 정책 이전 · 2단계 · 시드 51

동일 조건의 세 번째 시드에서 검증 11회가 모두 0/18이었다. 마지막 검증은 복구 시간 초과 11건, 삽입 미완료 4건, 바닥 낙하 2건, 접촉 이력이 있는 목표 칸 안착 1건이었다. 칸 안 시작 학습 191회에서 성공이 없었다. 세 시드 합계로 선반 안에서 잡은 채 시작한 801회도 0회 성공이었다. 파지 정책을 이전하고 안쪽에서 시작하는 구성을 반복했지만, 유지·정렬·내려놓기의 후반 동작까지 성과가 이어지지 않아 세 실험을 종료했다. [마지막 검증](../../runs/archives/shelf_stopped_2026-12-03_followup/validation/shelf_mixed_stage2_pickup_standard_51/last.json)

## 로컬 체크포인트와 검증 보존

| 실험 | 마지막 저장본 | 마지막 완료 검증 스텝 |
|---|---|---:|
| 칸별 경유점 | [체크포인트](../../runs/experiments/shelf_stage2_waypoint_insertion/ppo/latest/metadata.json) | 28,934,144 |
| 무충돌 정렬·삽입 | [체크포인트](../../runs/experiments/shelf_stage2_clear_insertion/ppo/latest/metadata.json) | 27,459,584 |
| 최종보스 기본 높이 | [체크포인트](../../runs/experiments/shelf_final_boss_stage2/ppo/latest/metadata.json) | 26,312,704 |
| 최종보스 +3cm | [체크포인트](../../runs/experiments/shelf_final_boss_stage2_tall/ppo/latest/metadata.json) | 24,707,072 |
| 혼합 시작 3층 · 시드 31 | [체크포인트](../../runs/experiments/shelf_mixed_stage1_deep_31/ppo/latest/metadata.json) | 557,056 |
| 혼합 시작 2층 · 시드 51 | [체크포인트](../../runs/experiments/shelf_mixed_stage1_standard_51/ppo/latest/metadata.json) | 589,824 |
| 2단계 이전 · 시드 31 | [체크포인트](../../runs/experiments/shelf_mixed_stage2_pickup_standard_31/ppo/latest/metadata.json) | 557,056 |
| 2단계 이전 · 시드 41 | [체크포인트](../../runs/experiments/shelf_mixed_stage2_pickup_standard_41/ppo/latest/metadata.json) | 360,448 |
| 2단계 이전 · 시드 51 | [체크포인트](../../runs/experiments/shelf_mixed_stage2_pickup_standard_51/ppo/latest/metadata.json) | 360,448 |

## 웹 정리

2026년 12월 3일 08:02 KST에 종료한 9개가 웹 실험 목록에서 제거됐는지 확인했다. 해당 실험의 실시간 화면, 학습 기록, 그래프와 서버에 저장된 평가 리플레이도 정리했다. [웹 삭제 확인 기록](../../runs/archives/shelf_stopped_2026-12-03_followup/web_cleanup.json)
