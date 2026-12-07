# 모방학습과 강화학습을 섞은 실험의 종료 분석

2026년 12월 1일 04:49 KST에 실행 중이던 **센서 책장 PPO, 양팔 PPO, 양팔 A2C**를 정상 종료했다. 센서 책장 A2C는 같은 날 03:35 KST에 먼저 종료했다. 네 모델의 최종 상태와 체크포인트 메타데이터가 일치하며, 모델·정규화·재개용 상태 파일의 해시를 확인했다.

## 종료 시점과 마지막 검증

검증 스텝은 마지막으로 완료한 검증을 뜻한다. 종료할 때 저장한 모델은 검증 이후에 수집한 스텝까지 포함할 수 있다.

| 실험 | 종료 환경 스텝 | 완료 학습 에피소드 | 도달 지점 | 마지막 완료 검증 |
|---|---:|---:|---|---:|
| 센서 책장 PPO | 11,042,816 | 6,673 | 1단계 난도 1 | 11,010,048스텝 · **0/18** 성공 |
| 센서 책장 A2C | 10,305,536 | 5,196 | 1단계 난도 0 · 1cm 들기 | 10,289,152스텝 · **0/18** 성공 |
| 양팔 PPO | 4,272,303 | 7,659 | 1단계 난도 2 | 4,259,840스텝 · **17/50** 성공 |
| 양팔 A2C | 4,526,569 | 9,056 | 1단계 난도 1 | 4,521,984스텝 · **11/50** 성공 |

## 환경, 학습과 보상

- **센서 책장**은 장애물 없는 세로 책장에 한 팔로 1kg 물체를 옮기는 과제다. 관측 66개에는 양쪽 패드 접촉력이, 행동 7개에는 두 관절의 목표 변화와 집게 벌림 변화가 들어간다. 난도 0은 파지, 1cm 들기, 3cm 들기, 1초 유지 순서다. 최고 진행도를 높이면 접근·정렬 6, 파지 8, 들기 14, 운반 16, 삽입 16의 배율을 적용한다. 성공은 +120점, 낙하·오배치는 −25점이다. 시간·충돌·토크·집게 힘 비용을 적용했다. 책장 PPO는 9,216,000스텝, A2C는 9,093,120스텝부터 최대 +3점의 중앙 깊은 파지 보상을 적용했다. [책장 보상과 성공 판정](../shelf/simulation/shelf_sorting.py)
- **양팔**은 1kg 물체를 잡고 들어 올리는 1단계에서 진행했다. 파지, 초기 높이 변화, 들어 올린 뒤의 안정성과 유지에 진행도 보상을 주는 `lift_progress`를 사용했다. 성공은 +100점, 낙하는 −25점이다. 양팔 PPO는 3,604,480스텝, A2C는 3,823,228스텝부터 깊은 파지 보상을 적용했다. 각 모델은 시드 31, 환경 1개, 2,048스텝 롤아웃으로 학습했다. [양팔 보상 코드](../dual_arm/simulation/reward_design.py) · [학습 설정](../training/algorithms.py)
- **모방학습**은 첫 목표와 새 세부 목표마다 성공을 재현한 시범 5개의 연속 행동을 20 epoch 동안 MSE로 복제했다. Adam 학습률은 0.0003, 미니배치는 256이다. 복제 전과 후에 같은 배치를 평가하고, 복제한 정책으로 강화학습을 진행했다. 두 번 연속 80% 이상이면 승급했다. 책장은 18개, 양팔은 50개로 평가했다. [행동 복제 및 승급 코드](../training/demonstration_study.py) · [성공 시범 생성 코드](../training/demonstration_data.py)

## 성능이 하락한 이유

**첫 파지를 빠르게 배운 효과는 있었다.** 책장 PPO와 A2C는 강화학습 0스텝에서 모방만으로 같은 검증 배치에서 0/18에서 13/18로 올랐다. 책장 PPO는 첫 파지를 65,536스텝에 통과했다. 양팔도 첫 복제 뒤 안정 파지가 증가했지만 최종 들기·유지 성공은 두 모델 모두 1/50이었다.

**다음 목표에서의 재복제가 이미 학습한 동작을 약화시켰다.** 표의 각 행은 같은 정책, 환경 스텝, 세부 목표, 검증 시드를 사용한 복제 직전과 직후다. 두 검증 사이에는 행동 복제만 수행했다.

| 시험 | 모방 직전 | 모방 직후 | 안정 파지 전 → 후 |
|---|---:|---:|---:|
| 책장 PPO · 1cm 들기 | 17/18 | **1/18** | 18/18 → 2/18 |
| 책장 PPO · 1초 유지 | 18/18 | **0/18** | 18/18 → 6/18 |
| 책장 A2C · 1cm 들기 | 14/18 | **7/18** | 15/18 → 13/18 |
| 양팔 PPO · 난도 1 | 14/50 | **4/50** | 31/50 → 28/50 |
| 양팔 PPO · 난도 2 | 14/50 | **0/50** | 24/50 → 16/50 |
| 양팔 A2C · 난도 1 | 17/50 | **5/50** | 32/50 → 19/50 |

책장 PPO의 1cm 들기에서는 복제 직후 18회 중 **16회가 안정 파지 이전에 실패**했다. 1초 유지에서도 18회 중 **12회가 파지 이전에 실패**했다. 책장 A2C의 1cm 들기에서는 안정 파지 후 실패도 1회에서 6회로 늘었다. 잡고 난 이후의 들기까지 함께 약해진 사례다. [전체 전후 검증 데이터](../runs/demonstration_study/analysis/cloning_comparison.csv)

**복제 정책을 고르는 합격 기준이 없었다.** 구현은 새 목표의 성공 시범 5개에서 시범과 정책의 행동 오차를 최소화하고 그 결과를 채택한다. 책장 1cm 시범은 5개 중 4개가 테이블 오른쪽에서 시작했고, 검증은 18개 배치였다. 좁은 시범 분포와 복제 강도가 동작 손실에 영향을 줬을 가능성이 있다. 이 기록에서 직접 확인한 것은 복제 직후 성능 하락이며, 시범의 수·배치·학습량 중 어느 요인이 얼마나 기여했는지는 따로 바꿔 시험해야 알 수 있다. [1cm 시범의 시작 배치](../runs/demonstration_study/tactile-shelf/demonstrations/stage-1/level-0-lift_1cm/manifest.json)

**후속 강화학습으로 회복하기까지 많은 스텝이 들었다.** 책장 PPO는 복제 직전 18/18이었던 1초 유지에서 다시 연속 승급 조건을 회복해 난도 0을 통과하기까지 2,686,976스텝을 더 사용했다. 난도 1에서는 행동 복제 직후 5/18이었고 이후 학습 중 최고가 1/18, 마지막이 0/18이었다. 책장 A2C는 1cm 들기의 복제 후 강화학습 검증 310회에서 최고 2/18에 머물렀다. 마지막에는 두 책장 모델 모두 같은 18개 검증 배치에서 안정 파지부터 실패했다. [책장 A2C의 별도 종료 분석](../shelf/docs/shelf_demo_a2c_analysis.md)

**양팔도 진급을 멈춘 구간이 분명했다.** PPO는 난도 0을 884,736스텝, 난도 1을 1,474,560스텝에 통과했다. 난도 2의 마지막은 17/50, 최고도 17/50이었다. A2C는 난도 0을 1,212,416스텝에 통과했지만 난도 1의 학습 중 최고 25/50, 마지막 11/50으로 승급 기준에 미달했다. 관찰한 검증 결과로는 재복제를 목표 전환 때마다 반복하는 방식의 장기 실험을 계속할 근거가 부족했다.

## 순수 강화학습 비교

| 책장 PPO 통과 지점 | 모방학습 + PPO | 순수 PPO |
|---|---:|---:|
| 파지 목표 | 65,536 | 851,968 |
| 1cm 들기 | 7,340,032 | 4,784,128 |
| 난도 0 완료 | 10,551,296 | 4,915,200 |
| 1단계 완료 | 미통과 | 7,143,424 |

센서 책장 순수 PPO와 모방 PPO는 같은 장면 배치 목록과 검증 시드를 사용했다. 초기 목표 순서와 깊은 파지 보상의 도입 시점이 달라 통과 스텝 격차에는 여러 요인이 섞여 있다. 환경 스텝에는 시범 생성·재생·복제에 든 계산량이 포함되지 않는다. 새 실험에서는 이 결과를 근거로 **첫 파지에만 복제를 시험하고 복제 직후 검증이 악화되면 원래 정책을 채택하는 방식**을 비교할 수 있다. [순수 센서 책장 PPO 설정](../runs/studies/shelf_tactile/ppo_a2c_shelf_curriculum/ppo/config.json)

## 그래프와 원자료

| 발표용 이미지 | PNG | SVG |
|---|---|---|
| 네 모델의 검증 성공률 | [PNG](../runs/demonstration_study/analysis/figures/01_validation_progress.png) | [SVG](../runs/demonstration_study/analysis/figures/01_validation_progress.svg) |
| 학습 에피소드의 총보상과 100회 이동평균 | [PNG](../runs/demonstration_study/analysis/figures/02_episode_returns.png) | [SVG](../runs/demonstration_study/analysis/figures/02_episode_returns.svg) |
| 행동 복제 전후 검증 성공률 | [PNG](../runs/demonstration_study/analysis/figures/03_cloning_effect.png) | [SVG](../runs/demonstration_study/analysis/figures/03_cloning_effect.svg) |
| 순수 PPO와 모방 PPO의 통과 스텝 | [PNG](../runs/demonstration_study/analysis/figures/04_shelf_ppo_milestones.png) | [SVG](../runs/demonstration_study/analysis/figures/04_shelf_ppo_milestones.svg) |
| 파지 이전·이후의 실패 횟수 | [PNG](../runs/demonstration_study/analysis/figures/05_grasp_failure_diagnostics.png) | [SVG](../runs/demonstration_study/analysis/figures/05_grasp_failure_diagnostics.svg) |

[전체 검증 CSV](../runs/demonstration_study/analysis/validation_history.csv) · [복제 전후 CSV](../runs/demonstration_study/analysis/cloning_comparison.csv) · [통과 스텝 CSV](../runs/demonstration_study/analysis/shelf_ppo_milestones.csv)

각 모델 폴더에 마지막 체크포인트 `latest/`, 학습 에피소드 `episodes.csv`, 학습 지표 `metrics.csv`, 평가 원본 `validation/`이 있다.

| 모델 | 종료 체크포인트 정보 | 완료 학습 에피소드 |
|---|---|---|
| 책장 PPO | [메타데이터](../runs/demonstration_study/tactile-shelf/ppo/latest/metadata.json) | [CSV](../runs/demonstration_study/tactile-shelf/ppo/episodes.csv) |
| 책장 A2C | [메타데이터](../runs/demonstration_study/tactile-shelf/a2c/latest/metadata.json) | [CSV](../runs/demonstration_study/tactile-shelf/a2c/episodes.csv) |
| 양팔 PPO | [메타데이터](../runs/demonstration_study/dual-arm/ppo/latest/metadata.json) | [CSV](../runs/demonstration_study/dual-arm/ppo/episodes.csv) |
| 양팔 A2C | [메타데이터](../runs/demonstration_study/dual-arm/a2c/latest/metadata.json) | [CSV](../runs/demonstration_study/dual-arm/a2c/episodes.csv) |
