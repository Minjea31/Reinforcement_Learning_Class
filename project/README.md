# 두 팔 로봇 운반 · PPO · A2C · SAC

MuJoCo·Gymnasium에서 두 팔 로봇이 1kg 물체를 잡아 운반하도록 학습합니다. PyTorch 기반 PPO·A2C·SAC가 **각각 독립 환경 1개**를 사용합니다. 관측 105개·연속 행동 14개이며 모델·옵티마이저·정규화·승급·기록을 공유하지 않습니다.

## 설치와 실행

Conda 환경만 사용합니다.

```bash
cd /home/a/Reinforcement_Learning_class/project
conda activate dual-reacher
python -m pip install -r requirements-study.txt
./reconnect_web.sh
./start_three_models.sh
```

각 모델은 **단계마다 최대 1,000만 스텝**을 학습합니다. CPU 물리·CPU 신경망이 기본이며 화면은 웹에서 봅니다. **검증 성공률 80% 이상을 두 번 연속** 달성하면 같은 단계의 다음 레벨로, 레벨 4에서는 다음 단계의 레벨 0으로 넘어갑니다. 다음 단계에 들어갈 때 그 단계의 카운터가 0으로 돌아가며, 모델과 전체 누적 기록은 이어집니다. 80% 미만이면 연속 횟수가 초기화됩니다. 승급은 모델별로 독립입니다. 한 단계의 1,000만 스텝을 사용하고도 그 단계를 통과하지 못하거나, 4단계 레벨 4를 통과하면 종료합니다.

2단계는 그 실행에서 완료한 1단계 정책으로 실제 잡고 든 상태를 준비합니다. 학습하는 모델과 옵티마이저는 계속 이어가며, 그 이전 실험의 체크포인트 경로를 입력할 필요는 없습니다.

재부팅 후에는 같은 폴더에서 다음처럼 재개합니다.

```bash
conda activate dual-reacher
./reconnect_web.sh
./start_three_models.sh --resume
```

완료된 모델은 건너뛰고 남은 모델만 재개합니다. 모델·옵티마이저·관측 정규화와 SAC 리플레이 버퍼를 복원하지만, 진행 중이던 물리 에피소드는 다음 초기화 시드로 새로 시작합니다. 난수 궤적까지 같은 재개는 보장하지 않습니다. 중단은 실행 터미널에서 Ctrl+C입니다.

### PPO·A2C 통합 운반

PPO와 A2C가 같은 1kg 과제를 독립적으로 학습합니다. 한 팔 운반·장애물 우회·양팔 전달을 처음부터 섞고, 80%는 빈 집게, 20%는 실제 파지 상태로 시작합니다. 보상은 [통합 운반 보상](reward.md#통합-운반-보상)을 참고하세요.

```bash
conda activate dual-reacher
./start_unified_study.sh --verify
./start_unified_study.sh
```

검증은 양방향 전달과 안착을 포함한 물리 완주 및 누적 보상 순서를 확인합니다. 통과한 카탈로그가 있으면 검증을 다시 실행할 필요가 없습니다. 단기 학습은 모델당 262,144스텝이며 `runs/studies/ppo_a2c_unified_1kg/`의 `pilot_summary.json`에 결과를 저장합니다.

- 단기 학습 재개는 `./start_unified_study.sh --resume`입니다.
- 장기 학습은 단기 결과를 확인한 뒤 `./start_unified_study.sh --full`로 시작하거나 재개합니다. 모델당 누적 1,000만 스텝이 기본값이고, `--total-steps`로 바꿀 수 있습니다.
- [기존 대시보드](https://dual-reacher-best-replay.lunarknoll21.chatgpt.site/)에서 **PPO·A2C · 통합 운반**을 선택합니다. 인증 서비스 복구는 `./reconnect_web.sh`, 이 실험의 웹 기록·스트림 재연결은 `./start_unified_study.sh --connect`입니다.

근거리 파지 비교는 `./start_unified_study.sh --near --verify`로 훈련용 초기 상태를 검증한 뒤 `./start_unified_study.sh --near`로 시작합니다. 빈 집게 훈련 배치의 절반을 집게가 물체 약 10cm 앞에서 시작하는 상태로 바꿉니다. 보상과 검증 배치는 통합 운반 단기 실험과 같습니다. 모델별 결과와 기존 실험 대비 검증 성공의 증감은 `runs/studies/ppo_a2c_unified_near_pickup/pilot_summary.json`에 저장됩니다.

[최초 진전 보상](reward.md#최초-진전-보상)과 보조 시작 상태를 쓰는 통합 운반 단기 학습은 `./start_unified_study.sh --milestones`입니다. 검증 카탈로그가 필요하면 `./start_unified_study.sh --milestones --verify --workers 4`로 만듭니다. 결과는 `runs/studies/ppo_a2c_unified_milestones/`에 저장합니다.

`./start_unified_study.sh --milestones --full --total-steps 10000000`은 같은 실험을 모델당 누적 1,000만 스텝까지 이어갑니다. 정상 체크포인트 두 세대를 보관하고, 재개 시 시뮬레이터와 난수 상태를 복원합니다. 500만 스텝마다 해당 체크포인트의 검증용 배치 영상을 저장합니다. 중단 후 같은 명령으로 이어가면 저장이 끝난 체크포인트에서 빠진 검증과 영상도 복구합니다.

통합 운반 학습을 스텝 상한 없이 이어가려면 `./start_unified_study.sh --milestones --full --unlimited --web`을 실행합니다.

### PPO·A2C 파지 보상 비교

두 팔을 처음부터 사용할 수 있는 1kg 환경에서 새 [접근·파지 준비 보상](reward.md)을 시험하려면 `./start_grasp_study.sh`를 실행합니다. PPO와 A2C 모두 관측 정규화 통계를 계속 갱신하고, 업데이트마다 환경 스텝 2,048개를 모읍니다. 기본 시험은 1단계 난이도 0에서 모델당 65,536스텝이며 `runs/studies/ppo_a2c_grasp_progress_pilot/`에 기록합니다. `./start_grasp_study.sh --full`은 별도 폴더 `runs/studies/ppo_a2c_grasp_progress/`에서 단계당 최대 1,000만 스텝으로 시작합니다. 같은 실행을 이어갈 때는 해당 명령 뒤에 `--resume`을 붙입니다. 브라우저와 로컬 창 없이 실행하려면 `--no-web --no-local-viewer`를 붙입니다.

물체 바닥의 처음 3cm 들기를 더 크게 평가하는 보상은 `./start_grasp_study.sh --lift`로 시험합니다. 단기 실행은 모델당 65,536스텝을 `runs/studies/ppo_a2c_lift_progress_pilot/`에 저장합니다. `./start_grasp_study.sh --lift --full`은 모델당 단계별 최대 1,000만 스텝을 `runs/studies/ppo_a2c_lift_progress/`에 따로 저장합니다. 이어서 학습하려면 해당 명령 뒤에 `--resume`을 붙입니다.

단계별 학습에서 누적 및 단계별 스텝 상한을 없애려면 `./start_grasp_study.sh --lift --full --unlimited --resume`을 실행합니다. 검증 성공률에 따른 난이도와 단계 승급은 계속 적용됩니다.

## 단일 팔 책장 분류

한 팔로 1kg 물체를 집어 장애물이 없는 세로 3×3 책장의 같은 색 칸에 넣습니다. 위부터 빨강·주황·노랑, 초록·청록·파랑, 보라·분홍·흰색입니다. 모델은 물체 색 9개를 포함해 관측값 64개를 받아 어깨 3축·팔꿈치 3축·집게를 제어합니다.

```bash
conda activate dual-reacher
./run_shelf_simulator.sh
./start_shelf_study.sh --mode both --unlimited --physics-backend cpu --web --local-viewer
```

단계별 PPO·A2C는 아래 순서로 학습합니다. 난도마다 색별 검증 배치 두 개에서 총 18회 평가하고, 성공률 80% 이상을 두 번 연속 달성하면 해당 모델만 승급합니다.

| 단계 | 과제 | 난도 0–4 |
| --- | --- | --- |
| 1 | 빈 집게로 접근해 물체를 집고 3cm 이상 들어 1초 유지 | 집게 시작 높이 6.5, 9.5, 12.5, 15.5, 18.5cm |
| 2 | 파지 상태에서 시작해 같은 색 칸에 놓고, 집게를 뗀 물체가 선반에 안정적으로 지탱되면 종료 | 선반 입구까지 파지 시작 거리 약 4, 8, 12, 18, 24cm |
| 3 | 빈 집게로 전체 과제 수행 | 집게 시작 높이를 높이고, 짧은 운반 배치를 더 자주 뽑는 비율을 줄임 |
| 4 | 전체 과제를 수행하면서 힘 사용량 절약 | 토크·집게 힘 비용 20, 40, 60, 80, 100% |

통합 PPO·A2C는 처음부터 빈 집게, 전체 배치, 힘 비용 100%로 학습합니다. 단계별 모델은 마지막 난도를 통과하면 종료하고, 통합 모델은 사용자가 중단할 때까지 학습합니다. `--unlimited` 대신 `--total-steps 65536`을 쓰면 단기 실험을 실행합니다.

대시보드에서 이름에 **장애물 없음**이 붙은 책장 실험을 선택하면 영상, 에피소드, 평가 상위 10개와 그래프를 볼 수 있습니다. 기록은 `runs/studies/shelf_no_obstacles/`에 저장됩니다. 입력 크기가 바뀌었으므로 새 실험을 처음 열 때는 새 모델을 초기화합니다. 이후 같은 실험을 재개할 때는 `--resume`을 붙입니다. 로컬 학습 창은 그래픽 데스크톱의 터미널에서 열립니다.

`--verify`는 배치의 물리 검증을 실행합니다. GPU 물리 시험은 MuJoCo Warp가 설치된 `dual-reacher-gpu` Conda 환경에서 `--physics-backend auto`로 실행합니다.

### 집게 접촉력 비교

`./start_shelf_study.sh --tactile --mode both --unlimited --physics-backend cpu --web --local-viewer`로 접촉력 실험 네 모델을 시작합니다. 두 패드가 물체에서 받는 수직 접촉력을 각각 200N 기준으로 로그 정규화해 66개 입력을 사용합니다. 동일한 보상과 검증 배치를 사용하며, 체크포인트와 로그는 `runs/studies/shelf_tactile/`에 저장합니다. 웹에서 **접촉력 센서**가 붙은 실험을 선택합니다. 재개할 때는 같은 명령에 `--resume`을 붙입니다.

### 책장 최종보스 PPO

`./start_shelf_final_boss.sh 1`은 1단계에서 시작합니다. `./start_shelf_final_boss.sh 2`는 기존 무충돌 삽입 PPO의 2단계 난도 0 체크포인트에서 이어갑니다. `./start_shelf_final_boss.sh 2 --tall-shelf`는 기존 최종보스의 2단계 난도 0 체크포인트를 사용해 칸 높이가 3cm 더 큰 책장으로 별도 학습합니다. 이 명령을 다시 실행하면 해당 실험의 최근 체크포인트를 이어갑니다.

안착 조건은 [보상 문서](reward.md)에 설명합니다. 종료한 실험의 결과는 [보존 기록](stopped_training_archive.md)에서 확인할 수 있습니다.

## 웹에서 보기

[기존 웹 주소](https://dual-reacher-best-replay.lunarknoll21.chatgpt.site/)에서 PPO·A2C·SAC를 선택합니다. 본인 계정 전용이며 다른 Wi-Fi에서도 접속할 수 있습니다.

팔 마스크 시험은 `./start_masked_study.sh`로 실행합니다. 모델당 **65,536스텝**, 1단계 난도 0에 고정됩니다. 자동 승급을 사용하는 장시간 학습은 `./start_masked_study.sh --full`입니다. 기존 방식과 같이 **단계당 최대 1,000만 스텝**을 사용합니다. PPO·A2C는 평소 2,048스텝을 수집하며 단계 한도에 닿는 마지막 수집은 남은 스텝만 진행합니다. 세 모델은 같은 고정 관측 통계를 사용하고, SAC는 경험 재사용 방식을 유지합니다.

로컬에 모델별 실시간 창이 열립니다. 짧은 시험은 `runs/studies/three_models_1kg_masked/`에 저장되며 최종 양팔 허용 결과는 각 모델의 `final_unmasked_validation.json`에서 볼 수 있습니다. 장시간 학습은 별도의 `runs/studies/three_models_1kg_masked_full/`에서 처음 시작하며 웹 실험 목록의 **한 팔 마스크 · 장시간 학습**에서 확인합니다. 중단한 장시간 실행을 이어갈 때는 `./start_masked_study.sh --full --resume`을 사용합니다. 웹 화면만 사용하려면 `--no-local-viewer`를 붙입니다.

학습 중 로컬에서도 세 모델의 영상 창을 보려면 활성화된 Conda 환경에서 `./show_training_windows.sh`를 실행합니다. 현재 학습의 실시간 영상에 연결하며, 영상 창을 닫아도 학습은 계속됩니다.

활성 실험을 한 창에서 보려면 `./show_training_windows.sh --all`을 실행합니다. 왼쪽에서 실험을 고르면 해당 모델들이 나란히 표시됩니다. 휠로 확대하고, **실시간 3D**에서는 마우스로 드래그해 회전합니다. 실시간 3D 전송은 업데이트된 코드로 학습을 시작하거나 재개할 때부터 연결됩니다.

모방+강화학습을 웹과 로컬 모니터에 연결하려면 별도 터미널에서 `python -B -m web.demonstration_live`를 실행합니다. `./start_demonstration_study.sh --unlimited --resume`으로 이어서 실행하면 강화학습 중 실제 시뮬레이션 영상이 웹과 로컬 모니터에서 바로 갱신됩니다. 시범 준비, 모방학습, 검증 중에는 마지막 자세를 표시합니다.

별도 안정성 비교 실험은 `python -m evaluation.stability_experiment --output runtime/experiments/stability_trial_1`로 실행합니다. PPO·A2C의 최고 모델 복사본에서 기준 설정·정규화 고정·수집량 확대를 조건별 131,072스텝씩 순차 비교합니다. CPU 한 개를 낮은 우선순위로 사용하며 결과 CSV·JSON·PNG·SVG만 남깁니다. 현재 학습이나 웹에는 자동 적용하지 않습니다.

- 모델별 실제 시뮬레이션 영상, 누적 스텝, 현재 난이도, 성공률.
- 에피소드 총보상·성공·길이·힘 사용량과 모델 업데이트 표.
- 학습 중 약 1분마다 갱신하는 모델별 그래프와 종료 후 최종 자료.
- 모델별 최고 검증 정책의 평가 50회 중 상위 10개 영상.

순위 카드의 `평가 에피소드 35`는 보상순 정렬 전 35번째 평가라는 뜻입니다. 학습의 35번째 에피소드는 아닙니다. 각 모델의 최고 도달 난도와 검증 성능으로 정책을 고르므로 서로 다른 난도의 보상을 직접 비교하지 않습니다. 첫 평가 영상은 초기 검증·생성이 끝나면 나타납니다.

1단계의 최고 정책은 성공률 → 안정된 들기율 → 실제 잡기율 → 평균 총보상 순으로 고릅니다. 아직 성공하지 못했어도 물체를 잡는 정책이 가만히 있는 정책보다 우선하며, 선택된 정책의 평가 에피소드 상위 10개는 총보상으로 정렬합니다.

## 저장 위치

기본 실행은 `runs/studies/three_models_1kg_v3/{ppo,a2c,sac}/`에 분리 저장합니다. 첫 실험은 `models/first_trial/`에 보존했고, 중단 이유는 그 안의 `README.md`, 모델별 최종 그래프는 `graph/{ppo,a2c,sac}/`에 있습니다. 현재 실행은 타이머 관측과 보상을 일치시킨 v4 보상을 사용하며 첫 실험 모델을 이어받지 않습니다. 사전 시험에서 유지 타이머의 정규화 포화를 보완하고 PPO 업데이트 폭을 줄였습니다. 이 설정은 이전 실행의 체크포인트와 구분합니다.

| 경로 | 내용 |
|---|---|
| `latest/`, `best/` | 재개용·최고 검증 모델과 정규화, 필요한 SAC 버퍼 |
| `episodes.csv`, `metrics.csv`, `validation_*.json` | 에피소드·업데이트·검증 원본 |
| `mission_replays/` | 상위 10개 영상·시작/최대 높이/종료 장면·보상 시계열 |
| `recordings/` | 500만 스텝 단위의 50fps·1배속 평가 영상과 PNG |
| `reports/`, `reports/stage1/` | 300dpi PNG·SVG·원본 CSV·발표 메모 |
| `artifacts/` | 시작 설정·라이브러리 버전·소스와 해시 |

모델은 Git이나 웹에 올리지 않습니다. 비공개 웹 연결 설정은 `runtime/`과 로그인 키링에 유지합니다. 모델·로그의 저장과 별개로 채팅에는 반복 학습 로그를 보내지 않습니다.

새 보상은 [reward.md](reward.md), 교육과정 검토는 [curriculum_review.md](curriculum_review.md), 추가 연구는 [additional_study.md](additional_study.md)에 있습니다. 기존 native PPO 실행기는 호환용으로 남아 있고 기존 보상 설명은 [reward_current.md](reward_current.md)입니다.
