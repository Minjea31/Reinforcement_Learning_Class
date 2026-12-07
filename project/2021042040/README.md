# 천장 레일 소방 로봇 강화학습

- MuJoCo와 Gymnasium으로 20×16m 물류창고를 시뮬레이션한다. 노즐이 달린 로봇팔이 가로 3줄·세로 3줄의 천장 레일을 따라 움직인다.
- 정책이 레일 이동, 팔 관절, 분사 압력을 제어한다. 배치마다 바닥 화재, 적재 장애물, 레일 단절이 달라진다. 42L의 물로 번진 불까지 모두 끄면 완전 진압으로 판정한다.
- 최종 환경은 관측값 185개와 연속 행동 9개를 사용한다.
- 단독 장기 학습은 PPO의 단계별·전체 배치 실험이다. 어블레이션은 같은 최종 보상으로 학습 알고리즘, 은닉층 구조, 학습 배치 방식을 비교한다.

## Conda 환경

Linux x86-64의 Bash에서 `2021042040` 폴더로 이동한 뒤 실행한다. 물리 시뮬레이션과 학습 모두 CPU를 사용한다.

```bash
conda env create -f environment.yml
conda activate firefighting-2021042040
```

## 실행 파일

| 작업 | 시작 파일 |
| --- | --- |
| 최종 A2C 모델 시연 | [simulation/fire_playground.py](simulation/fire_playground.py) |
| PPO 단계별·전체 배치 학습 | [training/fire_suppression.py](training/fire_suppression.py) |
| PPO·A2C·SAC 비교 학습 및 평가 | [training/fire_ablation.py](training/fire_ablation.py) |

## 최종 모델 로컬 시연

Conda 환경을 활성화한 상태에서 `2021042040` 폴더에서 실행한다.

```bash
python -m simulation.fire_playground
```

[로컬 시연 화면](http://127.0.0.1:8780/)에서 창고 바닥을 클릭해 불을 배치하고 **진압 시작**을 누른다. **새 장애물 배치**를 누르면 다른 환경에서 시연할 수 있다. 서버를 종료하려면 터미널에서 `Ctrl+C`를 누른다.

시연은 **A2C 전체 배치 128×3**의 **9,633,792스텝** `best` 체크포인트를 사용한다. [시연 코드](simulation/fire_playground.py), [체크포인트](checkpoints/a2c-128x3-unified/best/), Three.js를 포함한 [3D 화면 파일](demo/)을 제출 폴더에 함께 담았다. 포트를 바꾸려면 `--port` 옵션과 브라우저 주소에 같은 번호를 사용한다.

발표에서 함께 비교한 **PPO 단계별 128×2**의 저장된 `best` 체크포인트도 포함되어 있다. [PPO 체크포인트](checkpoints/ppo-128x2-curriculum/best/)

## 단독 PPO 장기 학습

두 명령은 각각 독립적인 128×128 Tanh PPO를 0스텝에서 학습한다. 단계별 모드는 화재 2곳, 3곳, 창고 전역 배치 순으로 진행한다. 전체 배치는 처음부터 화재 1~5곳과 다양한 장애물·단절을 섞는다. 시드는 41이다. 32,768스텝마다 고정 배치 30회로 평가하고, 단계별 모드는 별도 평가 12회에서 80% 이상을 두 번 연속 달성하면 승급한다.

```bash
python -m training.fire_suppression --mode transition-curriculum --from-scratch
python -m training.fire_suppression --mode transition-unified --from-scratch
```

각 명령은 스텝 상한 없이 동작한다. 두 실험을 동시에 실행하려면 터미널을 나눠 실행한다. `Ctrl+C`로 종료하면 진행 중인 업데이트를 마치고 저장한다. 재개할 때는 시작할 때 사용한 명령에 `--resume`을 붙인다.

기존 장기 실험은 넓은 단절 우회 PPO의 20,807,680스텝 체크포인트에서 정책과 옵티마이저를 이어받았다. 해당 체크포인트를 별도로 보유한 경우, 같은 모드에서 아래처럼 시작할 수 있다. `--source`에는 `metadata.json`, `model.zip`, `normalization.pkl`이 들어 있는 디렉터리를 전달한다. 이렇게 시작한 학습을 재개할 때는 `--source`를 `--resume`으로 바꾼다.

```bash
python -m training.fire_suppression --mode transition-unified --source /path/to/best_stage_1_3x3
```

## 어블레이션 학습

- PPO·A2C·SAC × 은닉층 구조 4개 × 배치 방식 2개로 총 24개 모델을 실행한다. 모델마다 시뮬레이터 1개와 시드 41을 쓴다.
- 은닉층 구조는 `64x2`, `128x2`, `256x2`, `128x3`이고 활성화 함수는 Tanh다.
- 단계별은 5개 시나리오를 순서대로 학습하며 12회 승급 검증에서 성공률 80% 이상을 두 번 연속 달성하면 넘어간다. 전체 배치는 최종 시나리오를 처음부터 학습한다.
- 65,536스텝마다 장애물 유무 × 단절 유무의 네 조건에서 10회씩 총 40회 평가한다. 학습 정책과 별개의 고정 평가 시드를 모든 모델에 공통으로 사용한다.

```bash
python -m training.fire_ablation --reward transition
```

전체 명령은 모델 24개를 병렬 실행한다. `--algorithms`, `--architectures`, `--regimes`로 비교 범위를 지정할 수 있다. `--steps`는 모델별 누적 상한이며 2,048의 배수로 설정한다. 중단 후에는 같은 폴더와 설정으로 같은 명령을 다시 실행하면 모델별 체크포인트를 이어받는다. 설정이 다른 비교는 `--run-dir`로 새 폴더를 지정한다.

## 공통 보상

- 불 세기가 줄면 보상을 주고, 한 곳 진압에 +6점, 완전 진압에 +32점을 준다. 불이 번지거나, 시간이 지나거나, 물이 바닥나면 감점한다.
- 물 사용량에 −0.025점/L, 빗나간 물에 −0.30점/L, 천장에 닿은 물에 추가 −0.40점/L을 준다. 예상 적중률 10% 미만의 분사를 차단하고, 끊어진 레일 진입 시도에 −0.15점을 준다.
- 첫 진압 뒤에는 다음 분사 위치까지 레일 경로가 줄어든 거리(m)에 0.65를, 예상 적중률의 변화량에 2.0을 곱해 보상에 더한다. 경로가 늘거나 조준이 나빠지면 감점된다. 다음 불에 유효 분사가 0.10L 누적되면 화재당 한 번 +0.50점을 준다. [보상 구현](simulation/fire_warehouse_transition.py)

## 빠른 실행 확인

별도 임시 폴더에서 단독 PPO 1회 업데이트와 어블레이션 6개 조합을 실행한다. 어블레이션은 128×128 구조로 세 알고리즘과 두 배치 방식을 검사하고 도메인별로 한 번씩 평가한다.

```bash
check_dir="$(mktemp -d)"
python -m training.fire_suppression --mode transition-curriculum --from-scratch \
  --steps 2048 --run-dir "$check_dir/ppo"
python -m training.fire_ablation --reward transition --architectures 128x2 \
  --steps 4096 --eval-every 4096 --eval-per-domain 1 --run-dir "$check_dir/ablation"
```

## 로그와 체크포인트

제출용 모델은 `checkpoints/`에 있으며, 새 학습을 실행하면 기본적으로 `runs/experiments/`에 아래 파일이 생성된다. 학습 명령의 `--run-dir` 옵션으로 저장 경로를 바꿀 수 있다.

| 생성 파일 | 내용 |
| --- | --- |
| `episodes.csv` | 에피소드별 진압 결과와 물 사용량 |
| `metrics.csv` | 업데이트별 학습 지표 |
| `validation_*.json` | 체크포인트별 검증 결과 |
| `run_status.json` | 현재 학습 스텝과 진행 상태 |
| `latest/` | 학습을 이어서 실행할 때 쓰는 체크포인트 |
| `reports/` | 어블레이션 비교 그래프와 CSV |

로컬 시연 서버의 시작 주소는 실행 터미널에서 확인할 수 있다. 제출 복사본에는 실행 코드와 3D 화면, 모델 파일을 담고, 생성 로그와 학습 결과는 실행한 PC의 출력 폴더에 저장한다.
