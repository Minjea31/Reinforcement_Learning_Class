# 강화학습 로봇 프로젝트

- **환경** — Gymnasium·MuJoCo 기반 시뮬레이션
- **학습** — PyTorch 기반 PPO·A2C·SAC 비교
- **과제** — 양팔 협동 운반, 단일 팔 책장 분류, 천장 레일 로봇 화재 진압

| 폴더 | 내용 |
| --- | --- |
| [dual_arm](dual_arm/) | 양팔 협동 운반 |
| [shelf](shelf/) | 단일 팔 책장 분류 |
| [firefighting](firefighting/) | 천장 레일 로봇 화재 진압 |

각 과제 폴더에 시뮬레이션, 학습·평가 코드, 모델 XML, 실행 스크립트와 실험 문서를 모았습니다. 공통 코드와 테스트는 기존 패키지와 `tests/`에서 관리합니다.

## 양팔 협동 운반

- **목표** — 무작위 출발점의 1kg 물체를 목표 위치에 안정적으로 내려놓기
- **배치** — 한 팔로 옮길 수 있는 경우, 장애물을 돌아가야 하는 경우, 양팔 협력이나 물체 전달이 필요한 경우
- **제어** — 두 팔의 어깨·팔꿈치와 집게를 제어하며, 정책이 상황에 맞게 사용할 팔을 결정
- **보상** — 접근·파지·들기·목표 접근·안착을 보상하고, 충돌과 관절 토크·집게 힘 사용을 감점
- **비교** — PPO·A2C·SAC의 단계별 학습과 PPO·A2C의 전체 운반 학습

## 단일 팔 책장 분류

- **목표** — 1kg 물체를 집어 세로로 세운 3×3 책장의 같은 색 칸에 넣기
- **제어** — 한 팔의 어깨·팔꿈치와 집게를 제어하고, 실험에 따라 집게 접촉력과 목표 칸 위치를 관측에 추가
- **학습 단계** — 집고 들기 → 같은 색 칸에 삽입·안착 → 빈 집게에서 전체 수행 → 힘 절약
- **보상** — 중앙을 깊게 잡기, 선반 입구에 정렬하기, 삽입 깊이와 안정적인 안착을 보상하고 팔·집게의 책장 충돌을 감점하는 변형 비교
- **비교** — PPO·A2C의 단계별·전체 배치 학습과 개별 파지·삽입 보상 실험

## 천장 레일 로봇 화재 진압

- **목표** — 20×16m 창고의 바닥 화재를 제한된 물로 모두 진압하기
- **제어** — 가로·세로 3줄씩 놓인 천장 레일을 이동하고, 팔의 두 관절로 끝의 노즐을 조준하며 분사량을 조절
- **배치** — 화재는 무작위 위치에서 시작해 주변으로 번질 수 있고, 장애물과 1.4m 길이의 레일 단절이 각각 생길 수 있음
- **보상** — 실제 화재 진압과 목표까지의 우회 거리 감소를 보상하고, 빗나간 물·천장에 닿은 물·끊어진 레일 진입을 감점
- **정체 복구** — 막힌 뒤 살아 있는 레일을 따라 목표까지의 거리를 줄이거나, 실제로 목표 불에 물을 맞히면 추가 보상
- **어블레이션** — PPO·A2C·SAC × 은닉층 4종(128×2, 64×2, 256×2, 128×3) × 단계별·전체 배치 2종으로 총 24개 모델을 학습 시드 41에서 비교
- **평가** — 장애물 유무 × 레일 단절 유무의 네 조건별 완전 진압률, 물 적중률·사용량·낭비량, 단절 진입 횟수 기록

## 실행

- **환경 설치** — 저장소의 `project/` 폴더에서 Conda 환경 생성

  ```bash
  conda env create -f environment.yml
  conda activate dual-reacher
  ```

- **로컬 시뮬레이션** — 그래픽 데스크톱에서 과제별 실행

  ```bash
  ./dual_arm/scripts/run_simulator.sh
  ./shelf/scripts/run_shelf_simulator.sh
  ```

- **양팔 단계별 학습** — `./dual_arm/scripts/start_three_models.sh --no-web`
- **양팔 전체 운반 학습** — 물리·보상 검증 후 단기 학습을 실행하고, 결과를 확인한 뒤 장기 학습을 이어서 실행

  ```bash
  ./dual_arm/scripts/start_unified_study.sh --verify
  ./dual_arm/scripts/start_unified_study.sh --no-web
  ./dual_arm/scripts/start_unified_study.sh --full --unlimited --no-web
  ```

- **책장 단계별·전체 배치 학습** — `./shelf/scripts/start_shelf_study.sh --mode both --unlimited --physics-backend cpu --no-web`
- **소방 어블레이션 24개** — `./firefighting/scripts/start_fire_ablation.sh`

### 소방 로컬 시연

`project/` 폴더에서 실행합니다. 3D 화면에 필요한 JavaScript 의존성을 처음 설치할 때는 `npm ci --prefix replay_site`를 실행합니다.

```bash
conda activate dual-reacher
python -m firefighting.simulation.fire_playground --port 8780
```

1. 브라우저에서 [로컬 시연 화면](http://127.0.0.1:8780/)을 엽니다.
2. 창고 바닥을 클릭해 불을 한 곳 이상 배치한 뒤 **진압 시작**을 누릅니다.
3. **새 장애물 배치**로 다른 창고 배치를 만들 수 있습니다. 서버를 종료하려면 실행한 터미널에서 `Ctrl+C`를 누릅니다.

기본 정책은 **최종 선정 · A2C 전체 배치 128×3**이며, 시작할 때 **9,633,792스텝**의 `best` 체크포인트를 불러옵니다. 체크포인트 폴더에 `model.zip`, `normalization.pkl`, `metadata.json`이 있어야 합니다. [시연 코드](firefighting/simulation/fire_playground.py) · [체크포인트 폴더](runs/experiments/fire_ablation_next_fire_seed41/a2c/128x3/unified/best/)

`--port`를 생략하면 기본 포트는 `8779`입니다. 이미 사용 중인 포트 대신 다른 번호를 지정한 경우 브라우저 주소에도 같은 번호를 사용합니다.

## 결과와 참고 자료

- **웹 대시보드** — 모델별 학습 진행도와 저장한 평가 결과 [기존 실험](https://dual-reacher-best-replay.lunarknoll21.chatgpt.site/) · [소방 어블레이션 24개](https://dual-reacher-best-replay.lunarknoll21.chatgpt.site/fire-ablation.html)
- **로컬 결과** — `runs/`에 체크포인트·에피소드·업데이트 기록 저장, 소방 실험은 `runs/experiments/fire_ablation_seed41/`의 모델별 `reports/`에 PNG·SVG·CSV 저장
- **관련 문서** — [보상 함수](docs/reward.md) · [추가 연구](docs/additional_study.md) · [종료 실험 기록](docs/stopped_training_archive.md)
