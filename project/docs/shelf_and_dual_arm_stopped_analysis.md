# 책장과 양팔 들어 올리기 종료 기록

2026-12-04 22:42 KST 기준. 사용자 요청으로 아래 책장 PPO 두 개와 양팔 운반 PPO·A2C 두 개를 정상 종료했다. 마지막 체크포인트와 학습·검증 기록을 보존했고, 이후 웹 목록에서 해당 실험 세 개가 삭제된 것을 확인했다.

| 실험 | 단계·난도 | 저장 스텝 | 마지막 완료 검증 | 같은 난도 최고 |
|---|---|---:|---:|---:|
| 책장 128×128 PPO · 시드 31 | 1단계 · 난도 2 | 5,066,752 | 0/18 | 11/18 |
| 책장 256×256 PPO · 시드 41 | 1단계 · 난도 2 | 5,396,480 | 10/18 | 12/18 |
| 양팔 들어 올리기 PPO | 1단계 · 난도 4 | 27,876,317 | 23/50 | 30/50 |
| 양팔 들어 올리기 A2C | 1단계 · 난도 2 | 27,844,608 | 33/50 | 41/50 |

## 보상과 평가 조건

책장 PPO 두 개는 칸 높이를 3cm 늘린 3×3 책장 환경과 양쪽 집게 접촉력 입력을 썼다. 접근·안정 파지·들기의 최고 진행도가 개선될 때 각각 6·8·14의 가중치를 적용했고, 중앙과 깊은 파지 상태의 개선량에 추가 보상을 줬다. 시간·접촉·토크·집게 힘에는 비용을 부과했다. 1단계 난도 2의 목표는 물체 바닥을 테이블에서 3cm 이상 올리고 1초간 유지하는 것이다. 두 모델의 검증 배치는 같으며, 학습 시드와 은닉층 크기는 함께 달라졌다. 난도별 통과 기록과 입력·제어 설정은 각 실행의 `config.json`에 있다. [책장 보상 코드](../shelf/simulation/shelf_sorting.py)

양팔 모델은 1kg 물체의 접근, 안정 파지, 들어 올리기, 높이 유지와 중앙 파지 진행에 보상을 주는 `lift_progress` 실험이다. 난도는 모델별로 독립적으로 올라갔고, 각 검증은 50개 배치였다. 종료 시 PPO는 1단계 난도 4, A2C는 1단계 난도 2에 있었다. 두 모델의 성적은 각각 그 난도에서 평가한 값이다. [양팔 보상 문서](reward.md)

## 모델별 기록

### 책장 128×128 PPO · 시드 31

최근 10회 검증은 12/180회 성공했다. 마지막 검증은 18건 모두 안정 파지에 실패했고, 평균 집게힘은 39.9N이었다. 난도 2에 들어간 1,015,808스텝 이후 약 405만 스텝을 더 학습했다.

[마지막 완료 검증](../runs/experiments/shelf_mixed_stage1_narrow_31/ppo/validation_5046272.json) · [최고 검증](../runs/experiments/shelf_mixed_stage1_narrow_31/ppo/validation_1146880.json) · [종료 체크포인트](../runs/experiments/shelf_mixed_stage1_narrow_31/ppo/latest/metadata.json) · [학습 그래프](../runs/experiments/shelf_mixed_stage1_narrow_31/ppo/reports/stage1/figures/training_overview.png) · [학습 로그](../runs/experiments/shelf_mixed_stage1_narrow_31/ppo/metrics.csv)

### 책장 256×256 PPO · 시드 41

최근 10회 검증은 73/180회 성공했다. 마지막 검증에서 10건은 안정 파지와 들기를 모두 완료했고, 8건은 안정 파지 단계에서 막혔다. 난도 2에 들어간 4,915,200스텝 이후 약 48만 스텝을 더 학습했다.

[마지막 완료 검증](../runs/experiments/shelf_mixed_stage1_standard_41/ppo/validation_5373952.json) · [최고 검증](../runs/experiments/shelf_mixed_stage1_standard_41/ppo/validation_4980736.json) · [종료 체크포인트](../runs/experiments/shelf_mixed_stage1_standard_41/ppo/latest/metadata.json) · [학습 그래프](../runs/experiments/shelf_mixed_stage1_standard_41/ppo/reports/stage1/figures/training_overview.png) · [학습 로그](../runs/experiments/shelf_mixed_stage1_standard_41/ppo/metrics.csv)

### 양팔 들어 올리기 PPO

최근 10회 검증은 221/500회 성공했다. 난도 4의 마지막 검증에서 안정 파지는 32/50, 들어 올리기는 24/50, 최종 성공은 23/50이었다. 약 2,788만 스텝까지 진행했으며 2단계로 넘어가지 못했다.

[마지막 완료 검증](../runs/studies/ppo_a2c_lift_progress/ppo/validation_27869184.json) · [최고 검증](../runs/studies/ppo_a2c_lift_progress/ppo/validation_27402240.json) · [종료 체크포인트](../runs/studies/ppo_a2c_lift_progress/ppo/latest/metadata.json) · [학습 그래프](../runs/studies/ppo_a2c_lift_progress/ppo/reports/stage1/figures/training_overview.png) · [학습 로그](../runs/studies/ppo_a2c_lift_progress/ppo/metrics.csv)

### 양팔 들어 올리기 A2C

최근 10회 검증은 333/500회 성공했다. 난도 2의 마지막 완료 검증에서 안정 파지는 37/50, 들어 올리기와 최종 성공은 모두 33/50이었다. 종료 신호를 받았을 때 진행 중이던 평가는 중단됐으므로 마지막으로 완료한 검증을 표에 적었다.

이 난도에서 집게와 물체의 시작 거리는 20~35cm였다. 최고 검증에서 종료 직전 검증까지 왼쪽 시작 배치는 21/24를 유지했고, 오른쪽 시작 배치는 20/26에서 12/26으로 내려갔다. 종료 체크포인트는 27,844,608스텝이며, 마지막 완료 검증은 27,820,032스텝에 기록됐다.

[마지막 완료 검증](../runs/studies/ppo_a2c_lift_progress/a2c/validation_27820032.json) · [최고 검증](../runs/studies/ppo_a2c_lift_progress/a2c/validation_24477696.json) · [종료 체크포인트](../runs/studies/ppo_a2c_lift_progress/a2c/latest/metadata.json) · [학습 그래프](../runs/studies/ppo_a2c_lift_progress/a2c/reports/stage1/figures/training_overview.png) · [학습 로그](../runs/studies/ppo_a2c_lift_progress/a2c/metrics.csv)
