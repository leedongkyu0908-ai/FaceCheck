# experiments/

모든 실험은 재현 가능하도록 **실험 1개 = 폴더 1개** 로 기록합니다.

## 실행

```bash
python scripts/train.py --config experiments/configs/<이름>.yaml [--epochs N] [--max-folds K]
```

| config | 모델 | 목적 |
|---|---|---|
| `cnn_baseline.yaml` | 자체 CNN (lr 1e-3) | 기준 모델 |
| `mobilenet_v3.yaml` | MobileNetV3-Small, ImageNet 사전학습 | 데모 앱 후보 (CPU 실시간) |
| `resnet18.yaml` | ResNet18, ImageNet 사전학습 | 비교 모델 |
| `mobilenet_v3_phone_only.yaml` | MobileNetV3, `train_attacks: [phone]` | 공격 종류 일반화 (인쇄 사진 = 학습에 없던 공격) |

- **데모용 최종 모델**: 같은 config에 `--final`을 붙이면 모든 인물로 학습해 `experiments/<YYYYMMDD_HHMM>_<config이름>_final/`에 `config.yaml`, `final.json`(인물·프레임 수·best epoch), `history.csv`, `curves.png`, `weights/final.pt`를 남깁니다. 테스트 점수는 없으므로 결과 표에는 넣지 않고, 성능은 같은 config의 LOPO 줄로 말합니다. 데모 페이지가 자동으로 찾습니다.
- 새 실험은 config를 복사해 `name`과 바꿀 값만 고칩니다 (빠진 키는 기본값: `src/facecheck/experiment.py`의 `DEFAULTS`).
- 파인튜닝 범위: `model.finetune` = `full` / `head` / `last`. 증강: `augment.blur`, `augment.jpeg`. 크롭 범위: `data.crop_scale` (1.0 / 1.5 / 2.0)
- 테스트 결과를 보고 설정을 고르지 않습니다. epoch 선택은 val 손실로만 합니다.

## 결과 폴더

```
experiments/<YYYYMMDD_HHMM>_<config이름>/
├─ config.yaml        # 사용한 설정 그대로 (seed 포함)
├─ metrics.json       # fold별 지표 + 요약(평균 ± 표준편차)
├─ predictions.csv    # 테스트 프레임별 spoof 확률 (fold, rel_path, person, label, attack, p_spoof)
├─ curves.png         # fold별 train/val 손실 곡선
├─ fold<k>_<인물>/history.csv
└─ weights/           # fold별 best 가중치 (git 제외)
```

- 관찰·해석은 같은 폴더에 `notes.md`로 남깁니다.
- 지표: **APCER**(위조를 진짜로 통과시킨 비율, 공격 종류별), **BPCER**(진짜를 막은 비율), **ACER** = (가장 나쁜 APCER + BPCER) / 2. 테스트 인물에 위조 영상이 없으면 그 fold의 APCER·ACER·AUC는 `null`.

## 결과 요약

학습이 끝나면 출력되는 한 줄을 붙입니다. 값은 fold 평균 ± 표준편차.

| 실험 | 모델 | 평가 방식 | ACER | APCER (폰 / 인쇄) | BPCER | AUC | 비고 |
|---|---|---|---|---|---|---|---|
