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
| 20261204_0940_mobilenet_v3 | mobilenet_v3_small (full) | LOPO 7 fold | 0.269 ± 0.200 | phone 0.435 ± 0.395 / print 0.205 ± 0.253 | 0.044 ± 0.077 | 0.947 ± 0.100 | 임계값 0.5, AUC 대비 ACER 높음 → 임계값 보정 필요 |
| 20261204_0940_mobilenet_v3 (OOF 기준점) | mobilenet_v3_small (full) | LOPO 7 fold | 0.210 ± 0.207 | phone 0.256 ± 0.349 / print 0.095 ± 0.119 | 0.125 ± 0.237 | 0.947 ± 0.100 | 다른 사람 점수로 정한 EER 기준점(fold별 0.02~0.18), 데모용 0.123 |
| 20261204_1537_mobilenet_v3_phone_only | mobilenet_v3_small (full) | LOPO 7 fold | 0.256 ± 0.185 | phone 0.466 ± 0.391 / print 0.431 ± 0.431 | 0.032 ± 0.066 | 0.967 ± 0.044 | 폰만 학습 → 인쇄는 처음 보는 공격 |
| 20261204_1537_mobilenet_v3_phone_only (OOF 기준점) | mobilenet_v3_small (full) | LOPO 7 fold | 0.247 ± 0.215 | phone 0.337 ± 0.469 / print 0.361 ± 0.441 | 0.134 ± 0.248 | 0.967 ± 0.044 | 폰만 학습, 데모용 기준점 0.104 |
| 20261204_1649_resnet18 | resnet18 (full) | LOPO 7 fold | 0.243 ± 0.225 | phone 0.363 ± 0.453 / print 0.287 ± 0.362 | 0.028 ± 0.060 | 0.927 ± 0.081 |  |
| 20261204_1649_resnet18 (OOF 기준점) | resnet18 (full) | LOPO 7 fold | 0.256 ± 0.225 | phone 0.330 ± 0.467 / print 0.051 ± 0.069 | 0.137 ± 0.226 | 0.927 ± 0.081 | 데모용 기준점 0.058, MobileNetV3보다 약 3배 느림 |
| 20261204_2136_cnn_baseline | cnn (full) | LOPO 7 fold | 0.333 ± 0.257 | phone 0.257 ± 0.321 / print 0.430 ± 0.404 | 0.297 ± 0.278 | 0.879 ± 0.165 |  |
| 20261204_2136_cnn_baseline (OOF 기준점) | cnn (full) | LOPO 7 fold | 0.338 ± 0.259 | phone 0.253 ± 0.320 / print 0.450 ± 0.426 | 0.315 ± 0.298 | 0.879 ± 0.165 | 사전학습 없음, 데모용 기준점 0.485 |
| 20261205_0132_mobilenet_v3_sizeaug | mobilenet_v3_small (full) | LOPO 7 fold | 0.227 ± 0.186 | phone 0.319 ± 0.348 / print 0.243 ± 0.289 | 0.058 ± 0.097 | 0.947 ± 0.086 | 크기 증강(scale_min 0.4 + 해상도 흔들기), 이슈 #20 |
| 20261205_0132_mobilenet_v3_sizeaug (OOF 기준점) | mobilenet_v3_small (full) | LOPO 7 fold | 0.175 ± 0.181 | phone 0.197 ± 0.329 / print 0.113 ± 0.175 | 0.116 ± 0.225 | 0.947 ± 0.086 | 데모용 기준점 0.209. 큰 얼굴(≥450px) BPCER 0.36→0.35로 크기 편향은 그대로 |
| 20261205_1802_mobilenet_v3_sizeaug | mobilenet_v3_small (full) | LOPO 7 fold | 0.286 ± 0.174 | phone 0.505 ± 0.380 / print 0.210 ± 0.197 | 0.039 ± 0.095 | 0.964 ± 0.054 | sizeaug + 가까이 찍은 진짜 보강 영상 4개(a2·a3·a4), 이슈 #20 |
| 20261205_1802_mobilenet_v3_sizeaug (OOF 기준점) | mobilenet_v3_small (full) | LOPO 7 fold | 0.244 ± 0.193 | phone 0.363 ± 0.412 / print 0.054 ± 0.075 | 0.107 ± 0.242 | 0.964 ± 0.054 | 데모용 기준점 0.135. 20~30% 진짜 거부 0.44→0.36(기존 프레임)으로 줄었지만 a쪽 폰 위조 놓침 증가(a1 0.22→0.96) |
