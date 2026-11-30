# experiments/

모든 실험은 재현 가능하도록 **실험 1개 = 폴더 1개** 로 기록합니다.

```
experiments/
└─ <날짜>_<이슈번호>_<짧은이름>/     # 예: 1205_15_resnet18-finetune
   ├─ config.yaml     # 모델, 입력 해상도, 크롭 범위, 증강, lr, epoch, seed, 데이터 분할 버전
   ├─ metrics.json    # Accuracy, F1, ROC-AUC (val / test / 미학습 기기)
   ├─ curves.png      # 학습 곡선
   └─ notes.md        # 관찰 내용, Grad-CAM 예시, 다음 실험 아이디어
```

- 가중치(`weights/`, `*.pt`)는 git에서 제외됩니다.
- 결과 요약은 아래 표에 한 줄씩 추가합니다.

## 결과 요약

| 실험 | 모델 | 주요 변경점 | Val F1 | Test F1 | 미학습 기기 F1 | ROC-AUC | PR |
|---|---|---|---|---|---|---|---|
