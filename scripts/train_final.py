"""데모용 최종 모델: 모든 사람 데이터로 학습해 models/ 에 체크포인트 하나로 저장한다.

사용 예:
    python scripts/train_final.py --config experiments/configs/mobilenet_v3.yaml \
        --threshold-from experiments/20261204_0940_mobilenet_v3

- 기준점은 --threshold-from 실험(LOPO)의 metrics.json → threshold_oof.global_threshold 를 쓴다.
  (없으면 먼저 python scripts/rescore.py <실험 폴더>) 또는 --threshold 로 직접 지정.
- 처음 보는 사람이 없으므로 성능 평가는 하지 않는다. 성능은 LOPO 결과로 보고, 이 모델은 리허설로 확인한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# src/ 를 import 경로에 추가 (설치 없이 실행 가능하도록)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facecheck.experiment import load_config, train_final  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import keep_awake  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔 한글 깨짐 방지
    keep_awake()
    p = argparse.ArgumentParser(description="데모용 최종 모델 학습 (모든 사람)")
    p.add_argument("--config", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--threshold-from", type=Path, help="기준점을 가져올 LOPO 실험 폴더")
    g.add_argument("--threshold", type=float, help="기준점 직접 지정")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--out", type=Path, default=None, help="기본: models/demo_<config이름>.pt")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.threshold is not None:
        thr = args.threshold
    else:
        metrics = json.loads((args.threshold_from / "metrics.json").read_text(encoding="utf-8"))
        if "threshold_oof" not in metrics:
            sys.exit(f"기준점이 없습니다. 먼저 실행: python scripts/rescore.py {args.threshold_from}")
        thr = metrics["threshold_oof"]["global_threshold"]
    out = args.out or Path("models") / f"demo_{cfg['name']}.pt"
    info = train_final(cfg, out, threshold=thr)
    print(f"\n저장: {out}  (best epoch {info['best_epoch']}, 기준점 {thr:.3f}, 학습 인물 {info['people']})")


if __name__ == "__main__":
    main()
