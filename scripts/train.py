"""LOPO 학습·평가 / 데모용 최종 모델 학습 스크립트.

사용 예:
    python scripts/train.py --config experiments/configs/mobilenet_v3.yaml
    python scripts/train.py --config experiments/configs/cnn_baseline.yaml --epochs 1 --max-folds 1   # 시험 실행
    python scripts/train.py --config experiments/configs/mobilenet_v3.yaml --final   # 데모용: 모든 인물로 학습

결과: experiments/<YYYYMMDD_HHMM>_<config이름>/ (config.yaml, metrics.json, predictions.csv, curves.png ...)
      --final이면 experiments/<YYYYMMDD_HHMM>_<config이름>_final/ (config.yaml, final.json, weights/final.pt ...)
      데모 페이지는 experiments/*/weights/final.pt를 찾아 목록에 보여 준다 (새로고침하면 반영).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

# src/ 를 import 경로에 추가 (설치 없이 실행 가능하도록)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facecheck.experiment import _fmt, load_config, markdown_row, run_experiment, run_final  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="사람 단위 LOPO 학습·평가 / 데모용 최종 모델 학습")
    p.add_argument("--config", type=Path, required=True, help="experiments/configs/<이름>.yaml")
    p.add_argument("--epochs", type=int, default=None, help="config의 epoch 수 덮어쓰기")
    p.add_argument("--max-folds", type=int, default=None, help="앞에서 K개 fold만 (시험 실행용)")
    p.add_argument("--final", action="store_true",
                   help="평가 없이 모든 인물로 학습해 데모용 weights/final.pt 저장 (성능은 같은 config의 LOPO로 확인)")
    p.add_argument("--out-root", type=Path, default=Path("experiments"), help="결과 폴더 상위 경로")
    return p.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔 한글 깨짐 방지
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    exp_name = f"{datetime.now():%Y%m%d_%H%M}_{cfg['name']}" + ("_final" if args.final else "")
    out_dir = args.out_root / exp_name

    if args.final:
        info = run_final(cfg, out_dir)
        print(f"\n최종 모델: 인물 {len(info['people'])}명, 학습 {info['n_train']}장, best epoch {info['best_epoch']}")
        print(f"가중치: {out_dir / 'weights' / 'final.pt'}  (데모 페이지를 새로고침하면 목록에 나타납니다)")
        return

    res = run_experiment(cfg, out_dir, max_folds=args.max_folds)

    print("\n== fold별 결과 ==")
    for f in res["folds"]:
        m = f["metrics"]
        show = {k: ("-" if m[k] is None else f"{m[k]:.3f}") for k in ("accuracy", "acer", "bpcer", "auc")}
        print(f"{f['name']:<14} best epoch {f['best_epoch']:>2}  acc {show['accuracy']}  "
              f"ACER {show['acer']}  BPCER {show['bpcer']}  AUC {show['auc']}  APCER {m['apcer']}")
    s = res["summary"]
    print(f"\n평균 ± 표준편차: ACER {_fmt(s.get('acer'))}, BPCER {_fmt(s.get('bpcer'))}, "
          f"AUC {_fmt(s.get('auc'))}, Acc {_fmt(s.get('accuracy'))}")
    print(f"결과 폴더: {out_dir}")
    print("\nexperiments/README.md 결과 표에 붙일 줄:")
    print(markdown_row(cfg, res, exp_name))


if __name__ == "__main__":
    main()
