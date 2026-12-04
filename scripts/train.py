"""LOPO 학습·평가 실행 스크립트.

사용 예:
    python scripts/train.py --config experiments/configs/mobilenet_v3.yaml
    python scripts/train.py --config experiments/configs/cnn_baseline.yaml --epochs 1 --max-folds 1   # 시험 실행

결과: experiments/<YYYYMMDD_HHMM>_<config이름>/ (config.yaml, metrics.json, predictions.csv, curves.png ...)
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

# src/ 를 import 경로에 추가 (설치 없이 실행 가능하도록)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facecheck.experiment import _fmt, load_config, markdown_row, run_experiment  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="사람 단위 LOPO 학습·평가")
    p.add_argument("--config", type=Path, required=True, help="experiments/configs/<이름>.yaml")
    p.add_argument("--epochs", type=int, default=None, help="config의 epoch 수 덮어쓰기")
    p.add_argument("--max-folds", type=int, default=None, help="앞에서 K개 fold만 (시험 실행용)")
    p.add_argument("--out-root", type=Path, default=Path("experiments"), help="결과 폴더 상위 경로")
    return p.parse_args()


def keep_awake() -> None:
    """학습하는 동안 Windows가 절전 모드로 들어가지 않게 한다 (프로세스가 끝나면 자동 해제).

    덮개를 닫거나 배터리가 부족하면 막지 못하므로 전원 연결·덮개 열기는 필요하다.
    """
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔 한글 깨짐 방지
    keep_awake()
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    exp_name = f"{datetime.now():%Y%m%d_%H%M}_{cfg['name']}"
    out_dir = args.out_root / exp_name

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
