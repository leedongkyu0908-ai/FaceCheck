"""이미 끝난 실험을 교차 검증 기준점(다른 사람들의 점수로 정한 EER 지점)으로 다시 채점한다.

사용 예:
    python scripts/rescore.py experiments/20261204_0940_mobilenet_v3 [다른 실험 폴더 ...]

metrics.json에 threshold_oof 항목을 추가하고, 결과 표에 붙일 마크다운 한 줄을 출력한다.
global_threshold는 데모 앱에서 쓸 기준점이다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# src/ 를 import 경로에 추가 (설치 없이 실행 가능하도록)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facecheck.experiment import _fmt, markdown_row  # noqa: E402
from facecheck.threshold import rescore_dir  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔 한글 깨짐 방지
    p = argparse.ArgumentParser(description="교차 검증 기준점으로 다시 채점")
    p.add_argument("exp_dirs", type=Path, nargs="+", help="experiments/<실험 폴더>")
    for d in p.parse_args().exp_dirs:
        res = rescore_dir(d)
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        print(f"\n== {d.name} (데모용 기준점 {res['global_threshold']:.3f}) ==")
        for f in res["folds"]:
            m = f["metrics"]
            show = {k: ("-" if m[k] is None else f"{m[k]:.3f}") for k in ("accuracy", "acer", "bpcer")}
            print(f"{f['name']:<14} 기준점 {f['threshold']:.3f}  acc {show['accuracy']}  ACER {show['acer']}  "
                  f"BPCER {show['bpcer']}  APCER {m['apcer']}")
        s = res["summary"]
        print(f"평균 ± 표준편차: ACER {_fmt(s.get('acer'))}, BPCER {_fmt(s.get('bpcer'))}, Acc {_fmt(s.get('accuracy'))}")
        print(markdown_row(cfg, res, f"{d.name} (OOF 기준점)"))


if __name__ == "__main__":
    main()
