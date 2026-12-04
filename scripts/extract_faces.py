"""영상 → 얼굴 크롭 프레임 추출 스크립트.

입력:  data/raw/<인물ID>/<real|spoof>_....mp4   (명명 규칙: data/README.md)
출력:  data/crops/s<scale>/<인물ID>/<영상이름>/f000123.jpg   (scale마다 폴더 하나)
       data/crops/index.csv                                     (프레임별 메타데이터)

- Real·Spoof 영상 모두 같은 검출기·같은 크롭 규칙을 적용한다 (지름길 학습 차단).
- 크롭 범위(scale)를 여러 개 주면 검출은 한 번만 하고 scale별로 저장한다 → 크롭 범위 실험용.
- 한 프레임에 얼굴이 여러 개면 가장 큰 얼굴을 쓰고, n_faces 열로 기록해 나중에 점검한다.
  (예: 사진을 들고 있는 사람의 실제 얼굴이 함께 찍힌 Spoof 프레임 → 라벨 오염 위험)

사용 예:
    python scripts/extract_faces.py
    python scripts/extract_faces.py --fps 3 --scales 1.0 1.5 2.0 --size 256
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

# src/ 를 import 경로에 추가 (설치 없이 실행 가능하도록)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facecheck.face import FaceDetector, crop_face, face_brightness  # noqa: E402
from facecheck.preprocess import FrameSampler, parse_video_name  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
INDEX_COLUMNS = [
    "rel_path", "person_id", "label", "y", "attack", "session", "extra",
    "video", "frame_idx", "time_sec", "n_faces", "score", "brightness", "x", "y0", "w", "h", "clipped",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="영상에서 얼굴을 크롭해 프레임 이미지로 저장")
    p.add_argument("--raw", type=Path, default=Path("data/raw"), help="원본 영상 루트")
    p.add_argument("--out", type=Path, default=Path("data/crops"), help="출력 루트")
    p.add_argument("--fps", type=float, default=2.5, help="초당 추출 프레임 수")
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.5, 2.0],
                   help="크롭 범위 (얼굴 박스 긴 변 대비 배율), 여러 개 가능")
    p.add_argument("--size", type=int, default=256, help="저장 이미지 한 변 픽셀")
    p.add_argument("--min-score", type=float, default=0.7, help="얼굴 검출 최소 신뢰도")
    p.add_argument("--ext", choices=["jpg", "png"], default="jpg",
                   help="저장 형식 (png는 무손실: 압축이 모아레 단서를 지우는지 비교할 때)")
    p.add_argument("--quality", type=int, default=95, help="jpg 품질")
    return p.parse_args()


def scale_dir(out: Path, scale: float) -> Path:
    """scale별 출력 폴더 이름 (예: 1.5 → s1.5)."""
    return out / f"s{scale:g}"


def process_video(video: Path, person_id: str, det: FaceDetector, args: argparse.Namespace,
                  writer: csv.DictWriter) -> dict:
    """영상 1개를 처리하고 통계(dict)를 반환한다."""
    meta = parse_video_name(video.stem)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  ! 열 수 없음: {video}")
        return {"sampled": 0, "saved": 0, "no_face": 0, "multi_face": 0}

    fps = cap.get(cv2.CAP_PROP_FPS)
    sampler = FrameSampler(fps, args.fps)
    params = [cv2.IMWRITE_JPEG_QUALITY, args.quality] if args.ext == "jpg" else []
    stats = {"sampled": 0, "saved": 0, "no_face": 0, "multi_face": 0}
    rel_dir = Path(person_id) / video.stem

    idx = -1
    while True:
        # grab()은 디코딩만 하고 변환은 안 해서 빠름 → 필요한 프레임만 retrieve()
        if not cap.grab():
            break
        idx += 1
        if not sampler(idx):
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        stats["sampled"] += 1

        faces = det.detect(frame)
        if not faces:
            stats["no_face"] += 1
            continue
        if len(faces) > 1:
            stats["multi_face"] += 1
        face = faces[0]  # 가장 큰 얼굴

        name = f"f{idx:06d}.{args.ext}"
        any_clipped = False
        for s in args.scales:
            crop, clipped = crop_face(frame, face, s, args.size)
            any_clipped |= clipped
            dst = scale_dir(args.out, s) / rel_dir / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), crop, params)

        writer.writerow({
            "rel_path": (rel_dir / name).as_posix(),
            "person_id": person_id, "label": meta.label, "y": meta.y, "attack": meta.attack,
            "session": meta.session, "extra": meta.extra,
            "video": video.name, "frame_idx": idx,
            "time_sec": round(idx / fps, 3) if fps > 0 else "",
            "n_faces": len(faces), "score": round(face.score, 4),
            "brightness": round(face_brightness(frame, face), 1),  # 조명 분석용 (모델 입력 금지: 폰 화면은 스스로 빛나 클래스별 분포가 다름)
            "x": round(face.x), "y0": round(face.y), "w": round(face.w), "h": round(face.h),
            "clipped": int(any_clipped),
        })
        stats["saved"] += 1

    cap.release()
    return stats


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows에서 출력을 파일로 돌릴 때 한글 때문에 죽는 문제 방지
    args = parse_args()
    videos = sorted(v for v in args.raw.glob("*/*") if v.suffix.lower() in VIDEO_EXTS)
    if not videos:
        sys.exit(f"영상이 없습니다: {args.raw}/<인물ID>/<영상>  (data/README.md 참고)")

    det = FaceDetector(score_threshold=args.min_score)
    args.out.mkdir(parents=True, exist_ok=True)
    index_path = args.out / "index.csv"
    total = {"sampled": 0, "saved": 0, "no_face": 0, "multi_face": 0}

    with open(index_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        for i, video in enumerate(videos, 1):
            person_id = video.parent.name
            try:
                parse_video_name(video.stem)
            except ValueError as e:
                print(f"[{i}/{len(videos)}] 건너뜀: {e}")
                continue
            st = process_video(video, person_id, det, args, writer)
            for k in total:
                total[k] += st[k]
            print(f"[{i}/{len(videos)}] {person_id}/{video.name}: "
                  f"샘플 {st['sampled']} → 저장 {st['saved']} "
                  f"(얼굴 없음 {st['no_face']}, 여러 얼굴 {st['multi_face']})")

    print(f"\n완료: 저장 {total['saved']} / 샘플 {total['sampled']} "
          f"(얼굴 없음 {total['no_face']}, 여러 얼굴 {total['multi_face']})")
    print(f"이미지: {', '.join(str(scale_dir(args.out, s)) for s in args.scales)}")
    print(f"메타데이터: {index_path}")
    if total["multi_face"]:
        print("※ 여러 얼굴 프레임은 index.csv의 n_faces>1 로 골라 라벨 오염 여부를 확인하세요.")


if __name__ == "__main__":
    main()
