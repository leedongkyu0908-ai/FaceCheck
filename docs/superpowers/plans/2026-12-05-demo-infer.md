# 데모 추론 화면 Implementation Plan

**Spec:** [../specs/2026-12-05-demo-infer-design.md](../specs/2026-12-05-demo-infer-design.md)

### Task 1: `src/facecheck/infer.py` (TDD, `tests/test_infer.py`)
- `bar_position(p, thr) -> float` (0→0, thr→0.5, 1→1), `verdict(p, thr) -> "real"|"spoof"` (p≥thr spoof)
- `ScoreSmoother(n=10)`: `add(p) -> float` 평균, `reset()`
- `prepare_crop(frame_bgr, face, crop_scale, size=256) -> PIL.Image` (JPEG 95 왕복, RGB)
- `load_demo_model(path) -> DemoModel` (없으면 `FileNotFoundError`에 `train_final.py` 안내), `DemoModel.score(list[Image]) -> np.ndarray`
- `analyze_video(path, detector, model, fps=2.5) -> pd.DataFrame(time_sec, p_spoof, n_faces)` (얼굴 없으면 p_spoof NaN)
- Commit: `feat: 데모 추론 로직(학습과 같은 크롭·기준점 중앙 막대·프레임 평균) 추가`

### Task 2: 데모 페이지 `app/views/demo.py`
- 탭 2개, 웹캠 시작/정지 루프(얼굴 박스·판정·막대), 영상 업로드(점수 그래프·최종 판정), 모델 없음 안내
- `tests/test_app_smoke.py`에 모델 없음 안내 스모크, 앱 실행·스크린샷 확인
- Commit: `feat: 데모 페이지(실시간 웹캠·영상 업로드, REAL/SPOOF 가로 막대) 추가`

### Task 3: README 데모 실행 방법 · 최종 검토
