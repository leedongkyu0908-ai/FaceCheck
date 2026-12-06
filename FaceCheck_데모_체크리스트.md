# FaceCheck 최종 발표 체크리스트 (12/7 14:40)

## A. 데모 노트북(이동규)에서 — 오전 중

```powershell
cd FaceCheck
git fetch origin
git checkout feat/21-gradcam-final        # (PR 머지 후라면 git checkout main; git pull)
pip install -r requirements.txt           # torch가 이미 있으면 빠르게 끝남
pytest                                    # 125 passed 확인
```

### 1) 데모 모델 확인
```powershell
dir models                                # demo_mobilenet_v3*.pt 가 있어야 함
```
- `demo_mobilenet_v3_sizeaug.pt`로 데모하려면 실행 전에:
  `$env:FACECHECK_DEMO_MODEL="models\demo_mobilenet_v3_sizeaug.pt"`
- 없으면 (약 15~20분):
  `python scripts/train_final.py --config experiments/configs/mobilenet_v3_sizeaug.yaml --threshold-from experiments/20261205_0132_mobilenet_v3_sizeaug`
- (선택) 어제 '가까이 진짜만' 보강 영상을 찍었다면 먼저 `python scripts/extract_faces.py` 후 위 명령으로 재학습

### 2) Grad-CAM 분석 → 발표 10번 슬라이드
```powershell
python scripts/gradcam.py experiments/20261205_0132_mobilenet_v3_sizeaug
```
- 필요: `experiments/20261205_0132_mobilenet_v3_sizeaug/weights/fold*.pt` (학습 때 저장됨, git 제외)
- 결과: `experiments/20261205_0132_mobilenet_v3_sizeaug/gradcam/mean_cam.png`, `gradcam.json`
  → 얼굴이 없는 평균 히트맵이라 **커밋·push 가능**. push하면 PPT 10번 슬라이드에 그림과 수치를 넣어 다시 만든다
- `--examples 4`를 붙이면 얼굴 예시 오버레이가 `data/gradcam/`에 저장됨 → **커밋 금지**

### 3) 데모 리허설 (3회)
```powershell
streamlit run app/main.py                 # 브라우저 localhost:8501 → 상단 '데모'
```
| 순서 | 할 일 | 기대 결과 |
|---|---|---|
| 1 | 실시간 웹캠 → 웹캠 켜기 → 실제 얼굴 (보통 거리) | 초록 REAL · 통과 |
| 2 | 판단 근거(Grad-CAM) 보기 켜기 | 얼굴 위 히트맵 |
| 3 | 폰 화면에 얼굴 사진 (학습에 쓴 폰) | 빨강 SPOOF · 차단 |
| 4 | 인쇄 사진 | SPOOF · 차단 |
| 5 | 웹캠 끄기 → 영상 업로드 → Windows 카메라 앱으로 찍은 10초 영상 | 점수 그래프 + 판정 + 대표 프레임 Grad-CAM |

- 실제 얼굴이 SPOOF로 나오면: 너무 가까운지(경고 문구), 조명이 너무 어두운지 확인
- 성공한 리허설을 화면 녹화(Win+Alt+R)해 두기 → 현장에서 카메라가 안 되면 녹화본으로 대체
- 데모 화면 캡처 1장 → PPT 11번 슬라이드의 그림 목업 대신 넣기 (얼굴이 나오면 커밋하지 말 것)

## B. GitHub — 발표 전

- 이슈 #21 생성, `feat/21-gradcam-final` → `main` PR 생성 (본문: `FaceCheck_PR21_초안.md`), 리뷰어 이동규
- 리뷰 후 머지 → main에 학습 파이프라인·데모·Grad-CAM·README가 모두 들어감 (PR #15·#17도 머지 표시됨)

## C. 발표 현장

1. 노트북 2대 중 데모 노트북을 프로젝터에 연결, Zoom·Teams 등 카메라 쓰는 앱 종료
2. 발표 전에 `streamlit run app/main.py` 띄워 두기 (첫 실행은 느림)
3. PPT `ppt/7조_FaceCheck_최종발표.pptx` — 1~11번 발표 → 12번(라이브 데모)에서 Alt+Tab → 13번부터 마무리
4. 발표자 배분(제안): 정민수 1~5 · 이동규 6~10 · 정민수 11(앱) · 데모 12 이동규 조작/정민수 설명 · 정민수 13 · 이동규 14~15
