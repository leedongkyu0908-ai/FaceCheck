# 이슈 #21 (GitHub → Issues → New issue → [작업] 템플릿)

**제목:** [작업] 최종 발표 준비: Grad-CAM 판단 근거 + README·devlog 마무리
**라벨:** app, docs · **담당자:** 정민수 · **마일스톤:** 최종발표

**목적**
발표가 12/7 14:40 최종발표로 앞당겨짐. 기획서의 "판단 근거(Grad-CAM)"를 구현하고, GitHub/README를 채점 가능한 상태로 마무리한다.

**할 일**
- [x] Grad-CAM 모듈 + 데모 오버레이 (웹캠 토글, 업로드 대표 프레임)
- [x] LOPO 평균 히트맵 분석 스크립트 (얼굴 미포함 결과만 저장)
- [x] README 결과 표·주요 발견·팀원 역할·한계, devlog #14~#20, Composition.md
- [x] 최종 발표 PPT
- [ ] 이동규 노트북에서 `scripts/gradcam.py` 실행 → 결과 커밋, PPT 10번 슬라이드에 반영

**완료 조건**
main에 학습 파이프라인·데모·Grad-CAM이 모두 들어가고 README에 TODO가 없다.

---

# PR (base: main ← compare: feat/21-gradcam-final)

**제목:** feat: Grad-CAM 판단 근거 + 최종 발표용 README·devlog 정리 (#14~#21 통합)
**리뷰어:** @leedongkyu0908-ai

## 관련 이슈
Closes #21
Closes #14
Closes #16
Closes #19
Closes #20

> 이 브랜치는 feat/20-size-shortcut 위에 쌓여 있어 #14(PR #15)·#16(PR #17)·#19·#20의 커밋을 모두 포함합니다.
> 이 PR을 머지하면 main에 학습 파이프라인·데모 앱까지 한 번에 들어가고, PR #15·#17도 머지된 것으로 표시됩니다.

## 변경 내용
- `src/facecheck/gradcam.py`: 모델 3종 대상 층, 판정 쪽 근거 Grad-CAM, 얼굴 박스 안 비율(face_ratio), 오버레이
- 데모: 웹캠 탭 '판단 근거(Grad-CAM) 보기' 토글(3프레임마다, CPU 약 18ms), 업로드 탭 점수 높음·중간·낮음 프레임 히트맵
- `scripts/gradcam.py`: LOPO fold 가중치로 학습에 없던 사람의 크롭 분석 → 종류별 평균 히트맵(`gradcam/mean_cam.png`)·`gradcam.json` (얼굴이 드러나지 않는 평균만 저장, 예시는 `data/gradcam/`)
- README: 한눈에 보기, 결과 표(교차 검증 기준점), 주요 발견 4가지, 팀원 역할, 한계와 향후 과제, 일정 변경(12/14 → 12/7)
- `Composition.md`(저장소 구성·데이터 흐름 순서), devlog #14~#21, CLAUDE.md 명령어, 최종 발표 자료(`ppt/7조_FaceCheck_최종발표.pptx`)

## 테스트 · 실행 방법
```bash
pytest                                     # 125 passed
python scripts/gradcam.py experiments/20261205_0132_mobilenet_v3_sizeaug
streamlit run app/main.py                  # 데모 탭 → 웹캠 켜기 → 판단 근거(Grad-CAM) 보기
```

## 실험 결과
| 설정 | ACER (OOF) | AUC | 비고 |
|---|---|---|---|
| mobilenet_v3_sizeaug | 0.175 | 0.947 | 데모 모델 후보, Grad-CAM 분석 대상 |

## 리뷰 요청 사항
- 데모 노트북에서 Grad-CAM 토글을 켰을 때 프레임 속도가 괜찮은지
- `scripts/gradcam.py` 결과(얼굴 박스 안 비율)를 PPT 10번 슬라이드에 넣어도 되는지

## 체크리스트
- [x] 코드에 한국어 주석을 달았다
- [x] 얼굴 데이터·가중치 파일이 커밋에 포함되지 않았다
- [x] 실험이라면 `experiments/`에 config와 결과를 기록했다

🤖 Generated with [Claude Code](https://claude.com/claude-code)
