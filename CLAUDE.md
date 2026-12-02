# CLAUDE.md

이 저장소에서 작업하는 Claude Code가 매번 따르는 규칙이다. 기능, 범위, 확정된 결정은 [PROJECT_GUIDE.md](PROJECT_GUIDE.md)를 따른다. 구현을 시작하기 전에 PROJECT_GUIDE.md를 먼저 읽는다.

- **FaceCheck**: 노트북 RGB 웹캠만으로 진짜 얼굴(Real)과 사진·화면 속 얼굴(Spoof)을 구분하는 이진 분류기 + Streamlit 로컬 데모 앱
- 대학 딥러닝 수업 팀 프로젝트 (7조: 이동규 @leedongkyu0908-ai, 정민수 @MindoolGi)
- 일정: 12/7 중간발표, 12/14 최종발표·데모

## 개발 환경 버전 (고정)

| 도구 | 버전 | 고정 파일 |
| --- | --- | --- |
| Python | 3.12 | `.python-version` |
| 의존성 | `requirements.txt` | Colab과 로컬이 같은 목록을 쓴다 |
| 가상환경 | 저장소의 `.venv` (git 제외) | uv가 있으면 uv, 없으면 `python -m venv` |

팀원 노트북은 Windows(이동규)다. 학습은 Colab 또는 로컬 GPU, 데모는 노트북 CPU에서 돌린다.

### 작업 전 확인

세션에서 Python 명령을 처음 실행하기 전에 가상환경과 버전을 확인한다.

```bash
.venv/Scripts/python --version    # Windows. 3.12.x 여야 한다 (macOS/Linux: .venv/bin/python)
```

`.venv`가 없거나 버전이 다르면 작업을 진행하지 말고, 아래 설치 방법을 사용자에게 안내한다. **고정 버전을 현재 설치된 버전에 맞춰 바꾸지 않는다.**

### 규칙

- 시스템 Python이나 전역 `pip`에 패키지를 설치하지 않는다. 항상 `.venv` 안에서 설치·실행한다.
- 의존성을 추가하면 `requirements.txt`에 넣고 같은 커밋에 포함한다. 추가 전에 정말 필요한지 확인한다 (PROJECT_GUIDE.md 15장).
- `.python-version`이나 Python 버전을 바꿔야 할 이유가 생기면 바꾸기 전에 사용자에게 묻는다.
- Colab에서 돌릴 코드는 Colab 기본 Python에서도 동작해야 하므로 3.12 전용 문법에 의존하지 않는다 (`pyproject.toml`의 `requires-python`은 `>=3.10`).

### 설치 방법

**Windows (PowerShell)**

```powershell
# uv 사용 (권장)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # uv가 없을 때
uv venv --python 3.12
uv pip install -r requirements.txt

# uv 없이
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # uv가 없을 때
uv venv --python 3.12
uv pip install -r requirements.txt
```

**Colab**

```python
!git clone https://github.com/leedongkyu0908-ai/FaceCheck.git
%cd FaceCheck
!pip install -r requirements.txt
```

## 명령어

```bash
python scripts/extract_faces.py   # data/raw 영상 → data/crops 얼굴 크롭 + index.csv (옵션: -h)
pytest                            # 단위 테스트
# TODO: 분할 / 학습 / 평가 / 데모(streamlit run app/main.py) 명령이 생기면 여기에 추가
```

## 스킬과 플러그인

**Superpowers** 플러그인의 스킬을 아래 규칙으로 쓴다.

| 작업 | 규칙 |
| --- | --- |
| 새 기능 (분할, 학습·평가 파이프라인, 데모 앱 등) | brainstorming → writing-plans로 계획을 세우고 사용자 승인 후 시작한다 |
| 오타, 문서 수정, 작은 수정 | 계획 단계 없이 바로 수정한다 |
| 순수 로직 (크롭 박스, 샘플링, 파일명 파싱, 사람 단위 분할, 지표 계산) | test-driven-development로 테스트를 먼저 쓴다 |
| 웹캠·카메라, 데모 UI, 실제 영상 처리 | TDD를 고집하지 않는다. 실제 영상·웹캠으로 동작과 결과 이미지를 확인한다 |
| 원인을 모르는 버그, 이상하게 좋은·나쁜 성능 | systematic-debugging으로 원인을 찾는다. 성능이 너무 좋으면 누수·지름길부터 의심한다 |
| 완료 보고 전 | verification-before-completion으로 실제 동작을 확인한다 (테스트 실행, 스크립트 실행 결과) |

- 서브에이전트를 여러 개 띄우는 방식(subagent-driven-development, dispatching-parallel-agents)은 토큰을 많이 쓰므로, 큰 기능에만 쓰고 쓰기 전에 사용자에게 묻는다.
- 출처를 확인하지 않은 스킬이나 플러그인은 추가하지 않는다. 추가하기 전에 내용을 읽고 사용자에게 묻는다.

## 협업 규칙 (반드시 준수)

1. **이슈**: 작업 시작 전 GitHub 이슈 생성 (목적, 할 일 체크리스트, 담당자, 라벨, 마일스톤)
   - 라벨: `data` / `model` / `experiment` / `app` / `docs` / `chore`
   - 템플릿: `.github/ISSUE_TEMPLATE/` (작업 / 실험). 실험은 가설을 먼저 쓴다
2. **브랜치**: `main`에 직접 커밋하지 않는다. `종류/이슈번호-설명` (예: `feat/12-face-crop`, `exp/15-resnet-finetune`, `docs/20-readme`)
3. **커밋**: 작은 단위, Conventional Commits 형식의 **한국어** 메시지 (예: `feat: 영상에서 얼굴 크롭 후 프레임 추출 스크립트 추가`)
4. **PR**: `.github/PULL_REQUEST_TEMPLATE.md` 양식 (Closes #번호, 변경 내용, 실행 방법, 실험 결과, 리뷰 요청 사항). 리뷰어로 다른 팀원 지정
5. **머지 시**: `docs/devlog.md`에 `| 날짜 | 작업 내용 | 담당자 | PR 링크 |` 한 줄 추가. 머지 전에 PR 브랜치에 넣어 `main` 직접 커밋을 피한다
6. **확인 필수**: push, PR 생성, 머지, 저장소 설정 변경처럼 되돌리기 어려운 작업은 실행 전에 사용자에게 확인받는다

## 작업 규칙 요약

- 코드 주석·docstring은 **한국어**로 쓴다 (과제 필수 요건).
- 경로는 `pathlib`로 다루고, 경로·하이퍼파라미터는 config(yaml)나 CLI 인자로 받는다. Windows·Colab에서 모두 동작해야 한다.
- 얼굴 검출·크롭은 `src/facecheck/face.py`만 쓴다. 학습과 데모 앱이 같은 전처리를 써야 한다.
- **얼굴 이미지·영상·인물 매핑표, 모델 가중치(`*.pt`, `*.pth`, `*.onnx`)는 커밋하지 않는다.** 커밋 전에 `git status`로 확인한다.
- 인물은 익명 ID(`p01` …)로만 다룬다. 분할은 사람 단위, 태블릿 위조는 테스트 전용이다.
- 실험은 `experiments/<날짜>_<이슈번호>_<이름>/`에 config와 결과를 남기고, seed를 고정한다. Test 세트로 설정을 고르지 않는다.
- 그 밖의 원칙은 PROJECT_GUIDE.md 15장을 따른다.

## 응답 스타일

- 답변은 한국어로, 간결하고 바로 실행 가능하게
