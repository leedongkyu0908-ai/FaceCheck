# data/

> 이 폴더의 내용(이 README 제외)은 개인정보 보호를 위해 **git에 올리지 않습니다.**
> 팀 공유는 비공개 드라이브(Google Drive 등)를 사용합니다.

## 권장 배치

```
data/
├─ raw/                      # 원본 영상
│  └─ <person_id>/           # 예: p01, p02 ... (실명 대신 익명 ID)
│     ├─ real_<장소>_<조명>[_기타].mp4
│     └─ spoof_<기기>_<장소>_<조명>[_기타].mp4   # 기기: phone / monitor / print / tablet ...
├─ crops/                    # scripts/extract_faces.py 출력
│  ├─ s1/ s1.5/ s2/          # 크롭 범위별 이미지 (<인물ID>/<영상>/f000123.jpg)
│  └─ index.csv              # 프레임별 메타데이터 (라벨, 기기, 장소, 조명, 검출 점수, 얼굴 수 ...)
└─ splits/                   # 사람 단위 train/val/test 분할 목록(csv)
```

- 파일명 예: `real_lab_fluor.mp4`, `spoof_phone_home_dark.mp4`, `spoof_print_lab_natural_phonecam.mp4`
  - 장소·조명은 짧은 영문 소문자, `_` 로 구분 (`_기타`에는 카메라 종류 등 자유 기입)
  - `real_` / `spoof_` 로 시작하지 않는 파일은 전처리에서 건너뜁니다.
- **Spoof 촬영 시 사진·폰을 든 사람의 실제 얼굴이 화면에 같이 나오지 않게** 해주세요. 같이 나오면 라벨이 오염됩니다. (index.csv의 `n_faces > 1` 로 점검 가능)
- 인물 ID ↔ 실명 매핑표는 저장소에 두지 않습니다.
- 테스트 전용 위조 기기(예: tablet)는 학습에 사용하지 않습니다.
