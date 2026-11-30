# data/

> 이 폴더의 내용(이 README 제외)은 개인정보 보호를 위해 **git에 올리지 않습니다.**
> 팀 공유는 비공개 드라이브(Google Drive 등)를 사용합니다.

## 권장 배치

```
data/
├─ raw/                      # 원본 영상
│  └─ <person_id>/           # 예: p01, p02 ... (실명 대신 익명 ID)
│     ├─ real_<장소>_<조명>.mp4
│     └─ spoof_<기기>_<장소>_<조명>.mp4   # 기기: phone / monitor / print / tablet ...
├─ crops/                    # 얼굴 크롭 프레임 (전처리 스크립트 출력)
└─ splits/                   # 사람 단위 train/val/test 분할 목록(csv)
```

- 인물 ID ↔ 실명 매핑표는 저장소에 두지 않습니다.
- 테스트 전용 위조 기기(예: tablet)는 학습에 사용하지 않습니다.
