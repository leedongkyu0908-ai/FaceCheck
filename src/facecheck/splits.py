"""사람 단위 분할: 인물 합치기 · 얼굴 2개 프레임 제외 · LOPO(한 명씩 빼고) fold 생성.

- 같은 사람이 한 fold의 train과 test에 동시에 들어가면 안 된다 (누수).
- val은 train 인물 각 영상의 frame_idx 기준 뒤 20% 구간이다. 같은 영상이라 점수가 낙관적이므로
  epoch 선택에만 쓰고 성능 보고에는 쓰지 않는다.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import pandas as pd


def prepare_frames(df: pd.DataFrame, merge_people: list[list[str]] | None = None,
                   exclude_multi_face: bool = True) -> pd.DataFrame:
    """index.csv DataFrame에 `person`(합친 인물 ID) 열을 붙이고 얼굴 2개 프레임을 뺀다.

    merge_people: [[a1, a4], [b1, ..., b8]] 처럼 같은 사람의 ID 묶음. 각 묶음은 첫 ID로 합친다.
    데이터에 없는 ID는 경고만 하고 무시한다.
    """
    df = df.copy()
    df["person_id"] = df["person_id"].astype(str)
    present = set(df["person_id"])
    mapping: dict[str, str] = {}
    for group in merge_people or []:
        group = [str(g) for g in group]
        missing = [g for g in group if g not in present]
        if missing:
            warnings.warn(f"merge_people의 ID가 데이터에 없어 무시합니다: {missing}", UserWarning)
        for pid in group:
            mapping[pid] = group[0]
    df["person"] = df["person_id"].map(lambda p: mapping.get(p, p))
    if exclude_multi_face:
        df = df[df["n_faces"] <= 1]
    return df.reset_index(drop=True)


@dataclass
class Fold:
    """LOPO fold 하나: test_person 한 명을 test로, 나머지를 train/val로."""

    name: str
    test_person: str
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def _split_val(df: pd.DataFrame, val_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """각 영상의 frame_idx 뒤쪽 val_ratio를 val로 뗀다. 1장짜리 영상은 전부 train.

    영상 이름은 원래 ID 폴더 안에서만 고유하므로(예: b1·b2 모두 real_s1_b.mp4)
    합친 person이 아니라 원래 person_id 기준으로 영상을 구분한다.
    """
    val_idx: list[int] = []
    for _, g in df.groupby(["person_id", "video"], sort=False):
        n = len(g)
        if n < 2 or val_ratio <= 0:
            continue
        k = max(1, math.ceil(n * val_ratio))
        val_idx.extend(g.sort_values("frame_idx").index[-k:])
    val = df.loc[val_idx]
    train = df.drop(index=val_idx)
    return train.reset_index(drop=True), val.reset_index(drop=True)


def lopo_folds(df: pd.DataFrame, val_ratio: float = 0.2,
               train_attacks: list[str] | None = None) -> list[Fold]:
    """사람 수만큼 fold를 만든다. df는 prepare_frames 결과.

    train_attacks: 예) ["phone"] → train·val에서 다른 공격(print)을 빼고 test에는 모두 남긴다
    (학습에 없던 공격 종류 일반화 실험).
    """
    people = sorted(df["person"].unique())
    if len(people) < 2:
        raise ValueError(f"LOPO는 사람이 2명 이상 필요합니다 (현재 {len(people)}명: {people})")
    if train_attacks is not None:
        known = set(df["attack"]) - {"none"}
        unknown = [a for a in train_attacks if a not in known]
        if unknown:  # 오타면 train에서 위조가 전부 빠진 채 조용히 학습된다
            raise ValueError(f"train_attacks에 데이터에 없는 공격 종류가 있습니다: {unknown} (있는 것: {sorted(known)})")
    folds = []
    for k, person in enumerate(people, 1):
        test = df[df["person"] == person].reset_index(drop=True)
        rest = df[df["person"] != person]
        if train_attacks is not None:
            keep = {"none", *train_attacks}
            rest = rest[rest["attack"].isin(keep)]
        train, val = _split_val(rest, val_ratio)
        folds.append(Fold(f"fold{k}_{person}", person, train, val, test))
    return folds


def all_data_split(df: pd.DataFrame, val_ratio: float = 0.2,
                   train_attacks: list[str] | None = None) -> Fold:
    """데모용 최종 모델: 모든 사람으로 학습한다 (test 없음). val은 각 영상 뒤 구간으로 epoch 선택에만 쓴다."""
    rest = df
    if train_attacks is not None:
        rest = df[df["attack"].isin({"none", *train_attacks})]
    train, val = _split_val(rest, val_ratio)
    return Fold("final", "", train, val, df.iloc[0:0])
