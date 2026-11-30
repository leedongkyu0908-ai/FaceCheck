#!/usr/bin/env bash
# GitHub 라벨·마일스톤 초기 세팅 스크립트 (저장소 루트에서 1회 실행)
# 사용법: bash scripts/setup_github.sh   (gh CLI 로그인 필요)
set -euo pipefail

# --- 라벨: 이름 / 색상 / 설명 (이미 있으면 --force로 덮어씀) ---
gh label create data       --color 1D76DB --description "데이터 수집·전처리"   --force
gh label create model      --color 5319E7 --description "모델 구조·학습 코드"   --force
gh label create experiment --color FBCA04 --description "비교 실험·결과 기록"   --force
gh label create app        --color 0E8A16 --description "데모 앱"             --force
gh label create docs       --color C5DEF5 --description "README·발표·문서"     --force
gh label create chore      --color BFBFBF --description "환경·설정·기타"       --force

# --- 마일스톤: 마감일은 해당 날짜 자정 직전(KST) 기준 ---
repo=$(gh repo view --json nameWithOwner -q .nameWithOwner)
gh api --silent "repos/$repo/milestones" -f title="중간발표" -f due_on="2026-12-07T14:59:59Z" \
  -f description="12/7 중간발표: 데이터 수집 완료, 기준 모델 결과"
gh api --silent "repos/$repo/milestones" -f title="최종발표" -f due_on="2026-12-14T14:59:59Z" \
  -f description="12/14 최종발표·데모: 비교 실험, 데모 앱, PPT"
