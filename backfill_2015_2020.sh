#!/bin/bash
# PROGRESS.md 11번: 2015~2020 게임로그류 백필 (game_details -> batter/pitcher/team gamelogs -> transactions -> point-in-time 피처 재생성)
# 예상 소요시간 약 4.1시간. fetch_game_details.py는 game_pk 기준 재실행시 이어받기 가능.
set -uo pipefail
cd "$(dirname "$0")"

SEASONS="2015 2016 2017 2018 2019 2020"

for s in $SEASONS; do
    echo "===== $s 시즌: fetch_game_details 시작 $(date) ====="
    python fetch_game_details.py --season "$s"

    echo "===== $s 시즌: fetch_batter_gamelogs 시작 $(date) ====="
    python fetch_batter_gamelogs.py --season "$s"

    echo "===== $s 시즌: fetch_pitcher_gamelogs 시작 $(date) ====="
    python fetch_pitcher_gamelogs.py --season "$s"

    echo "===== $s 시즌: fetch_team_gamelogs 시작 $(date) ====="
    python fetch_team_gamelogs.py --season "$s"

    echo "===== $s 시즌: fetch_transactions 시작 $(date) ====="
    python fetch_transactions.py --season "$s"

    echo "===== $s 시즌 완료 $(date) ====="
done

echo "===== build_pointintime_features 재생성 시작 $(date) ====="
python build_pointintime_features.py --seasons $SEASONS

echo "===== 백필 전체 완료 $(date) ====="
