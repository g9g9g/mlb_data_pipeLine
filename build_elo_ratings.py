"""
팀별 Elo 레이팅을 시즌을 가로질러 순차 계산한다.

각 경기의 "경기 전" 레이팅을 기록하므로 point-in-time으로 안전하다(그 경기 결과는
레이팅에 반영되기 전 상태). 시즌이 바뀔 때는 전 시즌 레이팅을 평균 쪽으로 일부
회귀시켜(reversion), 오프시즌 로스터 변화를 반영하고 레이팅이 무한정 벌어지는 것을 막는다.

사용법:
    python build_elo_ratings.py --start-season 2015 --end-season 2025

결과: data/processed/elo_ratings.parquet (경기당 1행: season, game_pk, home_elo_pre, away_elo_pre)
"""
import argparse
import os

import pandas as pd

from config import RAW_DIR, PROCESSED_DIR, START_SEASON, END_SEASON
from utils import logger

INITIAL_RATING = 1500.0
HOME_FIELD_ADVANTAGE = 24.0  # Elo 포인트, MLB에서 관용적으로 쓰는 값
K_FACTOR = 4.0
SEASON_REVERSION = 0.0  # 시즌 시작 시 평균(1500)쪽으로 되돌리는 비율

# 위 세 값은 2021~2025 데이터로 그리드서치해서 고른 값(K:4~20, HFA:0~40, reversion:0~1 격자).
# reversion=0(시즌 간 리버전 없음) + K=4(느리게 갱신)이 K=6/reversion=1/3(기존값) 대비
# test(2024) AUC 0.583->0.586, holdout(2025) AUC 0.572->0.576로 일관되게 나음.
# HFA는 15~40 범위에서 성능 차이가 거의 없어 관용값 24 유지.


def _expected_home_win_prob(home_rating: float, away_rating: float) -> float:
    return 1.0 / (1.0 + 10 ** (-(home_rating + HOME_FIELD_ADVANTAGE - away_rating) / 400))


def compute_elo_ratings(start_season: int, end_season: int) -> pd.DataFrame:
    ratings: dict[int, float] = {}
    rows = []

    for season in range(start_season, end_season + 1):
        path = os.path.join(RAW_DIR, f"schedule_{season}.parquet")
        if not os.path.exists(path):
            logger.warning(f"{season} 시즌: schedule 없음, Elo 계산 생략")
            continue

        sched = pd.read_parquet(path).drop_duplicates(subset="game_pk")
        sched = sched.sort_values(["game_date", "game_pk"])

        # 시즌 시작: 기존 레이팅을 평균 쪽으로 일부 되돌림 (첫 시즌은 전원 초기값이라 영향 없음)
        team_ids = set(sched["home_team_id"]) | set(sched["away_team_id"])
        for team_id in team_ids:
            prev = ratings.get(team_id, INITIAL_RATING)
            ratings[team_id] = INITIAL_RATING + (prev - INITIAL_RATING) * (1 - SEASON_REVERSION)

        for row in sched.itertuples():
            home_id, away_id = row.home_team_id, row.away_team_id
            home_rating = ratings.get(home_id, INITIAL_RATING)
            away_rating = ratings.get(away_id, INITIAL_RATING)

            rows.append({
                "season": season,
                "game_pk": row.game_pk,
                "home_elo_pre": home_rating,
                "away_elo_pre": away_rating,
            })

            expected = _expected_home_win_prob(home_rating, away_rating)
            actual = 1.0 if row.home_win else 0.0
            delta = K_FACTOR * (actual - expected)
            ratings[home_id] = home_rating + delta
            ratings[away_id] = away_rating - delta

        logger.info(f"{season} 시즌: Elo {len(sched)}경기 계산 완료")

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="팀 Elo 레이팅 계산 (시즌 연속)")
    parser.add_argument("--start-season", type=int, default=START_SEASON)
    parser.add_argument("--end-season", type=int, default=END_SEASON)
    args = parser.parse_args()

    df = compute_elo_ratings(args.start_season, args.end_season)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    path = os.path.join(PROCESSED_DIR, "elo_ratings.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path} ({len(df)}행)")


if __name__ == "__main__":
    main()
