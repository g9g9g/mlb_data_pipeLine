"""
Baseball Savant(Statcast)에서 타자/투수 시즌별 기대 지표(xwOBA, xERA 등)를 수집한다.

사용법:
    python fetch_statcast_expected_stats.py                 # config.py에 정의된 전체 시즌 수집
    python fetch_statcast_expected_stats.py --season 2023    # 특정 시즌만 수집

결과:
    data/raw/statcast_batter_expected_{season}.parquet
        - xba, xslg, xwoba 등 타자 기대 지표
    data/raw/statcast_pitcher_expected_{season}.parquet
        - xba, xslg, xwoba, xera 등 투수 기대 지표

참고:
    Statcast는 2015시즌부터 전 구장 트래킹이 완료되어 있다.
    min=1로 요청해 규정타석/이닝 미달 선수도 모두 포함한다 (기본값 min=q는 규정 이상만 반환).
"""
import argparse
import os

import pandas as pd

from config import BASEBALL_SAVANT_BASE, START_SEASON, END_SEASON, RAW_DIR
from utils import fetch_csv, logger

_RENAME_COMMON = {
    "last_name, first_name": "player_name",
    "player_id": "player_id",
    "year": "season",
    "pa": "pa",
    "bip": "bip",
    "ba": "ba",
    "est_ba": "xba",
    "est_ba_minus_ba_diff": "xba_diff",
    "slg": "slg",
    "est_slg": "xslg",
    "est_slg_minus_slg_diff": "xslg_diff",
    "woba": "woba",
    "est_woba": "xwoba",
    "est_woba_minus_woba_diff": "xwoba_diff",
}
_RENAME_PITCHER_ONLY = {
    "era": "era",
    "xera": "xera",
    "era_minus_xera_diff": "era_xera_diff",
}


def _fetch_expected_stats(season: int, player_type: str) -> pd.DataFrame:
    """한 시즌의 타자(batter) 또는 투수(pitcher) 기대 지표를 DataFrame으로 반환한다."""
    url = f"{BASEBALL_SAVANT_BASE}/leaderboard/expected_statistics"
    params = {
        "type": player_type,
        "year": season,
        "min": 1,
        "csv": "true",
    }
    df = fetch_csv(url, params=params)

    rename = dict(_RENAME_COMMON)
    if player_type == "pitcher":
        rename.update(_RENAME_PITCHER_ONLY)
    df = df.rename(columns=rename)

    return df


def fetch_batter_expected_stats(season: int) -> pd.DataFrame:
    logger.info(f"{season} 시즌 타자 기대 지표(xwOBA 등) 요청 중...")
    df = _fetch_expected_stats(season, "batter")
    logger.info(f"{season} 시즌: {len(df)}명 타자 기대 지표 수집 완료")
    return df


def fetch_pitcher_expected_stats(season: int) -> pd.DataFrame:
    logger.info(f"{season} 시즌 투수 기대 지표(xERA 등) 요청 중...")
    df = _fetch_expected_stats(season, "pitcher")
    logger.info(f"{season} 시즌: {len(df)}명 투수 기대 지표 수집 완료")
    return df


def save(df: pd.DataFrame, name: str, season: int) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"{name}_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Baseball Savant 타자/투수 기대 지표 수집")
    parser.add_argument("--season", type=int, default=None, help="특정 시즌만 수집 (예: 2023)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        batters_df = fetch_batter_expected_stats(season)
        if not batters_df.empty:
            save(batters_df, "statcast_batter_expected", season)

        pitchers_df = fetch_pitcher_expected_stats(season)
        if not pitchers_df.empty:
            save(pitchers_df, "statcast_pitcher_expected", season)


if __name__ == "__main__":
    main()
