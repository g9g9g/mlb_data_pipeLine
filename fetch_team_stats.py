"""
MLB Stats API에서 시즌별 팀 타격/투구 스탯을 수집한다.

사용법:
    python fetch_team_stats.py                 # config.py에 정의된 전체 시즌 수집
    python fetch_team_stats.py --season 2023    # 특정 시즌만 수집

결과는 data/raw/team_stats_{season}.parquet 로 저장된다.
한 팀당 한 행이며, 타격 스탯은 bat_ 접두사, 투구 스탯은 pit_ 접두사를 붙인다.
"""
import argparse
import os

import pandas as pd

from config import MLB_API_BASE, SPORT_ID, START_SEASON, END_SEASON, RAW_DIR
from utils import fetch_json, logger


def _fetch_group(season: int, group: str) -> pd.DataFrame:
    """한 시즌의 팀별 타격(hitting) 또는 투구(pitching) 스탯을 DataFrame으로 반환한다."""
    url = f"{MLB_API_BASE}/teams/stats"
    params = {
        "season": season,
        "sportId": SPORT_ID,
        "group": group,
        "stats": "season",
    }
    payload = fetch_json(url, params=params)

    rows = []
    for stat_block in payload.get("stats", []):
        for split in stat_block.get("splits", []):
            row = {
                "team_id": split["team"]["id"],
                "team_name": split["team"]["name"],
            }
            row.update(split.get("stat", {}))
            rows.append(row)

    return pd.DataFrame(rows)


def fetch_team_season_stats(season: int) -> pd.DataFrame:
    """한 시즌의 팀별 타격+투구 스탯을 하나의 DataFrame으로 합쳐 반환한다."""
    logger.info(f"{season} 시즌 팀 스탯 요청 중...")

    hitting = _fetch_group(season, "hitting")
    pitching = _fetch_group(season, "pitching")

    hitting = hitting.rename(columns={
        c: f"bat_{c}" for c in hitting.columns if c not in ("team_id", "team_name")
    })
    pitching = pitching.rename(columns={
        c: f"pit_{c}" for c in pitching.columns if c not in ("team_id", "team_name")
    })

    df = hitting.merge(pitching, on=["team_id", "team_name"], how="outer")
    df.insert(0, "season", season)

    logger.info(f"{season} 시즌: {len(df)}팀 스탯 수집 완료")
    return df


def save_season(df: pd.DataFrame, season: int) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"team_stats_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="MLB 팀 타격/투구 스탯 수집")
    parser.add_argument("--season", type=int, default=None, help="특정 시즌만 수집 (예: 2023)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        df = fetch_team_season_stats(season)
        if not df.empty:
            save_season(df, season)


if __name__ == "__main__":
    main()
