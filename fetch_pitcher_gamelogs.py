"""
MLB Stats API에서 선발투수 개인별 경기별(game-by-game) 투구 스탯을 수집한다.

pitcher_stats(시즌 최종 누적치)와 달리, 이 데이터는 등판 하나하나의 스탯 라인이라
"그 경기 이전까지의 누적치"(point-in-time ERA/WHIP 등)를 재구성하는 데 쓴다.
probable_pitchers에 실제로 등장한 투수만 대상으로 한다 (전체 투수 대비 호출 수를 줄임).

사용법:
    python fetch_pitcher_gamelogs.py                 # config.py에 정의된 전체 시즌 수집
    python fetch_pitcher_gamelogs.py --season 2023    # 특정 시즌만 수집

결과는 data/raw/pitcher_gamelog_{season}.parquet 로 저장된다. 투수-등판당 한 행.
"""
import argparse
import os

import pandas as pd

from config import MLB_API_BASE, RAW_DIR, START_SEASON, END_SEASON
from utils import fetch_json, logger

PIT_FIELDS = [
    "gamesStarted", "inningsPitched", "earnedRuns", "hits", "baseOnBalls",
    "homeRuns", "strikeOuts", "battersFaced", "runs",
]


def _pitcher_ids_for_season(season: int) -> list[int]:
    path = os.path.join(RAW_DIR, f"probable_pitchers_{season}.parquet")
    df = pd.read_parquet(path, columns=["home_pitcher_id", "away_pitcher_id"])
    ids = set(df["home_pitcher_id"].dropna()) | set(df["away_pitcher_id"].dropna())
    return sorted(int(i) for i in ids)


def _fetch_pitcher_gamelog(pitcher_id: int, season: int) -> list[dict]:
    url = f"{MLB_API_BASE}/people/{pitcher_id}/stats"
    params = {"stats": "gameLog", "group": "pitching", "season": season, "gameType": "R"}
    payload = fetch_json(url, params=params)

    rows = []
    for stat_block in payload.get("stats", []):
        for split in stat_block.get("splits", []):
            stat = split.get("stat", {})
            row = {
                "pitcher_id": pitcher_id,
                "season": season,
                "game_pk": split.get("game", {}).get("gamePk"),
                "game_date": split.get("date"),
                "team_id": split.get("team", {}).get("id"),
            }
            for f in PIT_FIELDS:
                row[f] = stat.get(f)
            rows.append(row)
    return rows


def fetch_season_pitcher_gamelogs(season: int) -> pd.DataFrame:
    pitcher_ids = _pitcher_ids_for_season(season)
    logger.info(f"{season} 시즌: 선발투수 {len(pitcher_ids)}명 게임로그 수집 시작")

    rows = []
    for i, pitcher_id in enumerate(pitcher_ids, start=1):
        rows.extend(_fetch_pitcher_gamelog(pitcher_id, season))
        if i % 50 == 0:
            logger.info(f"{season} 시즌: {i}/{len(pitcher_ids)}명 진행 중...")

    df = pd.DataFrame(rows)
    logger.info(f"{season} 시즌: 투수 게임로그 {len(df)}행 수집 완료")
    return df


def save_season(df: pd.DataFrame, season: int) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"pitcher_gamelog_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="MLB 선발투수 경기별 게임로그 수집")
    parser.add_argument("--season", type=int, default=None, help="특정 시즌만 수집 (예: 2023)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        df = fetch_season_pitcher_gamelogs(season)
        if not df.empty:
            save_season(df, season)


if __name__ == "__main__":
    main()
