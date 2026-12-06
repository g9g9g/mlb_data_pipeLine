"""
MLB Stats API에서 타자 개인별 경기별(game-by-game) 타격 스탯을 수집한다.

game_lineups에 실제 선발 라인업으로 등장한 타자만 대상으로 한다(전체 타자 대비 호출 수를 줄임).
"그 경기 이전까지의" 롤링 OBP/SLG를 재구성해, 그날 실제로 나온 9명의 타선 강도를 계산하는 데 쓴다.

사용법:
    python fetch_batter_gamelogs.py                 # config.py에 정의된 전체 시즌 수집
    python fetch_batter_gamelogs.py --season 2023    # 특정 시즌만 수집

결과는 data/raw/batter_gamelog_{season}.parquet 로 저장된다. 타자-출장경기당 한 행.
"""
import argparse
import os

import pandas as pd

from config import MLB_API_BASE, RAW_DIR, START_SEASON, END_SEASON
from utils import fetch_json, logger

BAT_FIELDS = [
    "atBats", "hits", "doubles", "triples", "homeRuns", "baseOnBalls",
    "hitByPitch", "strikeOuts", "sacFlies", "totalBases", "plateAppearances",
]


def _batter_ids_for_season(season: int) -> list[int]:
    path = os.path.join(RAW_DIR, f"game_lineups_{season}.parquet")
    df = pd.read_parquet(path, columns=["batting_order"])
    ids = set()
    for lineup in df["batting_order"]:
        ids.update(int(pid) for pid in lineup)
    return sorted(ids)


def _fetch_batter_gamelog(batter_id: int, season: int) -> list[dict]:
    url = f"{MLB_API_BASE}/people/{batter_id}/stats"
    params = {"stats": "gameLog", "group": "hitting", "season": season, "gameType": "R"}
    payload = fetch_json(url, params=params)

    rows = []
    for stat_block in payload.get("stats", []):
        for split in stat_block.get("splits", []):
            stat = split.get("stat", {})
            row = {
                "batter_id": batter_id,
                "season": season,
                "game_pk": split.get("game", {}).get("gamePk"),
                "game_date": split.get("date"),
                "team_id": split.get("team", {}).get("id"),
            }
            for f in BAT_FIELDS:
                row[f] = stat.get(f)
            rows.append(row)
    return rows


def fetch_season_batter_gamelogs(season: int) -> pd.DataFrame:
    batter_ids = _batter_ids_for_season(season)
    logger.info(f"{season} 시즌: 라인업 등장 타자 {len(batter_ids)}명 게임로그 수집 시작")

    rows = []
    for i, batter_id in enumerate(batter_ids, start=1):
        rows.extend(_fetch_batter_gamelog(batter_id, season))
        if i % 50 == 0:
            logger.info(f"{season} 시즌: {i}/{len(batter_ids)}명 진행 중...")

    df = pd.DataFrame(rows)
    logger.info(f"{season} 시즌: 타자 게임로그 {len(df)}행 수집 완료")
    return df


def save_season(df: pd.DataFrame, season: int) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"batter_gamelog_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="MLB 타자(선발 라인업 등장) 경기별 게임로그 수집")
    parser.add_argument("--season", type=int, default=None, help="특정 시즌만 수집 (예: 2023)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        df = fetch_season_batter_gamelogs(season)
        if not df.empty:
            save_season(df, season)


if __name__ == "__main__":
    main()
