"""
MLB Stats API에서 팀별 경기별(game-by-game) 타격/투구 스탯을 수집한다.

team_stats(시즌 최종 누적치)와 달리, 이 데이터는 경기 하나하나의 스탯 라인이라
"그 경기 이전까지의 누적치"(point-in-time)를 재구성하는 데 쓴다.

사용법:
    python fetch_team_gamelogs.py                 # config.py에 정의된 전체 시즌 수집
    python fetch_team_gamelogs.py --season 2023    # 특정 시즌만 수집

결과는 data/raw/team_gamelog_{season}.parquet 로 저장된다.
팀-경기당 한 행이며, 타격 스탯은 bat_ 접두사, 투구 스탯은 pit_ 접두사를 붙인다.
"""
import argparse
import os

import pandas as pd

from config import MLB_API_BASE, RAW_DIR, START_SEASON, END_SEASON
from utils import fetch_json, logger

BAT_FIELDS = [
    "atBats", "hits", "doubles", "triples", "homeRuns", "baseOnBalls",
    "hitByPitch", "strikeOuts", "sacFlies", "totalBases", "runs",
    "stolenBases", "caughtStealing", "plateAppearances",
]
PIT_FIELDS = [
    "inningsPitched", "earnedRuns", "hits", "baseOnBalls", "homeRuns",
    "strikeOuts", "battersFaced", "runs",
]


def _team_ids_for_season(season: int) -> list[int]:
    schedule_path = os.path.join(RAW_DIR, f"schedule_{season}.parquet")
    schedule = pd.read_parquet(schedule_path, columns=["home_team_id", "away_team_id"])
    return sorted(set(schedule["home_team_id"]) | set(schedule["away_team_id"]))


def _fetch_team_group(team_id: int, season: int, group: str, fields: list[str]) -> list[dict]:
    url = f"{MLB_API_BASE}/teams/{team_id}/stats"
    params = {"stats": "gameLog", "group": group, "season": season, "gameType": "R"}
    payload = fetch_json(url, params=params)

    rows = []
    for stat_block in payload.get("stats", []):
        for split in stat_block.get("splits", []):
            stat = split.get("stat", {})
            row = {
                "team_id": team_id,
                "season": season,
                "game_pk": split.get("game", {}).get("gamePk"),
                "game_date": split.get("date"),
                "game_number": split.get("game", {}).get("gameNumber", 1),
                "is_home": split.get("isHome"),
                "is_win": split.get("isWin"),
                "opponent_team_id": split.get("opponent", {}).get("id"),
            }
            for f in fields:
                row[f] = stat.get(f)
            rows.append(row)
    return rows


def fetch_season_gamelogs(season: int) -> pd.DataFrame:
    team_ids = _team_ids_for_season(season)
    logger.info(f"{season} 시즌: 팀 {len(team_ids)}개 게임로그 수집 시작")

    bat_rows, pit_rows = [], []
    for team_id in team_ids:
        bat_rows.extend(_fetch_team_group(team_id, season, "hitting", BAT_FIELDS))
        pit_rows.extend(_fetch_team_group(team_id, season, "pitching", PIT_FIELDS))

    bat_df = pd.DataFrame(bat_rows).rename(columns={f: f"bat_{f}" for f in BAT_FIELDS})
    pit_df = pd.DataFrame(pit_rows).rename(columns={f: f"pit_{f}" for f in PIT_FIELDS})

    # 병합 키: team_id + game_pk (양쪽 다 같은 경기 기준)
    merged = bat_df.merge(
        pit_df[["team_id", "game_pk"] + [f"pit_{f}" for f in PIT_FIELDS]],
        on=["team_id", "game_pk"], how="outer",
    )

    logger.info(f"{season} 시즌: 팀 게임로그 {len(merged)}행 수집 완료")
    return merged


def save_season(df: pd.DataFrame, season: int) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"team_gamelog_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="MLB 팀 경기별 게임로그 수집")
    parser.add_argument("--season", type=int, default=None, help="특정 시즌만 수집 (예: 2023)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        df = fetch_season_gamelogs(season)
        if not df.empty:
            save_season(df, season)


if __name__ == "__main__":
    main()
