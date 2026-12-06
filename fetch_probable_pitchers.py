"""
MLB Stats API에서 (1) 경기별 예상 선발투수와 (2) 투수 개인별 시즌 스탯을 수집한다.

사용법:
    python fetch_probable_pitchers.py                 # config.py에 정의된 전체 시즌 수집
    python fetch_probable_pitchers.py --season 2023    # 특정 시즌만 수집

결과:
    data/raw/probable_pitchers_{season}.parquet  - 경기별 홈/원정 예상 선발투수
    data/raw/pitcher_stats_{season}.parquet      - 투수 개인별 시즌 누적 스탯 (ERA 등)
"""
import argparse
import os

import pandas as pd

from config import MLB_API_BASE, SPORT_ID, START_SEASON, END_SEASON, RAW_DIR
from utils import fetch_json, logger


def fetch_season_probable_pitchers(season: int) -> pd.DataFrame:
    """한 시즌의 경기별 홈/원정 예상 선발투수를 DataFrame으로 반환한다."""
    url = f"{MLB_API_BASE}/schedule"
    params = {
        "sportId": SPORT_ID,
        "season": season,
        "gameType": "R",
        "hydrate": "probablePitcher",
    }
    logger.info(f"{season} 시즌 예상 선발투수 요청 중...")
    payload = fetch_json(url, params=params)

    rows = []
    for date_entry in payload.get("dates", []):
        for game in date_entry.get("games", []):
            status = game.get("status", {}).get("detailedState", "")
            if status != "Final":
                continue

            home = game["teams"]["home"]
            away = game["teams"]["away"]
            home_pitcher = home.get("probablePitcher") or {}
            away_pitcher = away.get("probablePitcher") or {}

            rows.append({
                "game_pk": game["gamePk"],
                "season": season,
                "game_date": game.get("officialDate"),
                "home_team_id": home["team"]["id"],
                "home_pitcher_id": home_pitcher.get("id"),
                "home_pitcher_name": home_pitcher.get("fullName"),
                "away_team_id": away["team"]["id"],
                "away_pitcher_id": away_pitcher.get("id"),
                "away_pitcher_name": away_pitcher.get("fullName"),
            })

    df = pd.DataFrame(rows)
    logger.info(f"{season} 시즌: {len(df)}경기 예상 선발투수 수집 완료")
    return df


def fetch_pitcher_season_stats(season: int) -> pd.DataFrame:
    """한 시즌의 투수 개인별 누적 스탯(ERA 등)을 DataFrame으로 반환한다."""
    url = f"{MLB_API_BASE}/stats"
    params = {
        "group": "pitching",
        "stats": "season",
        "season": season,
        "sportId": SPORT_ID,
        "playerPool": "all",
        "limit": 2000,
    }
    logger.info(f"{season} 시즌 투수 개인 스탯 요청 중...")
    payload = fetch_json(url, params=params)

    rows = []
    for stat_block in payload.get("stats", []):
        for split in stat_block.get("splits", []):
            player = split.get("player", {})
            team = split.get("team", {})
            row = {
                "season": season,
                "pitcher_id": player.get("id"),
                "pitcher_name": player.get("fullName"),
                "team_id": team.get("id"),
                "team_name": team.get("name"),
            }
            row.update(split.get("stat", {}))
            rows.append(row)

    df = pd.DataFrame(rows)
    logger.info(f"{season} 시즌: {len(df)}명 투수 스탯 수집 완료")
    return df


def save(df: pd.DataFrame, name: str, season: int) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"{name}_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="MLB 예상 선발투수 + 투수 개인 시즌 스탯 수집")
    parser.add_argument("--season", type=int, default=None, help="특정 시즌만 수집 (예: 2023)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        pitchers_df = fetch_season_probable_pitchers(season)
        if not pitchers_df.empty:
            save(pitchers_df, "probable_pitchers", season)

        stats_df = fetch_pitcher_season_stats(season)
        if not stats_df.empty:
            save(stats_df, "pitcher_stats", season)


if __name__ == "__main__":
    main()
