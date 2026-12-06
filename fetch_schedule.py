"""
MLB Stats API에서 시즌별 정규시즌 경기 일정과 최종 스코어를 수집한다.

사용법:
    python fetch_schedule.py                 # config.py에 정의된 전체 시즌 수집
    python fetch_schedule.py --season 2023   # 특정 시즌만 수집

결과는 data/raw/schedule_{season}.parquet 로 저장된다.
"""
import argparse
import os

import pandas as pd

from config import MLB_API_BASE, SPORT_ID, START_SEASON, END_SEASON, RAW_DIR
from utils import fetch_json, logger


def fetch_season_schedule(season: int) -> pd.DataFrame:
    """한 시즌의 정규시즌(R) 경기 일정 + 스코어를 DataFrame으로 반환한다."""
    url = f"{MLB_API_BASE}/schedule"
    params = {
        "sportId": SPORT_ID,
        "season": season,
        "gameType": "R",  # R = Regular Season (포스트시즌 제외)
    }
    logger.info(f"{season} 시즌 일정 요청 중...")
    payload = fetch_json(url, params=params)

    rows = []
    for date_entry in payload.get("dates", []):
        for game in date_entry.get("games", []):
            status = game.get("status", {}).get("detailedState", "")
            if status != "Final":
                continue

            home = game["teams"]["home"]
            away = game["teams"]["away"]

            rows.append({
                "game_pk": game["gamePk"],
                "season": season,
                "game_date": game.get("officialDate"),
                "home_team_id": home["team"]["id"],
                "home_team_name": home["team"]["name"],
                "away_team_id": away["team"]["id"],
                "away_team_name": away["team"]["name"],
                "home_score": home.get("score"),
                "away_score": away.get("score"),
                "home_win": bool(home.get("isWinner", False)),
                "venue": game.get("venue", {}).get("name"),
            })

    df = pd.DataFrame(rows)
    logger.info(f"{season} 시즌: {len(df)}경기 수집 완료")
    return df


def save_season(df: pd.DataFrame, season: int) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"schedule_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="MLB 시즌 일정/스코어 수집")
    parser.add_argument("--season", type=int, default=None, help="특정 시즌만 수집 (예: 2023)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        df = fetch_season_schedule(season)
        if not df.empty:
            save_season(df, season)


if __name__ == "__main__":
    main()
