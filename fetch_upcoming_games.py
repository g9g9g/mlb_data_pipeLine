"""
아직 끝나지 않은(또는 진행 중인) 경기를 포함해 특정 날짜의 MLB 일정 + 예상 선발투수를 가져온다.

fetch_schedule.py/fetch_probable_pitchers.py는 학습 데이터용이라 status=="Final"(경기 종료)인
행만 남기지만, "경기 시작 전 예측"을 하려면 아직 안 끝난 경기 정보가 필요하다. 이 스크립트는
그 반대로 Postponed(우천취소 등)/Cancelled만 걸러내고 나머지는 상태와 무관하게 전부 가져온다.

사용법:
    python fetch_upcoming_games.py                  # 오늘(미국 동부시간 기준) 일정
    python fetch_upcoming_games.py --date 2026-07-14

결과는 DataFrame으로 반환만 하고 파일로 저장하지 않는다(경기 상태가 계속 바뀌는 휘발성 데이터라
학습 데이터셋처럼 영구 보관할 이유가 없음 - predict_upcoming_games.py에서 즉석으로 사용).
"""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from config import MLB_API_BASE, SPORT_ID
from utils import fetch_json, logger

EXCLUDED_STATUSES = {"Postponed", "Cancelled", "Suspended"}


def today_us_eastern() -> str:
    """MLB이 경기를 날짜로 구분하는 기준인 미국 동부시간(ET) 기준 오늘 날짜."""
    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")


def fetch_games_for_date(date: str) -> pd.DataFrame:
    """특정 날짜(YYYY-MM-DD)의 경기 일정 + 예상 선발투수를 상태와 무관하게 가져온다."""
    url = f"{MLB_API_BASE}/schedule"
    params = {
        "sportId": SPORT_ID,
        "date": date,
        "gameType": "R",
        "hydrate": "probablePitcher",
    }
    logger.info(f"{date} 경기 일정 요청 중...")
    payload = fetch_json(url, params=params)

    rows = []
    for date_entry in payload.get("dates", []):
        for game in date_entry.get("games", []):
            status = game.get("status", {}).get("detailedState", "")
            if status in EXCLUDED_STATUSES:
                continue

            home = game["teams"]["home"]
            away = game["teams"]["away"]
            home_pitcher = home.get("probablePitcher") or {}
            away_pitcher = away.get("probablePitcher") or {}

            rows.append({
                "game_pk": game["gamePk"],
                "game_date": game.get("officialDate"),
                "status": status,
                "home_team_id": home["team"]["id"],
                "home_team_name": home["team"]["name"],
                "away_team_id": away["team"]["id"],
                "away_team_name": away["team"]["name"],
                "home_pitcher_id": home_pitcher.get("id"),
                "home_pitcher_name": home_pitcher.get("fullName"),
                "away_pitcher_id": away_pitcher.get("id"),
                "away_pitcher_name": away_pitcher.get("fullName"),
                "venue": game.get("venue", {}).get("name"),
            })

    df = pd.DataFrame(rows)
    logger.info(f"{date}: {len(df)}경기 수집 완료 (상태별: {df['status'].value_counts().to_dict() if not df.empty else {}})")
    return df


def main():
    parser = argparse.ArgumentParser(description="특정 날짜의 MLB 경기 일정(진행 전/중 포함) 조회")
    parser.add_argument("--date", type=str, default=None, help="YYYY-MM-DD, 기본값은 오늘(미국 동부시간)")
    args = parser.parse_args()

    date = args.date or today_us_eastern()
    df = fetch_games_for_date(date)
    if df.empty:
        print(f"{date}: 경기 없음")
        return
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
