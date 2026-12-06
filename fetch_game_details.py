"""
MLB Stats API의 경기별 상세 정보(feed/live)에서 날씨/선발라인업/투수 등판 기록을 수집한다.

경기당 API 호출이 1번 필요하므로 시즌 전체를 돌리면 시간이 오래 걸린다
(정규시즌 기준 시즌당 약 2,400경기 -> 요청 간 지연 포함 수십 분 소요).
반드시 --season으로 범위를 좁혀서 필요한 시즌부터 받는 것을 권장한다.

사용법:
    python fetch_game_details.py --season 2025    # 2025 시즌만 수집

결과:
    data/raw/game_weather_{season}.parquet
        - game_pk, condition, temp_f, wind_speed_mph, wind_direction (경기당 1행)
    data/raw/game_lineups_{season}.parquet
        - game_pk, team_id, is_home, batting_order (선발 타순 9명의 player_id 리스트, 경기당 팀당 1행)
    data/raw/game_pitcher_usage_{season}.parquet
        - game_pk, team_id, is_home, pitcher_id, usage_order(0=선발), innings_pitched, pitches_thrown
          (경기당 팀당 등판 투수 수만큼 여러 행)
"""
import argparse
import os
import re

import pandas as pd

from config import MLB_GAME_FEED_BASE, START_SEASON, END_SEASON, RAW_DIR
from utils import fetch_json, logger

_WIND_RE = re.compile(r"(\d+)\s*mph,\s*(.+)")


def _parse_weather(game_pk: int, season: int, weather: dict) -> dict:
    wind_speed, wind_direction = None, None
    match = _WIND_RE.match(weather.get("wind", "") or "")
    if match:
        wind_speed = int(match.group(1))
        wind_direction = match.group(2)
        if wind_direction == "None":  # 돔구장 등 방향 정보가 없는 경우 API가 문자열 "None"을 보냄
            wind_direction = None

    temp = weather.get("temp")
    temp_f = int(temp) if temp not in (None, "") else None

    return {
        "season": season,
        "game_pk": game_pk,
        "condition": weather.get("condition"),
        "temp_f": temp_f,
        "wind_speed_mph": wind_speed,
        "wind_direction": wind_direction,
    }


def _parse_team_box(game_pk: int, season: int, team_id: int, is_home: bool, box: dict):
    """한 경기 한 팀의 선발라인업 1행 + 등판 투수 N행을 반환한다."""
    lineup_row = {
        "season": season,
        "game_pk": game_pk,
        "team_id": team_id,
        "is_home": is_home,
        "batting_order": [int(pid) for pid in box.get("battingOrder", [])],
    }

    players = box.get("players", {})
    pitcher_rows = []
    for order, pitcher_id in enumerate(box.get("pitchers", [])):
        stats = players.get(f"ID{pitcher_id}", {}).get("stats", {}).get("pitching", {})
        pitcher_rows.append({
            "season": season,
            "game_pk": game_pk,
            "team_id": team_id,
            "is_home": is_home,
            "pitcher_id": pitcher_id,
            "usage_order": order,
            "innings_pitched": stats.get("inningsPitched"),
            "pitches_thrown": stats.get("numberOfPitches"),
        })

    return lineup_row, pitcher_rows


def _load_existing(season: int):
    """이전에 저장된 3개 parquet과, 이미 수집 완료된 game_pk 집합을 반환한다."""
    frames = {}
    for name in ("game_weather", "game_lineups", "game_pitcher_usage"):
        path = os.path.join(RAW_DIR, f"{name}_{season}.parquet")
        frames[name] = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()

    done_game_pks = set(frames["game_lineups"]["game_pk"]) if not frames["game_lineups"].empty else set()
    return frames, done_game_pks


def fetch_season_game_details(season: int):
    """한 시즌의 날씨/라인업/투수등판 DataFrame 3개를 튜플로 반환한다.

    이미 수집된 game_pk(기존 game_lineups 파일 기준)는 건너뛰어, 하루 여러 번
    재실행해도 새로 끝난 경기만 API 호출한다.
    """
    schedule_path = os.path.join(RAW_DIR, f"schedule_{season}.parquet")
    schedule = pd.read_parquet(schedule_path, columns=["game_pk"])

    existing, done_game_pks = _load_existing(season)
    game_pks = [pk for pk in schedule["game_pk"].tolist() if int(pk) not in done_game_pks]

    if not game_pks:
        logger.info(f"{season} 시즌: 신규 완료 경기 없음, 건너뜀")
        return existing["game_weather"], existing["game_lineups"], existing["game_pitcher_usage"]

    logger.info(f"{season} 시즌: 신규 경기 {len(game_pks)}건 수집 시작 (경기당 1회 호출)")

    weather_rows, lineup_rows, pitcher_rows = [], [], []

    for i, game_pk in enumerate(game_pks, start=1):
        game_pk = int(game_pk)
        url = f"{MLB_GAME_FEED_BASE}/game/{game_pk}/feed/live"
        payload = fetch_json(url)

        weather = payload.get("gameData", {}).get("weather") or {}
        if weather:
            weather_rows.append(_parse_weather(game_pk, season, weather))

        teams_meta = payload.get("gameData", {}).get("teams", {})
        box_teams = payload.get("liveData", {}).get("boxscore", {}).get("teams", {})
        for side, is_home in (("home", True), ("away", False)):
            team_id = teams_meta.get(side, {}).get("id")
            box = box_teams.get(side, {})
            if team_id is None or not box:
                continue
            lineup_row, p_rows = _parse_team_box(game_pk, season, team_id, is_home, box)
            lineup_rows.append(lineup_row)
            pitcher_rows.extend(p_rows)

        if i % 200 == 0:
            logger.info(f"{season} 시즌: {i}/{len(game_pks)}건 진행 중...")

    logger.info(f"{season} 시즌: 신규 경기 상세 수집 완료 ({len(game_pks)}건)")
    return (
        pd.concat([existing["game_weather"], pd.DataFrame(weather_rows)], ignore_index=True),
        pd.concat([existing["game_lineups"], pd.DataFrame(lineup_rows)], ignore_index=True),
        pd.concat([existing["game_pitcher_usage"], pd.DataFrame(pitcher_rows)], ignore_index=True),
    )


def save(df: pd.DataFrame, name: str, season: int) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"{name}_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="경기별 날씨/라인업/투수등판 수집")
    parser.add_argument("--season", type=int, default=None, help="특정 시즌만 수집 (예: 2025)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        weather_df, lineups_df, pitchers_df = fetch_season_game_details(season)
        if not weather_df.empty:
            save(weather_df, "game_weather", season)
        if not lineups_df.empty:
            save(lineups_df, "game_lineups", season)
        if not pitchers_df.empty:
            save(pitchers_df, "game_pitcher_usage", season)


if __name__ == "__main__":
    main()
