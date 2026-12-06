"""
schedule_{season}.parquet만으로 (추가 API 호출 없이) 팀별 휴식일수/이동거리 피처를 계산한다.

사용법:
    python build_schedule_features.py                 # config.py에 정의된 전체 시즌 계산
    python build_schedule_features.py --season 2023    # 특정 시즌만 계산

결과는 data/processed/schedule_features_{season}.parquet 로 저장된다.
팀당(경기당 2행: 홈/원정 관점) 한 행이며 컬럼은 다음과 같다:
    season, game_pk, game_date, team_id, is_home, venue,
    days_since_last_game  - 같은 시즌 내 직전 경기 이후 며칠 만인지 (시즌 첫 경기는 NaN)
    travel_km             - 직전 경기 구장에서 이번 구장까지의 대략적인 이동거리 (시즌 첫 경기는 NaN)

주의:
    시즌 경계(예: 2024 마지막 경기 -> 2025 첫 경기)는 휴식/이동 의미가 없어 시즌별로 끊어서 계산한다.
"""
import argparse
import math
import os

import pandas as pd

from ballpark_coordinates import VENUE_COORDS
from config import START_SEASON, END_SEASON, RAW_DIR, PROCESSED_DIR
from utils import logger

EARTH_RADIUS_KM = 6371.0


def _haversine_km(coord_a: tuple[float, float], coord_b: tuple[float, float]) -> float:
    lat1, lon1 = map(math.radians, coord_a)
    lat2, lon2 = map(math.radians, coord_b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def build_season_schedule_features(season: int) -> pd.DataFrame:
    """한 시즌의 팀별 휴식일수/이동거리 피처를 DataFrame으로 반환한다."""
    path = os.path.join(RAW_DIR, f"schedule_{season}.parquet")
    schedule = pd.read_parquet(path)
    schedule["game_date"] = pd.to_datetime(schedule["game_date"])

    unknown_venues = set(schedule["venue"].dropna().unique()) - set(VENUE_COORDS.keys())
    if unknown_venues:
        logger.warning(f"{season} 시즌: 좌표를 모르는 구장 발견 -> {sorted(unknown_venues)}")

    home = schedule[["game_pk", "game_date", "venue", "home_team_id"]].rename(
        columns={"home_team_id": "team_id"}
    )
    home["is_home"] = True
    away = schedule[["game_pk", "game_date", "venue", "away_team_id"]].rename(
        columns={"away_team_id": "team_id"}
    )
    away["is_home"] = False

    long_df = pd.concat([home, away], ignore_index=True)
    long_df = long_df.sort_values(["team_id", "game_date", "game_pk"]).reset_index(drop=True)

    prev_date = long_df.groupby("team_id")["game_date"].shift(1)
    prev_venue = long_df.groupby("team_id")["venue"].shift(1)

    long_df["days_since_last_game"] = (long_df["game_date"] - prev_date).dt.days

    def _travel(row_venue: str, row_prev_venue) -> float:
        if pd.isna(row_prev_venue):
            return float("nan")
        if row_venue == row_prev_venue:
            return 0.0
        coord_a = VENUE_COORDS.get(row_venue)
        coord_b = VENUE_COORDS.get(row_prev_venue)
        if coord_a is None or coord_b is None:
            return float("nan")
        return _haversine_km(coord_a, coord_b)

    long_df["travel_km"] = [
        _travel(v, pv) for v, pv in zip(long_df["venue"], prev_venue)
    ]

    long_df.insert(0, "season", season)
    logger.info(f"{season} 시즌: {len(long_df)}건 휴식일수/이동거리 계산 완료")
    return long_df


def save_season(df: pd.DataFrame, season: int) -> str:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    path = os.path.join(PROCESSED_DIR, f"schedule_features_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="팀별 휴식일수/이동거리 피처 계산")
    parser.add_argument("--season", type=int, default=None, help="특정 시즌만 계산 (예: 2023)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        df = build_season_schedule_features(season)
        if not df.empty:
            save_season(df, season)


if __name__ == "__main__":
    main()
