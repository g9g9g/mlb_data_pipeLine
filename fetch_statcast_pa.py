"""
Baseball Savant의 pitch-by-pitch Statcast Search를 하루 단위로 받아, 타석(PA)이 끝나는
투구 행만 남겨 "타석별 xwOBA" 원자료를 만든다. 이걸로 시즌 최종 누적치가 아니라
game-by-game 롤링이 가능한 point-in-time 기대지표(xwOBA)를 재구성할 수 있다
(기존 statcast_*_expected_{season}.parquet는 시즌 최종 누적치라 이 용도로 못 씀).

주의: /statcast_search/csv 엔드포인트는 응답을 25,000행에서 자르는 것으로 확인됨(실측).
하루 요청량은 보통 2,000~5,000 투구(<25,000)라 안전하지만, 여러 날을 한 번에 묶어 요청하면
잘릴 수 있어 반드시 하루 단위로 쪼개서 요청해야 한다.

시즌당 스케줄에 등장한 실제 경기일수(~180일)만큼 요청하며, 요청당 5~10초 걸려 시즌 하나에
20~30분 정도 소요된다. 중간에 끊겨도 재실행 시 이어받을 수 있도록 날짜별 캐시
(data/raw/_statcast_pa_cache/{season}/{date}.parquet)를 남긴다.

사용법:
    python fetch_statcast_pa.py --season 2023
    python fetch_statcast_pa.py --seasons 2021 2022 2023 2024 2025

결과: data/raw/statcast_pa_{season}.parquet (타석당 1행)
컬럼: game_pk, game_date, batter, pitcher, events, description, bb_type, stand, p_throws,
      estimated_ba_using_speedangle(xba), estimated_woba_using_speedangle(xwoba),
      estimated_slg_using_speedangle(xslg), woba_value, launch_speed, launch_angle
"""
import argparse
import os
import time

import pandas as pd

from config import BASEBALL_SAVANT_BASE, RAW_DIR, START_SEASON, END_SEASON
from utils import fetch_csv, logger

CACHE_DIR = os.path.join(RAW_DIR, "_statcast_pa_cache")

KEEP_COLS = [
    "game_pk", "game_date", "batter", "pitcher", "events", "description", "bb_type",
    "stand", "p_throws",
    "estimated_ba_using_speedangle", "estimated_woba_using_speedangle",
    "estimated_slg_using_speedangle", "woba_value", "launch_speed", "launch_angle",
]

_RENAME = {
    "estimated_ba_using_speedangle": "xba",
    "estimated_woba_using_speedangle": "xwoba",
    "estimated_slg_using_speedangle": "xslg",
}


def _season_game_dates(season: int) -> list[str]:
    sched = pd.read_parquet(os.path.join(RAW_DIR, f"schedule_{season}.parquet"), columns=["game_date"])
    return sorted(sched["game_date"].unique())


def _fetch_day(date: str) -> pd.DataFrame:
    url = f"{BASEBALL_SAVANT_BASE}/statcast_search/csv"
    params = {
        "all": "true",
        "hfGT": "R|",
        "game_date_gt": date,
        "game_date_lt": date,
        "type": "details",
    }
    df = fetch_csv(url, params=params)
    if df.empty:
        return df
    pa = df[df["events"].notna()].copy()
    pa = pa[[c for c in KEEP_COLS if c in pa.columns]]
    return pa.rename(columns=_RENAME)


def fetch_season_statcast_pa(season: int) -> pd.DataFrame:
    dates = _season_game_dates(season)
    season_cache_dir = os.path.join(CACHE_DIR, str(season))
    os.makedirs(season_cache_dir, exist_ok=True)

    logger.info(f"{season} 시즌: Statcast 타석별 데이터 수집 시작 (경기일 {len(dates)}일)")
    frames = []
    t0 = time.time()
    for i, date in enumerate(dates, 1):
        cache_path = os.path.join(season_cache_dir, f"{date}.parquet")
        if os.path.exists(cache_path):
            frames.append(pd.read_parquet(cache_path))
            continue
        try:
            pa = _fetch_day(date)
        except Exception as e:
            logger.warning(f"{season} 시즌 {date}: 요청 실패, 건너뜀 ({e})")
            continue
        pa.to_parquet(cache_path, index=False)
        frames.append(pa)
        if i % 20 == 0:
            elapsed = time.time() - t0
            logger.info(f"{season} 시즌: {i}/{len(dates)}일 처리 ({elapsed:.0f}초 경과)")

    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    result["season"] = season
    logger.info(f"{season} 시즌: 타석 {len(result)}건 수집 완료")
    return result


def save_season(df: pd.DataFrame, season: int) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"statcast_pa_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Baseball Savant 타석별 Statcast(xwOBA 등) 수집")
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--seasons", type=int, nargs="+", default=None)
    args = parser.parse_args()

    if args.seasons:
        seasons = args.seasons
    elif args.season:
        seasons = [args.season]
    else:
        seasons = range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        schedule_path = os.path.join(RAW_DIR, f"schedule_{season}.parquet")
        if not os.path.exists(schedule_path):
            logger.warning(f"{season} 시즌: schedule 파일 없음, 건너뜀")
            continue
        df = fetch_season_statcast_pa(season)
        if not df.empty:
            save_season(df, season)


if __name__ == "__main__":
    main()
