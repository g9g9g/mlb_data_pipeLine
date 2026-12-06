"""
경기 시점 기준(look-ahead 없는) 피처 테이블을 만든다.

team_gamelog/pitcher_gamelog(경기별 raw 스탯)를 팀/투수별로 시즌 내 누적한 뒤,
"그 경기 이전까지의" 누적치만 잘라내 해당 경기에 붙인다. schedule_features(휴식일/이동거리)는
이미 point-in-time이라 그대로 merge한다.

결과: data/processed/model_features_{season}.parquet (경기당 1행, 모델 학습용)

사용법:
    python build_pointintime_features.py --season 2024
    python build_pointintime_features.py --seasons 2021 2022 2023 2024 2025
"""
import argparse
import os

import numpy as np
import pandas as pd

from ballpark_coordinates import VENUE_COORDS
from config import RAW_DIR, PROCESSED_DIR, START_SEASON
from utils import logger

PARK_FACTOR_LOOKBACK_SEASONS = 3
PARK_FACTOR_MIN_GAMES = 100

BAT_RAW = [
    "atBats", "hits", "doubles", "triples", "homeRuns", "baseOnBalls",
    "hitByPitch", "strikeOuts", "sacFlies", "totalBases", "runs",
]
PIT_TEAM_RAW = ["earnedRuns", "hits", "baseOnBalls", "homeRuns", "strikeOuts", "battersFaced", "runs"]
PIT_SP_RAW = ["earnedRuns", "hits", "baseOnBalls", "homeRuns", "strikeOuts", "battersFaced"]


def _ip_to_outs(ip) -> float:
    """MLB이닝 표기("6.1" = 6이닝 1아웃, "6.2" = 6이닝 2아웃)를 총 아웃수로 변환."""
    if pd.isna(ip):
        return 0.0
    whole, _, frac = str(ip).partition(".")
    whole_outs = int(whole) * 3 if whole not in ("", "nan") else 0
    frac_outs = int(frac[0]) if frac else 0
    return float(whole_outs + frac_outs)


TEAM_ROLLING_WINDOW = 15  # 팀 타격/투구: 최근 15경기
PITCHER_ROLLING_WINDOW = 5  # 선발투수: 최근 5선발(약 한 바퀴)


def _rolling_before(df: pd.DataFrame, group_cols: list[str], sort_cols: list[str], raw_cols: list[str], window: int) -> pd.DataFrame:
    """group_cols 기준으로 sort_cols 순 정렬 후, 각 행 기준 '직전 최대 window경기'의 합을 반환한다 (해당 경기 자신은 제외).

    시즌 초반이라 window만큼 안 쌓였으면 그때까지 쌓인 경기만으로 계산한다(n_games_before로 개수 확인 가능).
    """
    df = df.sort_values(sort_cols).copy()
    parts = []
    for _, g in df.groupby(group_cols, sort=False):
        shifted = g[raw_cols].shift(1)
        rolled = shifted.rolling(window, min_periods=1).sum()
        rolled["n_games_before"] = shifted[raw_cols[0]].rolling(window, min_periods=1).count()
        rolled.index = g.index
        parts.append(rolled)
    return pd.concat(parts).loc[df.index]


def build_team_pointintime(season: int) -> pd.DataFrame:
    gl = pd.read_parquet(os.path.join(RAW_DIR, f"team_gamelog_{season}.parquet"))
    gl["pit_outs"] = gl["pit_inningsPitched"].map(_ip_to_outs)
    bat_cols = [f"bat_{c}" for c in BAT_RAW]
    pit_cols = [f"pit_{c}" for c in PIT_TEAM_RAW]
    raw_cols = bat_cols + pit_cols + ["pit_outs"]
    for c in bat_cols + pit_cols:
        gl[c] = pd.to_numeric(gl[c])

    cum = _rolling_before(gl, ["team_id", "season"], ["game_date", "game_number"], raw_cols, TEAM_ROLLING_WINDOW)
    out = gl[["team_id", "season", "game_pk"]].loc[cum.index].join(cum)

    n = out["n_games_before"].replace(0, np.nan)  # 0경기째는 분모 0 방지, 아래서 전부 NaN 처리됨
    out["team_avg"] = out["bat_hits"] / out["bat_atBats"]
    out["team_obp"] = (out["bat_hits"] + out["bat_baseOnBalls"] + out["bat_hitByPitch"]) / (
        out["bat_atBats"] + out["bat_baseOnBalls"] + out["bat_hitByPitch"] + out["bat_sacFlies"]
    )
    out["team_slg"] = out["bat_totalBases"] / out["bat_atBats"]
    out["team_ops"] = out["team_obp"] + out["team_slg"]
    out["team_runs_per_game"] = out["bat_runs"] / n
    out["team_era"] = out["pit_earnedRuns"] * 27 / out["pit_outs"]
    out["team_whip"] = (out["pit_hits"] + out["pit_baseOnBalls"]) * 3 / out["pit_outs"]
    out["team_k9"] = out["pit_strikeOuts"] * 27 / out["pit_outs"]
    out["team_bb9"] = out["pit_baseOnBalls"] * 27 / out["pit_outs"]
    out["team_runs_allowed_per_game"] = out["pit_runs"] / n

    keep = [
        "team_id", "season", "game_pk", "n_games_before",
        "team_avg", "team_obp", "team_slg", "team_ops", "team_runs_per_game",
        "team_era", "team_whip", "team_k9", "team_bb9", "team_runs_allowed_per_game",
    ]
    return out[keep]


RECENT_FORM_WINDOWS = (5, 10)  # 최근 5/10경기 승률 - 15경기 롤링 스탯과 별개로 '모멘텀'을 잡기 위한 짧은 윈도우


def build_team_form_pointintime(season: int) -> pd.DataFrame:
    """팀별 최근 N경기 point-in-time 승률(모멘텀). team_avg 등 스탯 롤링과 달리 승/패 자체를 직접 본다."""
    gl = pd.read_parquet(os.path.join(RAW_DIR, f"team_gamelog_{season}.parquet"),
                          columns=["team_id", "season", "game_pk", "game_date", "game_number", "is_win"])
    gl["is_win"] = gl["is_win"].astype(int)

    out = gl[["team_id", "season", "game_pk"]].copy()
    for window in RECENT_FORM_WINDOWS:
        cum = _rolling_before(gl, ["team_id", "season"], ["game_date", "game_number"], ["is_win"], window)
        win_rate = cum["is_win"] / cum["n_games_before"].replace(0, np.nan)
        out[f"win_rate_{window}"] = win_rate.loc[out.index]

    return out


def build_pitcher_pointintime(season: int) -> pd.DataFrame:
    gl = pd.read_parquet(os.path.join(RAW_DIR, f"pitcher_gamelog_{season}.parquet"))
    gl = gl[gl["gamesStarted"].fillna(0).astype(float) > 0].copy()  # 구원 등판 라인 제외
    gl["pit_outs"] = gl["inningsPitched"].map(_ip_to_outs)
    raw_cols = PIT_SP_RAW + ["pit_outs"]
    for c in PIT_SP_RAW:
        gl[c] = pd.to_numeric(gl[c])

    cum = _rolling_before(gl, ["pitcher_id", "season"], ["game_date"], raw_cols, PITCHER_ROLLING_WINDOW)
    out = gl[["pitcher_id", "season", "game_pk"]].loc[cum.index].join(cum)

    out["sp_era"] = out["earnedRuns"] * 27 / out["pit_outs"]
    out["sp_whip"] = (out["hits"] + out["baseOnBalls"]) * 3 / out["pit_outs"]
    out["sp_k9"] = out["strikeOuts"] * 27 / out["pit_outs"]

    keep = ["pitcher_id", "season", "game_pk", "n_games_before", "sp_era", "sp_whip", "sp_k9"]
    return out[keep]


BATTER_ROLLING_WINDOW = 15  # 타자 개인: 최근 15경기(출장 기준)
LINEUP_BAT_FIELDS = [
    "atBats", "hits", "baseOnBalls", "hitByPitch", "sacFlies", "totalBases",
]


def build_batter_pointintime(season: int) -> pd.DataFrame | None:
    path = os.path.join(RAW_DIR, f"batter_gamelog_{season}.parquet")
    if not os.path.exists(path):
        logger.warning(f"{season} 시즌: batter_gamelog 없음, 라인업 피처 생략")
        return None

    gl = pd.read_parquet(path)
    for c in LINEUP_BAT_FIELDS:
        gl[c] = pd.to_numeric(gl[c])

    cum = _rolling_before(gl, ["batter_id", "season"], ["game_date"], LINEUP_BAT_FIELDS, BATTER_ROLLING_WINDOW)
    out = gl[["batter_id", "season", "game_pk"]].loc[cum.index].join(cum)

    out["batter_obp"] = (out["hits"] + out["baseOnBalls"] + out["hitByPitch"]) / (
        out["atBats"] + out["baseOnBalls"] + out["hitByPitch"] + out["sacFlies"]
    )
    out["batter_slg"] = out["totalBases"] / out["atBats"]

    keep = ["batter_id", "season", "game_pk", "n_games_before", "batter_obp", "batter_slg"]
    return out[keep]


def build_lineup_pointintime(season: int) -> pd.DataFrame | None:
    """그날 실제 선발 라인업 9명의 point-in-time OBP/SLG 평균 (팀-경기당 1행)."""
    lineup_path = os.path.join(RAW_DIR, f"game_lineups_{season}.parquet")
    batter_pit = build_batter_pointintime(season)
    if not os.path.exists(lineup_path) or batter_pit is None:
        logger.warning(f"{season} 시즌: game_lineups/batter_gamelog 없음, 라인업 피처 생략")
        return None

    lineups = pd.read_parquet(lineup_path)[["game_pk", "team_id", "batting_order"]]
    exploded = lineups.explode("batting_order").rename(columns={"batting_order": "batter_id"})
    exploded["batter_id"] = exploded["batter_id"].astype(int)

    merged = exploded.merge(
        batter_pit[["batter_id", "game_pk", "batter_obp", "batter_slg"]], on=["batter_id", "game_pk"], how="left"
    )
    agg = merged.groupby(["game_pk", "team_id"]).agg(
        lineup_obp=("batter_obp", "mean"), lineup_slg=("batter_slg", "mean")
    ).reset_index()
    agg["season"] = season
    return agg


def build_batter_xwoba_pointintime(season: int) -> pd.DataFrame | None:
    """타자별 point-in-time xwOBA(타석당 기대 wOBA, statcast_pa 기반). AVG/OBP류보다 타구질 자체를 보는 지표."""
    path = os.path.join(RAW_DIR, f"statcast_pa_{season}.parquet")
    if not os.path.exists(path):
        logger.warning(f"{season} 시즌: statcast_pa 없음, xwOBA 피처 생략")
        return None

    pa = pd.read_parquet(path, columns=["batter", "game_pk", "game_date", "xwoba"]).dropna(subset=["xwoba"])
    game_agg = pa.groupby(["batter", "game_pk", "game_date"], as_index=False).agg(
        xwoba_sum=("xwoba", "sum"), pa_count=("xwoba", "count")
    )
    game_agg = game_agg.rename(columns={"batter": "batter_id"})
    game_agg["season"] = season

    cum = _rolling_before(game_agg, ["batter_id", "season"], ["game_date"], ["xwoba_sum", "pa_count"], BATTER_ROLLING_WINDOW)
    out = game_agg[["batter_id", "season", "game_pk"]].loc[cum.index].join(cum)
    out["batter_xwoba"] = out["xwoba_sum"] / out["pa_count"].replace(0, np.nan)
    return out[["batter_id", "season", "game_pk", "batter_xwoba"]]


def build_lineup_xwoba_pointintime(season: int) -> pd.DataFrame | None:
    """그날 실제 선발 라인업 9명의 point-in-time 평균 xwOBA (팀-경기당 1행). build_lineup_pointintime와 동일 구조."""
    lineup_path = os.path.join(RAW_DIR, f"game_lineups_{season}.parquet")
    batter_xwoba = build_batter_xwoba_pointintime(season)
    if not os.path.exists(lineup_path) or batter_xwoba is None:
        logger.warning(f"{season} 시즌: game_lineups/statcast_pa 없음, 라인업 xwOBA 피처 생략")
        return None

    lineups = pd.read_parquet(lineup_path)[["game_pk", "team_id", "batting_order"]]
    exploded = lineups.explode("batting_order").rename(columns={"batting_order": "batter_id"})
    exploded["batter_id"] = exploded["batter_id"].astype(int)

    merged = exploded.merge(batter_xwoba[["batter_id", "game_pk", "batter_xwoba"]], on=["batter_id", "game_pk"], how="left")
    agg = merged.groupby(["game_pk", "team_id"]).agg(lineup_xwoba=("batter_xwoba", "mean")).reset_index()
    agg["season"] = season
    return agg


def build_sp_xwoba_pointintime(season: int) -> pd.DataFrame | None:
    """선발투수의 point-in-time 피안타 xwOBA(최근 5선발 롤링, statcast_pa 기반). sp_era 등의 대안/보완 지표."""
    statcast_path = os.path.join(RAW_DIR, f"statcast_pa_{season}.parquet")
    pitcher_gl_path = os.path.join(RAW_DIR, f"pitcher_gamelog_{season}.parquet")
    if not os.path.exists(statcast_path) or not os.path.exists(pitcher_gl_path):
        logger.warning(f"{season} 시즌: statcast_pa/pitcher_gamelog 없음, SP xwOBA 피처 생략")
        return None

    starts = pd.read_parquet(pitcher_gl_path, columns=["pitcher_id", "game_pk", "game_date", "gamesStarted"])
    starts = starts[starts["gamesStarted"].fillna(0).astype(float) > 0][["pitcher_id", "game_pk", "game_date"]]

    pa = pd.read_parquet(statcast_path, columns=["pitcher", "game_pk", "xwoba"]).dropna(subset=["xwoba"])
    pa_agg = pa.groupby(["pitcher", "game_pk"], as_index=False).agg(
        xwoba_against_sum=("xwoba", "sum"), bf_count=("xwoba", "count")
    ).rename(columns={"pitcher": "pitcher_id"})

    starts = starts.merge(pa_agg, on=["pitcher_id", "game_pk"], how="left")
    starts[["xwoba_against_sum", "bf_count"]] = starts[["xwoba_against_sum", "bf_count"]].fillna(0)
    starts["season"] = season

    cum = _rolling_before(starts, ["pitcher_id", "season"], ["game_date"], ["xwoba_against_sum", "bf_count"], PITCHER_ROLLING_WINDOW)
    out = starts[["pitcher_id", "season", "game_pk"]].loc[cum.index].join(cum)
    out["sp_xwoba_against"] = out["xwoba_against_sum"] / out["bf_count"].replace(0, np.nan)
    return out[["pitcher_id", "season", "game_pk", "sp_xwoba_against"]]


def build_sp_fb_rate_pointintime(season: int) -> pd.DataFrame | None:
    """선발투수의 point-in-time 뜬공성 타구 비율(최근 5선발 롤링, statcast_pa 기반).

    뜬공(fly_ball)+팝업(popup)을 그 등판에서 나온 전체 타구(뜬공+땅볼+라인드라이브+팝업)로 나눈 비율.
    build_sp_xwoba_pointintime과 동일 구조 - 삼진/볼넷은 bb_type이 NaN이라 분모에서 자연히 빠진다.
    """
    statcast_path = os.path.join(RAW_DIR, f"statcast_pa_{season}.parquet")
    pitcher_gl_path = os.path.join(RAW_DIR, f"pitcher_gamelog_{season}.parquet")
    if not os.path.exists(statcast_path) or not os.path.exists(pitcher_gl_path):
        logger.warning(f"{season} 시즌: statcast_pa/pitcher_gamelog 없음, SP 뜬공비율 피처 생략")
        return None

    starts = pd.read_parquet(pitcher_gl_path, columns=["pitcher_id", "game_pk", "game_date", "gamesStarted"])
    starts = starts[starts["gamesStarted"].fillna(0).astype(float) > 0][["pitcher_id", "game_pk", "game_date"]]

    pa = pd.read_parquet(statcast_path, columns=["pitcher", "game_pk", "bb_type"]).dropna(subset=["bb_type"])
    pa["is_fb"] = pa["bb_type"].isin(["fly_ball", "popup"]).astype(int)
    pa_agg = pa.groupby(["pitcher", "game_pk"], as_index=False).agg(
        fb_count=("is_fb", "sum"), batted_ball_count=("is_fb", "count")
    ).rename(columns={"pitcher": "pitcher_id"})

    starts = starts.merge(pa_agg, on=["pitcher_id", "game_pk"], how="left")
    starts[["fb_count", "batted_ball_count"]] = starts[["fb_count", "batted_ball_count"]].fillna(0)
    starts["season"] = season

    cum = _rolling_before(starts, ["pitcher_id", "season"], ["game_date"], ["fb_count", "batted_ball_count"], PITCHER_ROLLING_WINDOW)
    out = starts[["pitcher_id", "season", "game_pk"]].loc[cum.index].join(cum)
    out["sp_fb_rate"] = out["fb_count"] / out["batted_ball_count"].replace(0, np.nan)
    return out[["pitcher_id", "season", "game_pk", "sp_fb_rate"]]


BULLPEN_WINDOWS = (3, 7)


def build_bullpen_features(season: int) -> pd.DataFrame | None:
    """팀별 '이 경기 이전' 트레일링 N일 불펜(구원투수) 투구수. 당일 이전 날짜까지만 반영(point-in-time)."""
    usage_path = os.path.join(RAW_DIR, f"game_pitcher_usage_{season}.parquet")
    if not os.path.exists(usage_path):
        logger.warning(f"{season} 시즌: game_pitcher_usage 없음, 불펜 피로도 피처 생략")
        return None

    usage = pd.read_parquet(usage_path)
    sched = pd.read_parquet(os.path.join(RAW_DIR, f"schedule_{season}.parquet"), columns=["game_pk", "game_date"])
    usage = usage.merge(sched, on="game_pk", how="left")
    usage["pitches_thrown"] = pd.to_numeric(usage["pitches_thrown"], errors="coerce").fillna(0)

    relief = usage[usage["usage_order"] > 0]  # usage_order 0 = 선발
    daily = relief.groupby(["team_id", "game_date"])["pitches_thrown"].sum().reset_index()
    daily["game_date"] = pd.to_datetime(daily["game_date"])

    frames = []
    for team_id, g in daily.groupby("team_id"):
        g = g.set_index("game_date").sort_index()
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        s = g["pitches_thrown"].reindex(full_idx, fill_value=0)
        row = {"team_id": team_id, "game_date": full_idx}
        for w in BULLPEN_WINDOWS:
            # shift(1): 오늘 경기 자체의 불펜 사용은 제외하고, 그 전날까지의 트레일링 합만 반영
            row[f"bullpen_pitches_{w}d"] = s.rolling(w, min_periods=1).sum().shift(1).fillna(0).values
        frames.append(pd.DataFrame(row))

    result = pd.concat(frames, ignore_index=True)
    result["game_date"] = result["game_date"].dt.strftime("%Y-%m-%d")
    return result


def build_il_features(season: int) -> pd.DataFrame | None:
    """팀별 '이 경기 시작 시점' 부상자명단(IL) 인원수. 당일 이전 상태만 반영(point-in-time).

    transactions_{season}.parquet의 net_delta(placed=+1, activated/reinstated=-1,
    transferred=0)를 팀-effective_date별로 누적합해 일별 IL 인원수를 재구성한다.
    build_bullpen_features와 동일하게 shift(1)로 당일 이전(전날까지)의 상태만 반영해
    "오늘 경기 전 이미 IL에 있던 인원"만 피처에 들어가게 한다.
    """
    tx_path = os.path.join(RAW_DIR, f"transactions_{season}.parquet")
    if not os.path.exists(tx_path):
        logger.warning(f"{season} 시즌: transactions 없음, IL 피처 생략")
        return None

    sched = pd.read_parquet(os.path.join(RAW_DIR, f"schedule_{season}.parquet"), columns=["game_date"])
    season_last_date = pd.to_datetime(sched["game_date"]).max()

    tx = pd.read_parquet(tx_path)
    tx["effective_date"] = pd.to_datetime(tx["effective_date"])
    daily_delta = tx.groupby(["team_id", "effective_date"])["net_delta"].sum().reset_index()

    frames = []
    for team_id, g in daily_delta.groupby("team_id"):
        g = g.set_index("effective_date").sort_index()
        # 시즌 마지막 경기일까지 커버해야 함 - 팀의 마지막 IL 트랜잭션이 시즌 종료 전이면
        # 그 이후 날짜가 reindex 범위 밖에 남아 merge 시 NaN이 된다.
        end_date = max(g.index.max(), season_last_date)
        full_idx = pd.date_range(g.index.min(), end_date, freq="D")
        daily_net = g["net_delta"].reindex(full_idx, fill_value=0)
        cum_il = daily_net.cumsum().clip(lower=0)  # 데이터 결측으로 음수가 되는 경우 방지
        row = {
            "team_id": team_id,
            "game_date": full_idx,
            "players_on_il": cum_il.shift(1).fillna(0).values,  # 오늘 경기 이전(전날까지) 상태
        }
        frames.append(pd.DataFrame(row))

    result = pd.concat(frames, ignore_index=True)
    result["game_date"] = result["game_date"].dt.strftime("%Y-%m-%d")
    return result


def build_weather_features(season: int) -> pd.DataFrame | None:
    """경기 자체 속성(양 팀 공통)이라 홈/원정 구분 없이 game_pk 기준으로 붙인다."""
    path = os.path.join(RAW_DIR, f"game_weather_{season}.parquet")
    if not os.path.exists(path):
        logger.warning(f"{season} 시즌: game_weather 없음, 날씨 피처 생략")
        return None

    w = pd.read_parquet(path)
    w["is_dome"] = w["condition"].fillna("").str.contains("dome|roof closed", case=False, regex=True).astype(int)
    w["temp_f"] = pd.to_numeric(w["temp_f"], errors="coerce")
    w["wind_speed_mph"] = pd.to_numeric(w["wind_speed_mph"], errors="coerce")

    def _wind_sign(direction) -> int:
        if pd.isna(direction):
            return 0
        direction = str(direction)
        if "Out" in direction:
            return 1
        if "In" in direction:
            return -1
        return 0

    w["wind_out"] = w["wind_direction"].map(_wind_sign)
    return w[["game_pk", "temp_f", "wind_speed_mph", "wind_out", "is_dome"]]


def _canonical_venue(venue: str) -> object:
    """구장 리모델링/개명(Miller Park -> American Family Field 등)을 좌표로 묶어 동일 구장 취급."""
    return VENUE_COORDS.get(venue, venue)


def build_park_factor_features(season: int) -> pd.DataFrame:
    """구장별 득점 환경 지수. look-ahead 방지를 위해 '이번 시즌 이전' N개 완료 시즌만 사용한다."""
    prior_seasons = [s for s in range(season - PARK_FACTOR_LOOKBACK_SEASONS, season) if s >= START_SEASON]
    if not prior_seasons:
        prior_seasons = [season - 1]

    frames = []
    for s in prior_seasons:
        path = os.path.join(RAW_DIR, f"schedule_{s}.parquet")
        if not os.path.exists(path):
            continue
        hist = pd.read_parquet(path, columns=["venue", "home_score", "away_score"])
        hist["total_runs"] = hist["home_score"] + hist["away_score"]
        hist["canon_venue"] = hist["venue"].map(_canonical_venue)
        frames.append(hist[["canon_venue", "total_runs"]])

    if not frames:
        logger.warning(f"{season} 시즌: 파크팩터 계산용 과거 시즌 데이터 없음, 전부 리그 평균(1.0) 처리")
        sched = pd.read_parquet(
            os.path.join(RAW_DIR, f"schedule_{season}.parquet"), columns=["game_pk"]
        ).drop_duplicates(subset="game_pk")
        return pd.DataFrame({"game_pk": sched["game_pk"], "park_factor": 1.0})

    hist_all = pd.concat(frames, ignore_index=True)
    league_avg = hist_all["total_runs"].mean()
    venue_stats = hist_all.groupby("canon_venue")["total_runs"].agg(["mean", "count"]).reset_index()
    venue_stats["park_factor"] = venue_stats["mean"] / league_avg
    venue_stats.loc[venue_stats["count"] < PARK_FACTOR_MIN_GAMES, "park_factor"] = 1.0  # 표본 부족하면 중립값

    sched = pd.read_parquet(
        os.path.join(RAW_DIR, f"schedule_{season}.parquet"), columns=["game_pk", "venue"]
    ).drop_duplicates(subset="game_pk")
    sched["canon_venue"] = sched["venue"].map(_canonical_venue)
    sched = sched.merge(venue_stats[["canon_venue", "park_factor"]], on="canon_venue", how="left")
    sched["park_factor"] = sched["park_factor"].fillna(1.0)  # 과거 데이터 자체가 없던 신규/특별 구장
    return sched[["game_pk", "park_factor"]]


def _prefix_side(df: pd.DataFrame, id_col: str, side_id_col: str, prefix: str) -> pd.DataFrame:
    """id_col/game_pk는 그대로 두고 나머지 피처 컬럼에만 prefix를 붙인다 (병합 키용)."""
    out = df.drop(columns=["season"]).rename(columns={id_col: side_id_col})
    feature_cols = [c for c in out.columns if c not in (side_id_col, "game_pk")]
    return out.rename(columns={c: f"{prefix}{c}" for c in feature_cols})


def build_season_features(season: int) -> pd.DataFrame:
    logger.info(f"{season} 시즌: point-in-time 피처 생성 중...")

    # schedule/probable_pitchers 원본에 간혹 같은 game_pk가 중복 행으로 들어있어(일정변경 등)
    # merge 시 교차곱으로 뻥튀기되는 것을 방지하기 위해 game_pk 기준으로 dedupe한다.
    sched = pd.read_parquet(os.path.join(RAW_DIR, f"schedule_{season}.parquet")).drop_duplicates(subset="game_pk")
    prob = pd.read_parquet(os.path.join(RAW_DIR, f"probable_pitchers_{season}.parquet"))[
        ["game_pk", "home_pitcher_id", "away_pitcher_id"]
    ].drop_duplicates(subset="game_pk")
    sf = pd.read_parquet(os.path.join(PROCESSED_DIR, f"schedule_features_{season}.parquet"))[
        ["game_pk", "team_id", "days_since_last_game", "travel_km"]
    ]

    team_pit = build_team_pointintime(season)
    sp_pit = build_pitcher_pointintime(season)
    form_pit = build_team_form_pointintime(season)

    df = sched.merge(prob, on="game_pk", how="left")

    team_h = _prefix_side(team_pit, "team_id", "home_team_id", "home_")
    team_a = _prefix_side(team_pit, "team_id", "away_team_id", "away_")
    df = df.merge(team_h, on=["game_pk", "home_team_id"], how="left")
    df = df.merge(team_a, on=["game_pk", "away_team_id"], how="left")

    form_h = _prefix_side(form_pit, "team_id", "home_team_id", "home_")
    form_a = _prefix_side(form_pit, "team_id", "away_team_id", "away_")
    df = df.merge(form_h, on=["game_pk", "home_team_id"], how="left")
    df = df.merge(form_a, on=["game_pk", "away_team_id"], how="left")

    sp_h = _prefix_side(sp_pit, "pitcher_id", "home_pitcher_id", "home_sp_")
    sp_a = _prefix_side(sp_pit, "pitcher_id", "away_pitcher_id", "away_sp_")
    df = df.merge(sp_h, on=["game_pk", "home_pitcher_id"], how="left")
    df = df.merge(sp_a, on=["game_pk", "away_pitcher_id"], how="left")

    lineup_pit = build_lineup_pointintime(season)
    if lineup_pit is not None:
        lineup_h = _prefix_side(lineup_pit, "team_id", "home_team_id", "home_")
        lineup_a = _prefix_side(lineup_pit, "team_id", "away_team_id", "away_")
        df = df.merge(lineup_h, on=["game_pk", "home_team_id"], how="left")
        df = df.merge(lineup_a, on=["game_pk", "away_team_id"], how="left")

    lineup_xwoba = build_lineup_xwoba_pointintime(season)
    if lineup_xwoba is not None:
        lx_h = _prefix_side(lineup_xwoba, "team_id", "home_team_id", "home_")
        lx_a = _prefix_side(lineup_xwoba, "team_id", "away_team_id", "away_")
        df = df.merge(lx_h, on=["game_pk", "home_team_id"], how="left")
        df = df.merge(lx_a, on=["game_pk", "away_team_id"], how="left")

    sp_xwoba = build_sp_xwoba_pointintime(season)
    if sp_xwoba is not None:
        spx_h = _prefix_side(sp_xwoba, "pitcher_id", "home_pitcher_id", "home_sp_")
        spx_a = _prefix_side(sp_xwoba, "pitcher_id", "away_pitcher_id", "away_sp_")
        df = df.merge(spx_h, on=["game_pk", "home_pitcher_id"], how="left")
        df = df.merge(spx_a, on=["game_pk", "away_pitcher_id"], how="left")

    sp_fb_rate = build_sp_fb_rate_pointintime(season)
    if sp_fb_rate is not None:
        fb_h = _prefix_side(sp_fb_rate, "pitcher_id", "home_pitcher_id", "home_sp_")
        fb_a = _prefix_side(sp_fb_rate, "pitcher_id", "away_pitcher_id", "away_sp_")
        df = df.merge(fb_h, on=["game_pk", "home_pitcher_id"], how="left")
        df = df.merge(fb_a, on=["game_pk", "away_pitcher_id"], how="left")

    sf_h = sf.rename(columns={"team_id": "home_team_id", "days_since_last_game": "home_rest", "travel_km": "home_travel"})
    sf_a = sf.rename(columns={"team_id": "away_team_id", "days_since_last_game": "away_rest", "travel_km": "away_travel"})
    df = df.merge(sf_h, on=["game_pk", "home_team_id"], how="left")
    df = df.merge(sf_a, on=["game_pk", "away_team_id"], how="left")

    bullpen = build_bullpen_features(season)
    if bullpen is not None:
        bp_h = bullpen.rename(columns={"team_id": "home_team_id"}).rename(
            columns={f"bullpen_pitches_{w}d": f"home_bullpen_pitches_{w}d" for w in BULLPEN_WINDOWS}
        )
        bp_a = bullpen.rename(columns={"team_id": "away_team_id"}).rename(
            columns={f"bullpen_pitches_{w}d": f"away_bullpen_pitches_{w}d" for w in BULLPEN_WINDOWS}
        )
        df = df.merge(bp_h, on=["game_date", "home_team_id"], how="left")
        df = df.merge(bp_a, on=["game_date", "away_team_id"], how="left")

    il = build_il_features(season)
    if il is not None:
        il_h = il.rename(columns={"team_id": "home_team_id", "players_on_il": "home_players_on_il"})
        il_a = il.rename(columns={"team_id": "away_team_id", "players_on_il": "away_players_on_il"})
        df = df.merge(il_h, on=["game_date", "home_team_id"], how="left")
        df = df.merge(il_a, on=["game_date", "away_team_id"], how="left")

    weather = build_weather_features(season)
    if weather is not None:
        df = df.merge(weather, on="game_pk", how="left")

    park = build_park_factor_features(season)
    df = df.merge(park, on="game_pk", how="left")

    elo_path = os.path.join(PROCESSED_DIR, "elo_ratings.parquet")
    if os.path.exists(elo_path):
        elo = pd.read_parquet(elo_path)
        elo = elo[elo["season"] == season].drop(columns=["season"])
        df = df.merge(elo, on="game_pk", how="left")
    else:
        logger.warning(f"{season} 시즌: elo_ratings.parquet 없음, build_elo_ratings.py 먼저 실행 필요")

    logger.info(f"{season} 시즌: {len(df)}경기 피처 생성 완료")
    return df


def save_season(df: pd.DataFrame, season: int) -> str:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    path = os.path.join(PROCESSED_DIR, f"model_features_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="경기 시점 기준 모델 피처 생성")
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--seasons", type=int, nargs="+", default=None)
    args = parser.parse_args()

    if args.seasons:
        seasons = args.seasons
    elif args.season:
        seasons = [args.season]
    else:
        raise SystemExit("--season 또는 --seasons 중 하나는 지정해야 함")

    for season in seasons:
        df = build_season_features(season)
        save_season(df, season)


if __name__ == "__main__":
    main()
