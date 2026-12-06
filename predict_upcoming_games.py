"""
아직 시작하지 않은(또는 진행 중인) 경기의 홈팀 승리 확률을 예측한다.

build_pointintime_features.py/train_pointintime_model.py는 전부 "이미 끝난 경기"를
전제로 만들어져 있어(피처를 만들려면 gamelog에 그 경기 행이 있어야 함) 경기 전 예측에
바로 쓸 수 없다. 이 스크립트는 그 대신 "지금 이 순간 기준" 팀 Elo/선발투수 롤링스탯을
따로 재구성해서 예측한다:
  - Elo: elo_ratings.parquet에 저장된 각 팀의 "가장 최근 끝난 경기"의 경기 전(pre) 레이팅에
    그 경기의 실제 결과를 반영한 K-factor 업데이트를 한 번 더 적용해 "현재" 레이팅을 만든다
    (build_elo_ratings.py와 동일한 공식/상수 재사용).
  - 선발투수: pitcher_gamelog_{현재시즌}.parquet에서 예상 선발투수의 최근 5선발(있는 만큼)
    누적 스탯으로 ERA/WHIP/K9 계산 (build_pointintime_features.py의 SP 롤링과 동일 방식).
  - 휴식일: schedule_{현재시즌}.parquet에서 그 팀의 가장 최근 경기일과 예측 대상일의 차이.

사전 준비: fetch_upcoming_games.py가 쓰는 원본 데이터(schedule/pitcher_gamelog/elo_ratings)가
최신이어야 함. 즉 그날 아침 daily update(스케줄/게임로그 fetch) + build_elo_ratings.py가
먼저 돌아 있어야 한다.

사용법:
    python predict_upcoming_games.py                  # 오늘(미국 동부시간) 경기 예측
    python predict_upcoming_games.py --date 2026-07-14
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_elo_ratings import HOME_FIELD_ADVANTAGE, K_FACTOR, INITIAL_RATING, _expected_home_win_prob
from build_pointintime_features import _ip_to_outs, PITCHER_ROLLING_WINDOW, PIT_SP_RAW
from config import RAW_DIR, PROCESSED_DIR, START_SEASON, END_SEASON
from fetch_upcoming_games import fetch_games_for_date, today_us_eastern
from utils import logger

LEAN_FEATURES = ["diff_elo", "diff_sp_era", "diff_sp_whip", "diff_sp_k9", "diff_rest"]


def current_team_ratings(season: int, exclude_date: str | None = None) -> dict[int, float]:
    """각 팀의 '가장 최근 끝난 경기' 이후 Elo 레이팅(현재 시점)을 반환한다.

    exclude_date를 주면 그 날짜 경기는 레이팅 갱신에서 제외한다 - 예측 대상일 자체가
    이미 끝난 날짜(검증 목적)일 때 그 경기 결과가 자기 자신의 '현재' 레이팅에 반영되는
    circular 문제를 막기 위함.
    """
    elo_path = os.path.join(PROCESSED_DIR, "elo_ratings.parquet")
    sched_path = os.path.join(RAW_DIR, f"schedule_{season}.parquet")
    if not os.path.exists(elo_path) or not os.path.exists(sched_path):
        return {}

    elo = pd.read_parquet(elo_path)
    elo = elo[elo["season"] == season]
    sched = pd.read_parquet(sched_path).drop_duplicates(subset="game_pk")
    if exclude_date is not None:
        sched = sched[sched["game_date"] != exclude_date]
    if elo.empty or sched.empty:
        return {}

    merged = sched.merge(elo, on="game_pk", how="inner").sort_values(["game_date", "game_pk"])

    ratings: dict[int, float] = {}
    for row in merged.itertuples():
        expected = _expected_home_win_prob(row.home_elo_pre, row.away_elo_pre)
        actual = 1.0 if row.home_win else 0.0
        delta = K_FACTOR * (actual - expected)
        ratings[row.home_team_id] = row.home_elo_pre + delta
        ratings[row.away_team_id] = row.away_elo_pre - delta
    return ratings


def current_sp_stats(season: int, pitcher_id: int, target_date: str) -> dict[str, float]:
    """예상 선발투수의 최근(최대 PITCHER_ROLLING_WINDOW개) 선발 등판 누적으로 ERA/WHIP/K9 계산.

    target_date 당일(또는 이후) 등판 기록은 제외한다 - 검증 목적으로 이미 끝난 날짜를
    넣었을 때 그 경기 자신의 결과가 '현재' 스탯에 섞여 들어가는 걸 막기 위함.
    """
    path = os.path.join(RAW_DIR, f"pitcher_gamelog_{season}.parquet")
    if not os.path.exists(path) or pd.isna(pitcher_id):
        return {"sp_era": np.nan, "sp_whip": np.nan, "sp_k9": np.nan}

    gl = pd.read_parquet(path)
    gl = gl[
        (gl["pitcher_id"] == pitcher_id)
        & (gl["gamesStarted"].fillna(0).astype(float) > 0)
        & (gl["game_date"] < target_date)
    ]
    if gl.empty:
        return {"sp_era": np.nan, "sp_whip": np.nan, "sp_k9": np.nan}

    gl = gl.sort_values("game_date").tail(PITCHER_ROLLING_WINDOW)
    outs = gl["inningsPitched"].map(_ip_to_outs).sum()
    if outs == 0:
        return {"sp_era": np.nan, "sp_whip": np.nan, "sp_k9": np.nan}

    for c in PIT_SP_RAW:
        gl[c] = pd.to_numeric(gl[c])
    return {
        "sp_era": gl["earnedRuns"].sum() * 27 / outs,
        "sp_whip": (gl["hits"].sum() + gl["baseOnBalls"].sum()) * 3 / outs,
        "sp_k9": gl["strikeOuts"].sum() * 27 / outs,
    }


def current_rest_days(season: int, team_id: int, target_date: str) -> float:
    path = os.path.join(RAW_DIR, f"schedule_{season}.parquet")
    if not os.path.exists(path):
        return np.nan
    sched = pd.read_parquet(path, columns=["game_date", "home_team_id", "away_team_id"])
    sched = sched[sched["game_date"] < target_date]
    team_games = sched[(sched["home_team_id"] == team_id) | (sched["away_team_id"] == team_id)]
    if team_games.empty:
        return np.nan
    last_date = pd.to_datetime(team_games["game_date"]).max()
    return float((pd.to_datetime(target_date) - last_date).days)


def build_features_for_slate(games: pd.DataFrame, season: int, target_date: str) -> pd.DataFrame:
    ratings = current_team_ratings(season, exclude_date=target_date)
    rows = []
    for g in games.itertuples():
        home_elo = ratings.get(g.home_team_id, INITIAL_RATING)
        away_elo = ratings.get(g.away_team_id, INITIAL_RATING)
        home_sp = current_sp_stats(season, g.home_pitcher_id, target_date)
        away_sp = current_sp_stats(season, g.away_pitcher_id, target_date)
        home_rest = current_rest_days(season, g.home_team_id, target_date)
        away_rest = current_rest_days(season, g.away_team_id, target_date)

        rows.append({
            "diff_elo": home_elo - away_elo,
            "diff_sp_era": home_sp["sp_era"] - away_sp["sp_era"],
            "diff_sp_whip": home_sp["sp_whip"] - away_sp["sp_whip"],
            "diff_sp_k9": home_sp["sp_k9"] - away_sp["sp_k9"],
            "diff_rest": home_rest - away_rest,
        })
    return pd.DataFrame(rows)


def build_lean_diff_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["diff_elo"] = df["home_elo_pre"] - df["away_elo_pre"]
    out["diff_sp_era"] = df["home_sp_sp_era"] - df["away_sp_sp_era"]
    out["diff_sp_whip"] = df["home_sp_sp_whip"] - df["away_sp_sp_whip"]
    out["diff_sp_k9"] = df["home_sp_sp_k9"] - df["away_sp_sp_k9"]
    out["diff_rest"] = df["home_rest"] - df["away_rest"]
    out["home_win"] = df["home_win"].astype(int)
    # ERA/WHIP은 등판 이닝이 0인 극단 케이스에서 inf가 나올 수 있음 -> 결측과 동일하게 취급
    feature_cols = [c for c in out.columns if c != "home_win"]
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
    return out


def train_lean_model(exclude_date: str | None = None) -> tuple[object, pd.Series]:
    """2021~2025 + 현재 시즌(config.END_SEASON) 완료 경기 전체로 lean 모델을 학습한다.

    exclude_date를 주면 그 날짜 경기는 학습에서 뺀다 - 예측 대상일이 이미 끝난 날짜일 때
    (검증 목적으로 과거 날짜를 넣는 경우) 그 경기 자신이 학습 데이터에 들어가 leakage가
    생기는 걸 막기 위함. 진짜 미래 경기를 예측할 땐 애초에 model_features에 없는 경기라
    영향 없음.
    """
    frames = []
    for season in range(START_SEASON, END_SEASON + 1):
        path = os.path.join(PROCESSED_DIR, f"model_features_{season}.parquet")
        if not os.path.exists(path):
            continue
        season_df = pd.read_parquet(path)
        if exclude_date is not None:
            season_df = season_df[season_df["game_date"] != exclude_date]
        frames.append(build_lean_diff_features(season_df))
    train_df = pd.concat(frames, ignore_index=True)

    fill_values = train_df[LEAN_FEATURES].mean()
    X = train_df[LEAN_FEATURES].fillna(fill_values)
    y = train_df["home_win"]

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X, y)
    logger.info(f"lean 모델 학습 완료 ({len(train_df)}경기)")
    return model, fill_values


def predict(date: str | None = None) -> pd.DataFrame:
    target_date = date or today_us_eastern()
    season = int(target_date[:4])

    games = fetch_games_for_date(target_date)
    if games.empty:
        return games

    model, fill_values = train_lean_model(exclude_date=target_date)
    X = build_features_for_slate(games, season, target_date)
    X_filled = X.fillna(fill_values)
    proba = model.predict_proba(X_filled)[:, 1]

    result = games[["game_pk", "game_date", "status", "away_team_name", "home_team_name",
                     "away_pitcher_name", "home_pitcher_name"]].copy()
    result["home_win_prob"] = proba
    result["predicted"] = np.where(proba > 0.5, "home", "away")
    return result.sort_values("home_win_prob", ascending=False)


def main():
    # Windows 콘솔(cp949)에서 억양 있는 선수명(José 등) 출력 시 깨지는 것 방지
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="아직 시작하지 않은 경기의 홈팀 승리확률 예측")
    parser.add_argument("--date", type=str, default=None, help="YYYY-MM-DD, 기본값은 오늘(미국 동부시간)")
    args = parser.parse_args()

    result = predict(args.date)
    if result.empty:
        print("예측할 경기가 없습니다.")
        return
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
