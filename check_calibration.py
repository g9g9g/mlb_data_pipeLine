"""
lean 모델(Elo+SP ERA/WHIP/K9+휴식일)의 예측확률 캘리브레이션을 점검한다.

train_pointintime_model.py와 동일하게 2021~2023 시즌으로만 학습해 look-ahead를 막고,
2024(test)/2025(holdout)/2026(진행 중, out-of-sample) 세 시즌 전체를 평가 대상으로 삼는다.
"모델이 60%대로 예측한 경기들이 실제로 60% 근처로 이기는지" 같은 구간별 대조를 위해
예측확률과 실제 결과를 game_pk 단위로 저장한다.

결과: data/processed/calibration_eval.parquet
    (season, game_pk, game_date, home_team_name, away_team_name, split, home_win_prob, home_win)

사용법:
    python check_calibration.py            # 데이터 생성/저장 + 구간별 캘리브레이션 출력
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import PROCESSED_DIR
from train_pointintime_model import load_season, FEATURE_SETS

LEAN_COLS = FEATURE_SETS["lean (Elo+SP+rest)"]
TRAIN_SEASONS = [2021, 2022, 2023]
EVAL_SEASONS = [2024, 2025, 2026]  # 2026은 시즌 진행 중이라 그때까지 끝난 경기만 포함됨


def build_lean_diff(df: pd.DataFrame) -> pd.DataFrame:
    """lean 5개 피처만 계산. 2026처럼 라인업/xwOBA 등 일부 원본 컬럼이 없는 시즌도 안전하게 처리."""
    out = pd.DataFrame(index=df.index)
    out["diff_elo"] = df["home_elo_pre"] - df["away_elo_pre"]
    out["diff_sp_era"] = df["home_sp_sp_era"] - df["away_sp_sp_era"]
    out["diff_sp_whip"] = df["home_sp_sp_whip"] - df["away_sp_sp_whip"]
    out["diff_sp_k9"] = df["home_sp_sp_k9"] - df["away_sp_sp_k9"]
    out["diff_rest"] = df["home_rest"] - df["away_rest"]
    out["home_win"] = df["home_win"].astype(int)
    return out


def build_eval_dataset() -> pd.DataFrame:
    train_df = pd.concat([build_lean_diff(load_season(s)) for s in TRAIN_SEASONS], ignore_index=True)
    fill_values = train_df[LEAN_COLS].mean()

    X_train = train_df[LEAN_COLS].fillna(fill_values)
    y_train = train_df["home_win"]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)

    rows = []
    for season in EVAL_SEASONS:
        raw = load_season(season)
        diff = build_lean_diff(raw)
        X = diff[LEAN_COLS].fillna(fill_values)
        proba = model.predict_proba(X)[:, 1]

        split = "test(2024)" if season == 2024 else "holdout(2025)" if season == 2025 else "2026(진행중)"
        out = raw[["season", "game_pk", "game_date", "home_team_name", "away_team_name"]].copy()
        out["split"] = split
        out["home_win_prob"] = proba
        out["home_win"] = diff["home_win"].values
        rows.append(out)

    return pd.concat(rows, ignore_index=True)


def print_calibration_bins(df: pd.DataFrame, bin_width: float = 0.1):
    bins = np.arange(0.0, 1.0 + bin_width, bin_width)
    df = df.copy()
    df["bin"] = pd.cut(df["home_win_prob"], bins, include_lowest=True)

    grouped = df.groupby("bin", observed=True).agg(
        n=("home_win", "size"),
        predicted_avg=("home_win_prob", "mean"),
        actual_win_rate=("home_win", "mean"),
    )
    grouped["diff"] = grouped["actual_win_rate"] - grouped["predicted_avg"]
    print(grouped.to_string(float_format=lambda x: f"{x:.4f}"))

    # Brier score / ECE
    brier = ((df["home_win_prob"] - df["home_win"]) ** 2).mean()
    ece = (grouped["n"] * (grouped["predicted_avg"] - grouped["actual_win_rate"]).abs()).sum() / grouped["n"].sum()
    print(f"\nBrier score: {brier:.4f} (0에 가까울수록 좋음, 상수예측 0.25 기준)")
    print(f"ECE(기대 캘리브레이션 오차): {ece:.4f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    df = build_eval_dataset()

    out_path = f"{PROCESSED_DIR}/calibration_eval.parquet"
    df.to_parquet(out_path, index=False)
    print(f"저장 완료: {out_path} ({len(df)}경기)\n")

    for split in df["split"].unique():
        sub = df[df["split"] == split]
        print(f"=== {split}: {len(sub)}경기 ===")
        print_calibration_bins(sub)
        print()

    print("=== 전체(2024~2026) ===")
    print_calibration_bins(df)


if __name__ == "__main__":
    main()
