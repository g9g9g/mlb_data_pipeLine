"""빠른 베이스라인 승부예측 모델.

시즌 최종 누적치(team_stats/pitcher_stats/schedule_features)를 그대로 피처로 써서
look-ahead가 있는 상태로 모델 구조/성능 감만 잡아보는 스크립트.
정식 버전은 PROGRESS.md 7번(경기 시점 기준 롤링 피처) 완료 후 다시 학습해야 함.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAW = "data/raw"
PROCESSED = "data/processed"

TEAM_FEATURES = [
    "bat_avg", "bat_obp", "bat_slg", "bat_ops", "bat_babip",
    "pit_era", "pit_whip", "pit_strikeoutsPer9Inn", "pit_walksPer9Inn",
    "pit_hitsPer9Inn", "pit_runsScoredPer9", "pit_homeRunsPer9", "pit_winPercentage",
]


def load_season(season: int) -> pd.DataFrame:
    sched = pd.read_parquet(f"{RAW}/schedule_{season}.parquet")
    team = pd.read_parquet(f"{RAW}/team_stats_{season}.parquet")
    prob = pd.read_parquet(f"{RAW}/probable_pitchers_{season}.parquet")[
        ["game_pk", "home_pitcher_id", "away_pitcher_id"]
    ]
    pstats = pd.read_parquet(f"{RAW}/pitcher_stats_{season}.parquet")[["pitcher_id", "era", "whip"]]
    sf = pd.read_parquet(f"{PROCESSED}/schedule_features_{season}.parquet")[
        ["game_pk", "team_id", "days_since_last_game", "travel_km"]
    ]

    df = sched.merge(prob, on="game_pk", how="left")

    team_h = team[["team_id"] + TEAM_FEATURES].add_prefix("home_")
    team_a = team[["team_id"] + TEAM_FEATURES].add_prefix("away_")
    df = df.merge(team_h, on="home_team_id", how="left")
    df = df.merge(team_a, on="away_team_id", how="left")

    pstats_h = pstats.rename(columns={"pitcher_id": "home_pitcher_id", "era": "home_sp_era", "whip": "home_sp_whip"})
    pstats_a = pstats.rename(columns={"pitcher_id": "away_pitcher_id", "era": "away_sp_era", "whip": "away_sp_whip"})
    df = df.merge(pstats_h, on="home_pitcher_id", how="left")
    df = df.merge(pstats_a, on="away_pitcher_id", how="left")

    # MLB Stats API가 비율 스탯(avg/era/whip 등)을 문자열로 내려주므로 숫자로 변환
    numeric_str_cols = (
        [f"home_{f}" for f in TEAM_FEATURES] + [f"away_{f}" for f in TEAM_FEATURES]
        + ["home_sp_era", "home_sp_whip", "away_sp_era", "away_sp_whip"]
    )
    for col in numeric_str_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    sf_h = sf.rename(columns={"team_id": "home_team_id", "days_since_last_game": "home_rest", "travel_km": "home_travel"})
    sf_a = sf.rename(columns={"team_id": "away_team_id", "days_since_last_game": "away_rest", "travel_km": "away_travel"})
    df = df.merge(sf_h, on=["game_pk", "home_team_id"], how="left")
    df = df.merge(sf_a, on=["game_pk", "away_team_id"], how="left")

    return df


def build_diff_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for feat in TEAM_FEATURES:
        out[f"diff_{feat}"] = df[f"home_{feat}"] - df[f"away_{feat}"]
    out["diff_sp_era"] = df["home_sp_era"] - df["away_sp_era"]
    out["diff_sp_whip"] = df["home_sp_whip"] - df["away_sp_whip"]
    out["diff_rest"] = df["home_rest"] - df["away_rest"]
    out["diff_travel"] = df["home_travel"] - df["away_travel"]
    out["home_win"] = df["home_win"].astype(int)
    out["season"] = df["season"]
    return out


def main():
    train_seasons = range(2015, 2024)  # 2015~2023
    test_season = 2024
    holdout_season = 2025

    train_df = pd.concat([build_diff_features(load_season(s)) for s in train_seasons], ignore_index=True)
    test_df = build_diff_features(load_season(test_season))
    holdout_df = build_diff_features(load_season(holdout_season))

    feature_cols = [c for c in train_df.columns if c not in ("home_win", "season")]

    # 결측치는 train 평균으로 채움 (선발투수 매칭 실패, 시즌 첫 경기 휴식일 등)
    fill_values = train_df[feature_cols].mean()

    def prep(df):
        X = df[feature_cols].fillna(fill_values)
        y = df["home_win"]
        return X, y

    X_train, y_train = prep(train_df)
    X_test, y_test = prep(test_df)
    X_holdout, y_holdout = prep(holdout_df)

    print(f"train: {len(X_train)}건 ({min(train_seasons)}~{max(train_seasons)}), "
          f"test: {len(X_test)}건 ({test_season}), holdout: {len(X_holdout)}건 ({holdout_season})")
    print(f"home_win 비율 - train: {y_train.mean():.3f}, test: {y_test.mean():.3f}, holdout: {y_holdout.mean():.3f}")
    print()

    # 베이스라인: 항상 홈팀 승리로 예측 / train 홈승률을 상수 확률로 사용
    home_rate = y_train.mean()
    for name, y_true in (("test", y_test), ("holdout", y_holdout)):
        const_pred = np.full(len(y_true), home_rate)
        acc = accuracy_score(y_true, const_pred > 0.5)
        ll = log_loss(y_true, const_pred, labels=[0, 1])
        print(f"[baseline: 항상 홈팀 승리] {name} accuracy={acc:.4f} logloss={ll:.4f}")
    print()

    models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=0),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        for split_name, X_split, y_split in (("test", X_test, y_test), ("holdout", X_holdout, y_holdout)):
            proba = model.predict_proba(X_split)[:, 1]
            acc = accuracy_score(y_split, proba > 0.5)
            ll = log_loss(y_split, proba, labels=[0, 1])
            auc = roc_auc_score(y_split, proba)
            print(f"[{name}] {split_name} accuracy={acc:.4f} logloss={ll:.4f} auc={auc:.4f}")
        print()

    # LogisticRegression 계수로 피처 영향 방향 확인
    lr = models["LogisticRegression"].named_steps["logisticregression"]
    coefs = pd.Series(lr.coef_[0], index=feature_cols).sort_values(key=abs, ascending=False)
    print("LogisticRegression 피처 계수 (절대값 큰 순):")
    print(coefs.to_string())


if __name__ == "__main__":
    main()
