"""
경기 시점 기준(look-ahead 없는) 피처로 승부예측 모델을 학습한다.

train_baseline_model.py(시즌 최종 누적치, look-ahead 있음)와 비교용.
build_pointintime_features.py로 만든 data/processed/model_features_{season}.parquet 사용.

학습: 2021~2023 / 테스트: 2024 / 홀드아웃: 2025
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED = "data/processed"

TEAM_FEATURES = [
    "team_avg", "team_obp", "team_slg", "team_ops", "team_runs_per_game",
    "team_era", "team_whip", "team_k9", "team_bb9", "team_runs_allowed_per_game",
]


def load_season(season: int) -> pd.DataFrame:
    return pd.read_parquet(f"{PROCESSED}/model_features_{season}.parquet")


def build_diff_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for feat in TEAM_FEATURES:
        out[f"diff_{feat}"] = df[f"home_{feat}"] - df[f"away_{feat}"]
    out["diff_sp_era"] = df["home_sp_sp_era"] - df["away_sp_sp_era"]
    out["diff_sp_whip"] = df["home_sp_sp_whip"] - df["away_sp_sp_whip"]
    out["diff_sp_k9"] = df["home_sp_sp_k9"] - df["away_sp_sp_k9"]
    out["diff_rest"] = df["home_rest"] - df["away_rest"]
    out["diff_travel"] = df["home_travel"] - df["away_travel"]
    out["diff_n_games_before"] = df["home_n_games_before"] - df["away_n_games_before"]
    out["diff_bullpen_pitches_3d"] = df["home_bullpen_pitches_3d"] - df["away_bullpen_pitches_3d"]
    out["diff_bullpen_pitches_7d"] = df["home_bullpen_pitches_7d"] - df["away_bullpen_pitches_7d"]
    # 날씨는 양 팀 공통이라 diff가 아니라 경기 자체 속성으로 그대로 사용
    out["temp_f"] = df["temp_f"]
    out["wind_speed_mph"] = df["wind_speed_mph"]
    out["wind_out"] = df["wind_out"]
    out["is_dome"] = df["is_dome"]
    out["park_factor"] = df["park_factor"]
    out["diff_elo"] = df["home_elo_pre"] - df["away_elo_pre"]
    out["diff_lineup_obp"] = df["home_lineup_obp"] - df["away_lineup_obp"]
    out["diff_lineup_slg"] = df["home_lineup_slg"] - df["away_lineup_slg"]
    out["diff_players_on_il"] = df["home_players_on_il"] - df["away_players_on_il"]
    out["diff_win_rate_5"] = df["home_win_rate_5"] - df["away_win_rate_5"]
    out["diff_win_rate_10"] = df["home_win_rate_10"] - df["away_win_rate_10"]
    # 2015~2020은 statcast_pa 미백필로 xwOBA/뜬공비율 컬럼 자체가 없음 -> 없으면 NaN 컬럼으로 채움
    out["diff_lineup_xwoba"] = df["home_lineup_xwoba"] - df["away_lineup_xwoba"] if "home_lineup_xwoba" in df else np.nan
    out["diff_sp_xwoba_against"] = df["home_sp_sp_xwoba_against"] - df["away_sp_sp_xwoba_against"] if "home_sp_sp_xwoba_against" in df else np.nan
    out["diff_sp_fb_rate"] = df["home_sp_sp_fb_rate"] - df["away_sp_sp_fb_rate"] if "home_sp_sp_fb_rate" in df else np.nan
    out["home_win"] = df["home_win"].astype(int)
    out["season"] = df["season"]
    # ERA/WHIP은 등판 이닝이 0인 극단 케이스에서 inf가 나올 수 있음(예: 0이닝에 실점) -> 결측과 동일하게 취급
    feature_cols = [c for c in out.columns if c not in ("home_win", "season")]
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
    return out


# 실험 결과: Elo + 선발투수 롤링 스탯 + 휴식일만 남긴 "lean"이 팀 타/투 롤링·불펜·날씨·파크팩터를
# 다 넣은 "full"보다 test/holdout 양쪽에서 더 나았음 (노이즈 피처가 신호를 희석시킴). lean을 기본으로 씀.
FEATURE_SETS = {
    "lean (Elo+SP+rest)": ["diff_elo", "diff_sp_era", "diff_sp_whip", "diff_sp_k9", "diff_rest"],
    "lean+lineup (오늘 실제 라인업 포함)": [
        "diff_elo", "diff_sp_era", "diff_sp_whip", "diff_sp_k9", "diff_rest",
        "diff_lineup_obp", "diff_lineup_slg",
    ],
    "lean+IL (부상자명단 인원차 포함)": [
        "diff_elo", "diff_sp_era", "diff_sp_whip", "diff_sp_k9", "diff_rest",
        "diff_players_on_il",
    ],
    "lean+form (최근 5/10경기 승률 포함)": [
        "diff_elo", "diff_sp_era", "diff_sp_whip", "diff_sp_k9", "diff_rest",
        "diff_win_rate_5", "diff_win_rate_10",
    ],
    "lean, SP를 ERA/WHIP/K9 대신 xwOBA로 대체": [
        "diff_elo", "diff_sp_xwoba_against", "diff_rest",
    ],
    "lean+SP xwOBA (ERA/WHIP/K9에 추가)": [
        "diff_elo", "diff_sp_era", "diff_sp_whip", "diff_sp_k9", "diff_rest",
        "diff_sp_xwoba_against",
    ],
    "lean+lineup+lineup xwOBA": [
        "diff_elo", "diff_sp_era", "diff_sp_whip", "diff_sp_k9", "diff_rest",
        "diff_lineup_obp", "diff_lineup_slg", "diff_lineup_xwoba",
    ],
    "lean+SP fb_rate (뜬공비율, ERA/WHIP/K9에 추가)": [
        "diff_elo", "diff_sp_era", "diff_sp_whip", "diff_sp_k9", "diff_rest",
        "diff_sp_fb_rate",
    ],
    "full (전체 피처)": None,  # None이면 home_win/season 제외 전체 컬럼 사용
}


def run_feature_set(name: str, feature_cols: list[str] | None, train_df, test_df, holdout_df):
    if feature_cols is None:
        feature_cols = [c for c in train_df.columns if c not in ("home_win", "season")]
    fill_values = train_df[feature_cols].mean()

    def prep(df):
        return df[feature_cols].fillna(fill_values), df["home_win"]

    X_train, y_train = prep(train_df)
    X_test, y_test = prep(test_df)
    X_holdout, y_holdout = prep(holdout_df)

    print(f"=== {name} ({len(feature_cols)}개 피처) ===")
    models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=0),
    }
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        for split_name, X_split, y_split in (("test", X_test, y_test), ("holdout", X_holdout, y_holdout)):
            proba = model.predict_proba(X_split)[:, 1]
            acc = accuracy_score(y_split, proba > 0.5)
            ll = log_loss(y_split, proba, labels=[0, 1])
            auc = roc_auc_score(y_split, proba)
            print(f"[{model_name}] {split_name} accuracy={acc:.4f} logloss={ll:.4f} auc={auc:.4f}")

    lr = models["LogisticRegression"].named_steps["logisticregression"]
    coefs = pd.Series(lr.coef_[0], index=feature_cols).sort_values(key=abs, ascending=False)
    print(f"\nLogisticRegression 피처 계수 (절대값 큰 순):\n{coefs.to_string()}\n")


def compare_training_windows():
    """2015~2020 백필 완료 후, 학습 시즌 범위를 넓히면 holdout AUC가 개선되는지 확인.

    lean(Elo+SP+rest) 피처셋으로만 비교 (xwOBA/뜬공비율은 2015~2020에 없어서 애초에 lean 밖 실험).
    """
    test_season = 2024
    holdout_season = 2025
    lean_cols = FEATURE_SETS["lean (Elo+SP+rest)"]

    windows = {
        "baseline 2021-2023 (기존)": [2021, 2022, 2023],
        "2015-2023 (9개 시즌 전체)": list(range(2015, 2024)),
        "2015-2023, 2020 제외 (단축시즌 제외)": [s for s in range(2015, 2024) if s != 2020],
        "2015-2019 (피치클락 이전만)": list(range(2015, 2020)),
    }

    test_df = build_diff_features(load_season(test_season))
    holdout_df = build_diff_features(load_season(holdout_season))

    print("\n===== 학습 시즌 범위 비교 (lean 피처셋, LogisticRegression) =====")
    for name, seasons in windows.items():
        train_df = pd.concat([build_diff_features(load_season(s)) for s in seasons], ignore_index=True)
        fill_values = train_df[lean_cols].mean()
        X_train = train_df[lean_cols].fillna(fill_values)
        y_train = train_df["home_win"]

        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(X_train, y_train)

        results = []
        for split_name, df in (("test", test_df), ("holdout", holdout_df)):
            X = df[lean_cols].fillna(fill_values)
            proba = model.predict_proba(X)[:, 1]
            auc = roc_auc_score(df["home_win"], proba)
            results.append(f"{split_name} auc={auc:.4f}")
        print(f"[{name}] train {len(train_df)}건 ({seasons[0]}~{seasons[-1]}, {len(seasons)}개 시즌) -> {', '.join(results)}")


def main():
    train_seasons = [2021, 2022, 2023]
    test_season = 2024
    holdout_season = 2025

    train_df = pd.concat([build_diff_features(load_season(s)) for s in train_seasons], ignore_index=True)
    test_df = build_diff_features(load_season(test_season))
    holdout_df = build_diff_features(load_season(holdout_season))

    print(f"train: {len(train_df)}건 ({train_seasons[0]}~{train_seasons[-1]}), "
          f"test: {len(test_df)}건 ({test_season}), holdout: {len(holdout_df)}건 ({holdout_season})")
    print(f"home_win 비율 - train: {train_df['home_win'].mean():.3f}, "
          f"test: {test_df['home_win'].mean():.3f}, holdout: {holdout_df['home_win'].mean():.3f}\n")

    home_rate = train_df["home_win"].mean()
    for name, df in (("test", test_df), ("holdout", holdout_df)):
        const_pred = np.full(len(df), home_rate)
        acc = accuracy_score(df["home_win"], const_pred > 0.5)
        ll = log_loss(df["home_win"], const_pred, labels=[0, 1])
        print(f"[baseline: 항상 홈팀 승리] {name} accuracy={acc:.4f} logloss={ll:.4f}")
    print()

    for name, cols in FEATURE_SETS.items():
        run_feature_set(name, cols, train_df, test_df, holdout_df)

    compare_training_windows()


if __name__ == "__main__":
    main()
