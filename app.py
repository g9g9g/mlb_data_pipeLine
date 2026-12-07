"""MLB 승패 예측 대시보드 (로컬 Streamlit 앱)

실행:
    streamlit run app.py

data/processed, data/raw의 parquet 파일을 읽어서 보여주기만 한다(쓰기 없음).
파이프라인이 파일을 갱신하면 최대 1분 안에 화면에 반영된다.
"""
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from config import PROCESSED_DIR, RAW_DIR
from build_elo_ratings import HOME_FIELD_ADVANTAGE, K_FACTOR

st.set_page_config(page_title="MLB 승패 예측", page_icon="⚾", layout="wide")

CACHE_TTL = 60  # 초


# ---------------------------------------------------------------- 데이터 로드
@st.cache_data(ttl=CACHE_TTL)
def load_predictions() -> pd.DataFrame:
    path = os.path.join(PROCESSED_DIR, "predictions_log.parquet")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["예측팀"] = np.where(df["predicted"] == "home", df["home_team_name"], df["away_team_name"])
    df["예측팀 승률"] = np.where(df["predicted"] == "home", df["home_win_prob"], 1 - df["home_win_prob"])
    df["resolved"] = df["correct"].notna()
    return df


@st.cache_data(ttl=CACHE_TTL)
def load_calibration() -> pd.DataFrame:
    path = os.path.join(PROCESSED_DIR, "calibration_eval.parquet")
    return pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()


@st.cache_data(ttl=CACHE_TTL)
def load_elo() -> pd.DataFrame:
    """경기별 Elo(경기 전)를 팀 단위 시계열로 풀어서 반환."""
    path = os.path.join(PROCESSED_DIR, "elo_ratings.parquet")
    if not os.path.exists(path):
        return pd.DataFrame()
    elo = pd.read_parquet(path)

    scheds = []
    for season in sorted(elo["season"].unique()):
        p = os.path.join(RAW_DIR, f"schedule_{season}.parquet")
        if os.path.exists(p):
            scheds.append(pd.read_parquet(p).drop_duplicates(subset="game_pk"))
    if not scheds:
        return pd.DataFrame()
    sched = pd.concat(scheds)[["game_pk", "game_date", "home_team_name", "away_team_name", "home_win"]]
    g = elo.merge(sched, on="game_pk", how="inner")
    g["game_date"] = pd.to_datetime(g["game_date"])

    # 경기 후 레이팅 = 경기 전 + K*(실제-기대)  (build_elo_ratings.py와 같은 식)
    expected = 1 / (1 + 10 ** (-(g["home_elo_pre"] + HOME_FIELD_ADVANTAGE - g["away_elo_pre"]) / 400))
    delta = K_FACTOR * (g["home_win"].astype(float) - expected)

    home = pd.DataFrame({"season": g["season"], "game_date": g["game_date"], "game_pk": g["game_pk"],
                         "team": g["home_team_name"], "elo": g["home_elo_pre"] + delta})
    away = pd.DataFrame({"season": g["season"], "game_date": g["game_date"], "game_pk": g["game_pk"],
                         "team": g["away_team_name"], "elo": g["away_elo_pre"] - delta})
    return pd.concat([home, away]).sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def pct(x: float) -> str:
    return "-" if pd.isna(x) else f"{x * 100:.1f}%"


# ---------------------------------------------------------------- 화면
st.title("⚾ MLB 승패 예측 대시보드")

preds = load_predictions()
calib = load_calibration()
elo = load_elo()

tab_games, tab_record, tab_calib, tab_elo = st.tabs(["예측 경기", "적중 기록", "모델 보정", "팀 Elo"])

# ---- 1. 예측 경기 ---------------------------------------------------------
with tab_games:
    if preds.empty:
        st.info("predictions_log.parquet이 없습니다. `python track_predictions.py log`로 예측을 먼저 기록하세요.")
    else:
        dates = sorted(preds["game_date"].dt.date.unique())
        sel = st.date_input("날짜", value=dates[-1], min_value=dates[0], max_value=dates[-1])
        day = preds[preds["game_date"].dt.date == sel].sort_values("예측팀 승률", ascending=False)

        if day.empty:
            st.warning(f"{sel}에 기록된 예측이 없습니다. (기록된 날짜: {dates[0]} ~ {dates[-1]})")
        else:
            res = day[day["resolved"]]
            c1, c2, c3 = st.columns(3)
            c1.metric("경기 수", len(day))
            c2.metric("결과 확인", f"{len(res)} / {len(day)}")
            c3.metric("이날 적중률", pct(res["correct"].astype(bool).mean()) if len(res) else "-")

            def result_text(r):
                if not r["resolved"]:
                    return "경기 전"
                return f"{int(r['away_score'])} : {int(r['home_score'])}"

            def hit_text(r):
                if not r["resolved"]:
                    return ""
                return "✅ 적중" if bool(r["correct"]) else "❌ 실패"

            show = pd.DataFrame({
                "원정": day["away_team_name"],
                "홈": day["home_team_name"],
                "원정 선발": day["away_pitcher_name"],
                "홈 선발": day["home_pitcher_name"],
                "예측": day["예측팀"],
                "예측 승률": day["예측팀 승률"] * 100,
                "스코어(원정:홈)": day.apply(result_text, axis=1),
                "결과": day.apply(hit_text, axis=1),
            })
            st.dataframe(
                show, hide_index=True, width="stretch",
                column_config={"예측 승률": st.column_config.ProgressColumn(
                    "예측 승률", format="%.1f%%", min_value=50, max_value=75)},
            )
        st.caption("시즌 중에는 파이프라인(run_hourly_update.py)이 매일 그날 경기를 예측해 기록하고, 다음 날 결과와 대조합니다.")

# ---- 2. 적중 기록 ---------------------------------------------------------
with tab_record:
    done = preds[preds["resolved"]].copy() if not preds.empty else pd.DataFrame()
    if done.empty:
        st.info("결과가 확인된 예측이 아직 없습니다.")
    else:
        done["hit"] = done["correct"].astype(bool).astype(int)
        seasons = sorted(done["season"].unique(), reverse=True)
        season = st.selectbox("시즌", seasons, key="rec_season")
        d = done[done["season"] == season].sort_values("game_date")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("누적 적중률", pct(d["hit"].mean()))
        c2.metric("적중 / 전체", f"{d['hit'].sum()} / {len(d)}")
        conf = d[d["예측팀 승률"] >= 0.55]
        c3.metric("확신 경기(55%↑) 적중률", pct(conf["hit"].mean()) if len(conf) else "-", help=f"{len(conf)}경기")
        c4.metric("홈팀 승리 예측 비율", pct((d["predicted"] == "home").mean()))

        daily = d.groupby("game_date").agg(경기=("hit", "size"), 적중=("hit", "sum")).reset_index()
        daily["누적 적중률"] = daily["적중"].cumsum() / daily["경기"].cumsum()
        daily["일별 적중률"] = daily["적중"] / daily["경기"]

        st.subheader("누적 적중률 추이")
        base = alt.Chart(daily).encode(x=alt.X("game_date:T", title="날짜"))
        line = base.mark_line(strokeWidth=2.5).encode(
            y=alt.Y("누적 적중률:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.3, 0.8]), title="적중률"),
            tooltip=[alt.Tooltip("game_date:T", title="날짜"), alt.Tooltip("누적 적중률:Q", format=".1%"),
                     alt.Tooltip("일별 적중률:Q", format=".1%"), "경기", "적중"])
        dots = base.mark_circle(opacity=0.3).encode(y="일별 적중률:Q", size=alt.Size("경기:Q", legend=None))
        rule = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
        st.altair_chart(dots + line + rule, width="stretch")
        st.caption("선: 누적 적중률 · 점: 그날 적중률(크기 = 경기 수) · 점선: 동전 던지기(50%)")

        st.subheader("확신도별 적중률")
        bins = [0.5, 0.55, 0.6, 0.65, 1.0]
        labels = ["50~55%", "55~60%", "60~65%", "65%↑"]
        d["구간"] = pd.cut(d["예측팀 승률"], bins=bins, labels=labels, include_lowest=True)
        by = d.groupby("구간", observed=False).agg(경기=("hit", "size"), 적중률=("hit", "mean")).reset_index()
        bar = alt.Chart(by).mark_bar().encode(
            x=alt.X("구간:N", title="예측 승률 구간", sort=labels, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("적중률:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=["구간", "경기", alt.Tooltip("적중률:Q", format=".1%")])
        text = bar.mark_text(dy=-8).encode(text=alt.Text("경기:Q", format="d"))
        st.altair_chart(bar + text, width="stretch")
        st.caption("막대 위 숫자는 경기 수. 확신이 높은 구간일수록 적중률이 높아야 정상입니다.")

        st.subheader("팀별 예측 성적")
        rows = []
        for team in sorted(set(d["home_team_name"]) | set(d["away_team_name"])):
            t = d[(d["home_team_name"] == team) | (d["away_team_name"] == team)]
            rows.append({"팀": team, "경기": len(t), "적중률": t["hit"].mean() * 100})
        team_df = pd.DataFrame(rows).sort_values("적중률", ascending=False)
        st.dataframe(team_df, hide_index=True, width="stretch",
                     column_config={"적중률": st.column_config.NumberColumn(format="%.1f%%")})

# ---- 3. 모델 보정 ---------------------------------------------------------
with tab_calib:
    if calib.empty:
        st.info("calibration_eval.parquet이 없습니다. `python check_calibration.py`를 먼저 실행하세요.")
    else:
        splits = list(calib["split"].unique())
        split = st.radio("평가 구간", splits, horizontal=True)
        c = calib[calib["split"] == split].copy()
        p, y = c["home_win_prob"], c["home_win"]

        brier = ((p - y) ** 2).mean()
        acc = ((p >= 0.5).astype(int) == y).mean()
        logloss = -(y * np.log(p.clip(1e-6)) + (1 - y) * np.log((1 - p).clip(1e-6))).mean()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("경기 수", f"{len(c):,}")
        c2.metric("정확도", pct(acc))
        c3.metric("Brier 점수", f"{brier:.4f}", help="낮을수록 좋음. 항상 50%로 찍으면 0.25")
        c4.metric("Log loss", f"{logloss:.4f}", help="낮을수록 좋음. 항상 50%로 찍으면 0.693")

        c["bin"] = pd.cut(p, bins=np.arange(0.2, 0.825, 0.05))
        rel = c.groupby("bin", observed=True).agg(
            예측=("home_win_prob", "mean"), 실제=("home_win", "mean"), 경기=("home_win", "size")).reset_index()
        rel = rel[rel["경기"] >= 10]

        st.subheader("예측 승률 vs 실제 승률")
        diag = alt.Chart(pd.DataFrame({"x": [0.2, 0.8], "y": [0.2, 0.8]})).mark_line(
            strokeDash=[4, 4], color="gray").encode(x="x:Q", y="y:Q")
        pts = alt.Chart(rel).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("예측:Q", title="모델이 예측한 홈팀 승률", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0.2, 0.8])),
            y=alt.Y("실제:Q", title="실제 홈팀 승률", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.2, 0.8])),
            tooltip=[alt.Tooltip("예측:Q", format=".1%"), alt.Tooltip("실제:Q", format=".1%"), "경기"])
        st.altair_chart(diag + pts, width="stretch")
        st.caption("점선(대각선)에 가까울수록 모델이 말한 확률이 실제와 잘 맞는 것입니다. 10경기 미만 구간은 제외.")

        hist = alt.Chart(c).mark_bar().encode(
            x=alt.X("home_win_prob:Q", bin=alt.Bin(step=0.025), title="예측 홈팀 승률", axis=alt.Axis(format="%")),
            y=alt.Y("count():Q", title="경기 수"))
        st.subheader("예측 승률 분포")
        st.altair_chart(hist, width="stretch")

# ---- 4. 팀 Elo -----------------------------------------------------------
with tab_elo:
    if elo.empty:
        st.info("elo_ratings.parquet이 없습니다. `python build_elo_ratings.py`를 먼저 실행하세요.")
    else:
        seasons = sorted(elo["season"].unique(), reverse=True)
        season = st.selectbox("시즌", seasons, key="elo_season")
        s = elo[elo["season"] == season]
        last = s.groupby("team").tail(1).sort_values("elo", ascending=False)
        first = s.groupby("team").head(1).set_index("team")["elo"]
        last = last.assign(변화=last["team"].map(lambda t: last.set_index("team").loc[t, "elo"] - first[t]))

        left, right = st.columns([2, 3])
        with left:
            st.subheader(f"{season} 시즌 최종 순위")
            st.dataframe(
                pd.DataFrame({"순위": range(1, len(last) + 1), "팀": last["team"].values,
                              "Elo": last["elo"].round(1).values, "시즌 중 변화": last["변화"].round(1).values}),
                hide_index=True, width="stretch", height=600,
                column_config={"시즌 중 변화": st.column_config.NumberColumn(format="%+.1f")})
        with right:
            st.subheader("시즌 중 Elo 추이")
            default = list(last["team"].head(3)) + list(last["team"].tail(2))
            teams = st.multiselect("팀 선택", sorted(last["team"]), default=default)
            if teams:
                chart = alt.Chart(s[s["team"].isin(teams)]).mark_line(strokeWidth=2).encode(
                    x=alt.X("game_date:T", title="날짜"),
                    y=alt.Y("elo:Q", title="Elo", scale=alt.Scale(zero=False)),
                    color=alt.Color("team:N", title="팀"),
                    tooltip=["team", alt.Tooltip("game_date:T", title="날짜"), alt.Tooltip("elo:Q", format=".1f")])
                st.altair_chart(chart, width="stretch")
        st.caption(f"Elo: 1500이 평균. K={K_FACTOR:g}, 홈 어드밴티지 {HOME_FIELD_ADVANTAGE:g}점, 시즌 간 리셋 없음.")
