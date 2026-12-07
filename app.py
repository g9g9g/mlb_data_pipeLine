"""MLB 승패 예측 대시보드 (로컬 Streamlit 앱)

실행:
    streamlit run app.py

data/processed, data/raw의 parquet 파일을 읽어서 보여주기만 한다(쓰기 없음).
파이프라인이 파일을 갱신하면 최대 1분 안에 화면에 반영된다.
"""
import html
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from config import PROCESSED_DIR, RAW_DIR
from build_elo_ratings import HOME_FIELD_ADVANTAGE, K_FACTOR

st.set_page_config(page_title="MLB 승패 예측", page_icon="⚾", layout="wide")

CACHE_TTL = 60  # 초
HIT_COLOR = "#3fb950"
MISS_COLOR = "#f85149"
ACCENT = "#58a6ff"

TEAM_KO = {
    "Arizona Diamondbacks": "다이아몬드백스", "Atlanta Braves": "브레이브스", "Baltimore Orioles": "오리올스",
    "Boston Red Sox": "레드삭스", "Chicago Cubs": "컵스", "Chicago White Sox": "화이트삭스",
    "Cincinnati Reds": "레즈", "Cleveland Guardians": "가디언스", "Cleveland Indians": "인디언스",
    "Colorado Rockies": "로키스", "Detroit Tigers": "타이거스", "Houston Astros": "애스트로스",
    "Kansas City Royals": "로열스", "Los Angeles Angels": "에인절스", "Los Angeles Dodgers": "다저스",
    "Miami Marlins": "말린스", "Milwaukee Brewers": "브루어스", "Minnesota Twins": "트윈스",
    "New York Mets": "메츠", "New York Yankees": "양키스", "Oakland Athletics": "애슬레틱스",
    "Athletics": "애슬레틱스", "Philadelphia Phillies": "필리스", "Pittsburgh Pirates": "파이리츠",
    "San Diego Padres": "파드리스", "San Francisco Giants": "자이언츠", "Seattle Mariners": "매리너스",
    "St. Louis Cardinals": "카디널스", "Tampa Bay Rays": "레이스", "Texas Rangers": "레인저스",
    "Toronto Blue Jays": "블루제이스", "Washington Nationals": "내셔널스",
}

SPLIT_KO = {"test(2024)": "2024 시즌 (테스트)", "holdout(2025)": "2025 시즌 (검증)"}


def ko(name) -> str:
    if not isinstance(name, str):
        return "-"
    for k, v in TEAM_KO.items():
        if name.startswith(k):  # "New York Yankees (1차전)" 같은 경우 포함
            return v + name[len(k):]
    return name


def pct(x) -> str:
    return "-" if x is None or pd.isna(x) else f"{x * 100:.1f}%"


# ---------------------------------------------------------------- 스타일
st.markdown(f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1300px; }}
div[data-testid="stMetric"] {{
  background: rgba(127,127,127,.08); border: 1px solid rgba(127,127,127,.2);
  border-radius: 12px; padding: 14px 18px;
}}
div[data-testid="stMetricValue"] {{ font-size: 1.9rem; }}
.games {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 14px; }}
.card {{
  border: 1px solid rgba(127,127,127,.25); border-left: 5px solid rgba(127,127,127,.5);
  border-radius: 12px; padding: 14px 16px; background: rgba(127,127,127,.06);
}}
.card.hit  {{ border-left-color: {HIT_COLOR}; }}
.card.miss {{ border-left-color: {MISS_COLOR}; }}
.card .head {{ display:flex; justify-content:space-between; align-items:center; font-size:.8rem; opacity:.8; }}
.badge {{ font-weight:700; padding:2px 10px; border-radius:999px; font-size:.78rem; }}
.badge.hit  {{ background: rgba(63,185,80,.18); color: {HIT_COLOR}; }}
.badge.miss {{ background: rgba(248,81,73,.18); color: {MISS_COLOR}; }}
.badge.wait {{ background: rgba(127,127,127,.2); }}
.match {{ display:grid; grid-template-columns: 1fr auto 1fr; align-items:center; margin:12px 0 10px; gap:6px; }}
.team {{ line-height:1.25; }}
.team.home {{ text-align:right; }}
.team .name {{ font-size:1.15rem; font-weight:700; }}
.team .pick-mark {{ color:{ACCENT}; font-size:.8rem; font-weight:700; }}
.team .p {{ font-size:.75rem; opacity:.65; }}
.score {{ font-size:1.35rem; font-weight:800; letter-spacing:1px; text-align:center; min-width:70px; }}
.score.vs {{ font-size:.9rem; opacity:.6; }}
.bar {{ display:flex; height:22px; border-radius:6px; overflow:hidden; font-size:.75rem; font-weight:700; }}
.bar div {{ display:flex; align-items:center; padding:0 8px; white-space:nowrap; }}
.bar .a {{ background: rgba(127,127,127,.28); }}
.bar .h {{ background: rgba(127,127,127,.28); justify-content:flex-end; }}
.bar .on {{ background: {ACCENT}; color:#0d1117; }}
.legend {{ font-size:.8rem; opacity:.7; margin: 4px 0 12px; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- 데이터 로드
@st.cache_data(ttl=CACHE_TTL)
def load_predictions() -> pd.DataFrame:
    path = os.path.join(PROCESSED_DIR, "predictions_log.parquet")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["away"] = df["away_team_name"].map(ko)
    df["home"] = df["home_team_name"].map(ko)
    df["pick"] = np.where(df["predicted"] == "home", df["home"], df["away"])
    df["pick_prob"] = np.where(df["predicted"] == "home", df["home_win_prob"], 1 - df["home_win_prob"])
    df["resolved"] = df["correct"].notna()
    df["hit"] = df["correct"].map(lambda v: np.nan if v is None or pd.isna(v) else float(bool(v)))
    return df


@st.cache_data(ttl=CACHE_TTL)
def load_calibration() -> pd.DataFrame:
    path = os.path.join(PROCESSED_DIR, "calibration_eval.parquet")
    return pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()


@st.cache_data(ttl=CACHE_TTL)
def load_elo() -> pd.DataFrame:
    """경기별 Elo(경기 전)를 팀 단위 시계열(경기 후 레이팅)로 풀어서 반환."""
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
                         "team": g["home_team_name"].map(ko), "elo": g["home_elo_pre"] + delta})
    away = pd.DataFrame({"season": g["season"], "game_date": g["game_date"], "game_pk": g["game_pk"],
                         "team": g["away_team_name"].map(ko), "elo": g["away_elo_pre"] - delta})
    return pd.concat([home, away]).sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def game_card(r) -> str:
    e = html.escape
    if r["resolved"]:
        state = "hit" if r["hit"] == 1 else "miss"
        badge = f'<span class="badge {state}">{"✅ 적중" if state == "hit" else "❌ 실패"}</span>'
        score = f'<div class="score">{int(r["away_score"])} : {int(r["home_score"])}</div>'
    else:
        state, badge = "", '<span class="badge wait">경기 전</span>'
        score = '<div class="score vs">VS</div>'

    pick_home = r["predicted"] == "home"
    away_p = 1 - r["home_win_prob"]
    home_p = r["home_win_prob"]
    mark = '<div class="pick-mark">예측 ▲</div>'

    def pitcher(n):
        return e(n) if isinstance(n, str) and n and n != "None" else "선발 미정"

    return f"""
<div class="card {state}">
  <div class="head"><span>원정 · 홈</span>{badge}</div>
  <div class="match">
    <div class="team away"><div class="name">{e(r["away"])}</div>
      <div class="p">{pitcher(r["away_pitcher_name"])}</div>{'' if pick_home else mark}</div>
    {score}
    <div class="team home"><div class="name">{e(r["home"])}</div>
      <div class="p">{pitcher(r["home_pitcher_name"])}</div>{mark if pick_home else ''}</div>
  </div>
  <div class="bar">
    <div class="a {'' if pick_home else 'on'}" style="width:{away_p * 100:.1f}%">{away_p * 100:.0f}%</div>
    <div class="h {'on' if pick_home else ''}" style="width:{home_p * 100:.1f}%">{home_p * 100:.0f}%</div>
  </div>
</div>"""


# ---------------------------------------------------------------- 상단 요약
preds = load_predictions()
calib = load_calibration()
elo = load_elo()

st.title("⚾ MLB 승패 예측")

if not preds.empty:
    done = preds[preds["resolved"]]
    last_season = done["season"].max() if len(done) else preds["season"].max()
    sd = done[done["season"] == last_season]
    last_day = sd["game_date"].max() if len(sd) else None
    recent = sd[sd["game_date"] > last_day - pd.Timedelta(days=7)] if last_day is not None else sd
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{last_season} 시즌 적중률", pct(sd["hit"].mean()), help="결과가 나온 예측 중 맞힌 비율")
    c2.metric("최근 7일 적중률", pct(recent["hit"].mean()),
              delta=f"{(recent['hit'].mean() - sd['hit'].mean()) * 100:+.1f}%p" if len(recent) else None)
    c3.metric("맞힌 경기", f"{int(sd['hit'].sum())} / {len(sd)}")
    c4.metric("마지막 예측일", preds["game_date"].max().strftime("%Y-%m-%d"))
    st.write("")

tab_games, tab_record, tab_calib, tab_elo = st.tabs(
    ["📅 경기별 예측", "📈 적중 기록", "🎯 모델 신뢰도", "🏆 팀 전력(Elo)"])

# ---- 1. 경기별 예측 -------------------------------------------------------
with tab_games:
    if preds.empty:
        st.info("아직 기록된 예측이 없습니다. `python track_predictions.py log`로 예측을 먼저 기록하세요.")
    else:
        dates = sorted(preds["game_date"].dt.date.unique())
        if "day_idx" not in st.session_state or st.session_state.day_idx >= len(dates):
            st.session_state.day_idx = len(dates) - 1

        b1, b2, b3, b4 = st.columns([1, 3, 1, 3])
        if b1.button("◀ 이전 날", width="stretch", disabled=st.session_state.day_idx == 0):
            st.session_state.day_idx -= 1
        if b3.button("다음 날 ▶", width="stretch", disabled=st.session_state.day_idx == len(dates) - 1):
            st.session_state.day_idx += 1
        picked = b2.selectbox("날짜", dates, index=st.session_state.day_idx, label_visibility="collapsed",
                              format_func=lambda d: d.strftime("%Y년 %m월 %d일 (%a)"))
        st.session_state.day_idx = dates.index(picked)
        view = b4.segmented_control("보기", ["전체", "적중", "실패"], default="전체", label_visibility="collapsed")

        day = preds[preds["game_date"].dt.date == picked].sort_values("pick_prob", ascending=False)
        res = day[day["resolved"]]
        hits = int(res["hit"].sum())
        st.markdown(f"#### {len(day)}경기 · 결과 나온 {len(res)}경기 중 **{hits}경기 적중**"
                    + (f" ({pct(res['hit'].mean())})" if len(res) else ""))
        st.markdown('<div class="legend">파란 막대 = 모델이 이길 거라고 예측한 팀과 그 승률 · '
                    '확신이 높은 경기부터 정렬</div>', unsafe_allow_html=True)

        if view == "적중":
            day = day[day["hit"] == 1]
        elif view == "실패":
            day = day[day["hit"] == 0]

        if day.empty:
            st.caption("해당하는 경기가 없습니다.")
        else:
            st.markdown('<div class="games">' + "".join(game_card(r) for _, r in day.iterrows()) + "</div>",
                        unsafe_allow_html=True)

# ---- 2. 적중 기록 ---------------------------------------------------------
with tab_record:
    done = preds[preds["resolved"]].copy() if not preds.empty else pd.DataFrame()
    if done.empty:
        st.info("결과가 확인된 예측이 아직 없습니다.")
    else:
        seasons = sorted(done["season"].unique(), reverse=True)
        season = st.selectbox("시즌", seasons, key="rec_season") if len(seasons) > 1 else seasons[0]
        d = done[done["season"] == season].sort_values("game_date")

        daily = d.groupby("game_date").agg(경기=("hit", "size"), 적중=("hit", "sum")).reset_index()
        daily["누적 적중률"] = daily["적중"].cumsum() / daily["경기"].cumsum()
        daily["그날 적중률"] = daily["적중"] / daily["경기"]

        st.subheader("적중률은 어떻게 변해왔나")
        base = alt.Chart(daily).encode(x=alt.X("game_date:T", title=None, axis=alt.Axis(format="%m/%d")))
        dots = base.mark_circle(color="#8b949e", opacity=0.45).encode(
            y="그날 적중률:Q", size=alt.Size("경기:Q", legend=None, scale=alt.Scale(range=[20, 160])),
            tooltip=[alt.Tooltip("game_date:T", title="날짜"), alt.Tooltip("그날 적중률:Q", format=".0%"),
                     "경기", "적중"])
        line = base.mark_line(strokeWidth=3, color=ACCENT).encode(
            y=alt.Y("누적 적중률:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.2, 1]), title="적중률"),
            tooltip=[alt.Tooltip("game_date:T", title="날짜"), alt.Tooltip("누적 적중률:Q", format=".1%")])
        half = alt.Chart(pd.DataFrame({"y": [0.5]}))
        rule = half.mark_rule(strokeDash=[5, 5], color="#8b949e").encode(y="y:Q")
        lbl = half.mark_text(text="찍기(50%)", align="right", dx=-4, dy=-7, color="#8b949e").encode(
            y="y:Q", x=alt.value("width"))
        st.altair_chart((dots + rule + lbl + line).properties(height=320), width="stretch")
        st.caption("파란 선: 시즌 시작부터의 누적 적중률 · 회색 점: 그날 하루 적중률 (점이 클수록 경기가 많은 날)")

        left, right = st.columns(2)
        with left:
            st.subheader("확신이 클수록 더 잘 맞나?")
            bins = [0.5, 0.55, 0.6, 0.65, 1.0]
            labels = ["50~55%", "55~60%", "60~65%", "65% 이상"]
            d["구간"] = pd.cut(d["pick_prob"], bins=bins, labels=labels, include_lowest=True)
            by = d.groupby("구간", observed=False).agg(경기=("hit", "size"), 적중률=("hit", "mean")).reset_index()
            by["라벨"] = by.apply(lambda r: f"{r['적중률'] * 100:.0f}% ({r['경기']}경기)" if r["경기"] else "", axis=1)
            bar = alt.Chart(by).mark_bar(color=ACCENT, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("구간:N", title="모델이 말한 승률", sort=labels, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("적중률:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="실제 적중률"),
                tooltip=["구간", "경기", alt.Tooltip("적중률:Q", format=".1%")])
            text = bar.mark_text(dy=-9, fontSize=12, fontWeight="bold").encode(text="라벨:N")
            st.altair_chart((bar + text).properties(height=300), width="stretch")
            st.caption("막대가 오른쪽으로 갈수록 높아지면, 모델이 '확실하다'고 한 경기를 실제로 더 잘 맞힌다는 뜻입니다.")

        with right:
            st.subheader("어느 팀 경기를 잘 맞혔나")
            rows = []
            for team in sorted(set(d["home"]) | set(d["away"])):
                t = d[(d["home"] == team) | (d["away"] == team)]
                rows.append({"팀": team, "경기": len(t), "적중률": t["hit"].mean()})
            tdf = pd.DataFrame(rows)
            tbar = alt.Chart(tdf).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("팀:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
                x=alt.X("적중률:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="적중률"),
                color=alt.condition(alt.datum["적중률"] >= 0.5, alt.value(HIT_COLOR), alt.value(MISS_COLOR)),
                tooltip=["팀", "경기", alt.Tooltip("적중률:Q", format=".1%")])
            st.altair_chart(tbar.properties(height=600), width="stretch")
            st.caption("그 팀이 나온 경기(원정·홈 모두)에서의 적중률. 초록 = 50% 이상, 빨강 = 50% 미만")

# ---- 3. 모델 신뢰도 -------------------------------------------------------
with tab_calib:
    if calib.empty:
        st.info("calibration_eval.parquet이 없습니다. `python check_calibration.py`를 먼저 실행하세요.")
    else:
        st.markdown("모델이 **\"홈팀이 60% 확률로 이긴다\"** 고 말한 경기들에서, 홈팀이 **실제로도 60% 정도 이겼는지** 확인하는 화면입니다.")
        splits = list(calib["split"].unique())
        split = st.segmented_control("평가 구간", splits, default=splits[-1],
                                     format_func=lambda s: SPLIT_KO.get(s, s.replace("(진행중)", " 시즌")))
        split = split or splits[-1]
        c = calib[calib["split"] == split].copy()
        p, y = c["home_win_prob"], c["home_win"]

        acc = ((p >= 0.5).astype(int) == y).mean()
        c1, c2 = st.columns(2)
        c1.metric("평가한 경기 수", f"{len(c):,}경기")
        c2.metric("승패 적중률", pct(acc), help="승률 50% 이상이라고 한 쪽이 실제로 이긴 비율")

        c["bin"] = pd.cut(p, bins=np.arange(0.2, 0.825, 0.05))
        rel = c.groupby("bin", observed=True).agg(
            예측=("home_win_prob", "mean"), 실제=("home_win", "mean"), 경기=("home_win", "size")).reset_index()
        rel = rel[rel["경기"] >= 10].drop(columns="bin")

        diag = alt.Chart(pd.DataFrame({"x": [0.25, 0.8], "y": [0.25, 0.8]})).mark_line(
            strokeDash=[5, 5], color="#8b949e").encode(x="x:Q", y="y:Q")
        axis = dict(axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.25, 0.8]))
        line = alt.Chart(rel).mark_line(strokeWidth=3, color=ACCENT).encode(
            x=alt.X("예측:Q", title="모델이 예측한 홈팀 승률", **axis),
            y=alt.Y("실제:Q", title="실제 홈팀 승률", **axis))
        pts = alt.Chart(rel).mark_circle(color=ACCENT, opacity=0.9).encode(
            x="예측:Q", y="실제:Q", size=alt.Size("경기:Q", legend=None, scale=alt.Scale(range=[40, 400])),
            tooltip=[alt.Tooltip("예측:Q", format=".1%", title="예측 승률"),
                     alt.Tooltip("실제:Q", format=".1%", title="실제 승률"), "경기"])
        st.altair_chart((diag + line + pts).properties(height=420), width="stretch")
        st.caption("파란 선이 회색 점선(예측 = 실제)에 붙어 있을수록 모델의 확률을 믿을 만하다는 뜻입니다. "
                   "점이 클수록 경기가 많은 구간입니다.")

        with st.expander("전문 지표 보기"):
            brier = ((p - y) ** 2).mean()
            logloss = -(y * np.log(p.clip(1e-6)) + (1 - y) * np.log((1 - p).clip(1e-6))).mean()
            e1, e2 = st.columns(2)
            e1.metric("Brier 점수", f"{brier:.4f}", help="낮을수록 좋음. 항상 50%로 찍으면 0.25")
            e2.metric("Log loss", f"{logloss:.4f}", help="낮을수록 좋음. 항상 50%로 찍으면 0.693")
            hist = alt.Chart(c).mark_bar(color=ACCENT).encode(
                x=alt.X("home_win_prob:Q", bin=alt.Bin(step=0.025), title="예측 홈팀 승률",
                        axis=alt.Axis(format="%")),
                y=alt.Y("count():Q", title="경기 수"))
            st.altair_chart(hist.properties(height=220), width="stretch")

# ---- 4. 팀 전력(Elo) ------------------------------------------------------
with tab_elo:
    if elo.empty:
        st.info("elo_ratings.parquet이 없습니다. `python build_elo_ratings.py`를 먼저 실행하세요.")
    else:
        st.markdown("Elo는 이기면 오르고 지면 내려가는 **팀 전력 점수**입니다. 1500이 평균이고, "
                    "강한 팀을 이기면 더 많이 오릅니다.")
        seasons = sorted(elo["season"].unique(), reverse=True)
        season = st.selectbox("시즌", seasons, key="elo_season")
        s = elo[elo["season"] == season]
        last = s.groupby("team").tail(1).set_index("team")["elo"]
        first = s.groupby("team").head(1).set_index("team")["elo"]
        rank = pd.DataFrame({"팀": last.index, "Elo": last.values,
                             "변화": (last - first.reindex(last.index)).values}).sort_values("Elo", ascending=False)

        left, right = st.columns([2, 3])
        with left:
            st.subheader(f"{season} 시즌 최종 전력")
            rank["평균"] = 1500.0
            ebar = alt.Chart(rank).mark_bar(clip=True).encode(
                y=alt.Y("팀:N", sort=alt.EncodingSortField("Elo", order="descending"), title=None,
                        axis=alt.Axis(labelOverlap=False)),
                x=alt.X("Elo:Q", scale=alt.Scale(domain=[rank["Elo"].min() - 10, rank["Elo"].max() + 10]),
                        title="Elo (점선 = 평균 1500)"),
                x2="평균:Q",
                color=alt.condition(alt.datum.Elo >= 1500, alt.value(ACCENT), alt.value("#8b949e")),
                tooltip=["팀", alt.Tooltip("Elo:Q", format=".0f"), alt.Tooltip("변화:Q", format="+.1f", title="시즌 중 변화")])
            avg = alt.Chart(pd.DataFrame({"x": [1500]})).mark_rule(strokeDash=[4, 4], color="#8b949e").encode(x="x:Q")
            st.altair_chart((ebar + avg).properties(height=640), width="stretch")
            st.caption("파란색 = 평균(1500) 이상")
        with right:
            st.subheader("시즌 중 전력 변화")
            default = list(rank["팀"].head(3)) + list(rank["팀"].tail(2))
            teams = st.multiselect("팀 선택 (상위 3팀 + 하위 2팀이 기본)", list(rank["팀"]), default=default)
            if teams:
                chart = alt.Chart(s[s["team"].isin(teams)]).mark_line(strokeWidth=2.5).encode(
                    x=alt.X("game_date:T", title=None, axis=alt.Axis(format="%m월")),
                    y=alt.Y("elo:Q", title="Elo", scale=alt.Scale(zero=False)),
                    color=alt.Color("team:N", title="팀", sort=teams),
                    tooltip=["team", alt.Tooltip("game_date:T", title="날짜"), alt.Tooltip("elo:Q", format=".0f")])
                st.altair_chart(chart.properties(height=420), width="stretch")
            st.markdown("**시즌 중 가장 많이 오른 팀 / 떨어진 팀**")
            mv = rank.sort_values("변화", ascending=False)
            m1, m2 = st.columns(2)
            for col, rows, label in [(m1, mv.head(3), "📈"), (m2, mv.tail(3).iloc[::-1], "📉")]:
                for _, r in rows.iterrows():
                    col.markdown(f"{label} **{r['팀']}** {r['변화']:+.0f}점")
        st.caption(f"계산 설정: K={K_FACTOR:g}, 홈 어드밴티지 {HOME_FIELD_ADVANTAGE:g}점, 시즌이 바뀌어도 점수 유지")
