"""
경기 전 예측을 파일로 누적 기록하고, 나중에 실제 결과와 대조해 적중 여부를 채운다.

predict_upcoming_games.py는 예측 확률을 그때그때 출력만 하고 저장하지 않아 사후 검증이
불가능했다 (PROGRESS.md 16번 "다음에 필요한 것"). 이 스크립트가 그 기록 체계를 담당한다:
  - log: 그날 슬레이트를 예측해 data/processed/predictions_log.parquet에 신규 game_pk만 추가한다.
    이미 기록된 game_pk는 재실행해도 덮어쓰지 않는다 - "경기 전" 확률이라는 정합성을 지키기 위함
    (하루에 여러 번 실행돼도 최초 기록만 남는다).
  - resolve: 아직 결과가 안 채워진(home_win이 NaN) 행을 골라 실제 스코어를 조회해 채우고
    적중 여부(correct)를 계산한다. 더블헤더 등 동일 팀 매치업이 두 경기일 수 있어 game_pk로만
    대조한다(팀명/투수명 매칭은 모호함).
  - summary: 지금까지 대조 완료된 예측의 누적/날짜별 적중률을 출력한다.

사용법:
    python track_predictions.py log                  # 오늘(미국 동부시간) 슬레이트 기록
    python track_predictions.py log --date 2026-07-20
    python track_predictions.py resolve              # 미해결 기록 전체 대조
    python track_predictions.py summary              # 누적 적중률 출력
"""
import argparse
import os
import sys
from datetime import datetime, timezone

import pandas as pd

from config import MLB_API_BASE, PROCESSED_DIR, SPORT_ID
from fetch_upcoming_games import today_us_eastern
from predict_upcoming_games import predict
from utils import fetch_json, logger

LOG_PATH = os.path.join(PROCESSED_DIR, "predictions_log.parquet")

LOG_COLUMNS = [
    "game_pk", "game_date", "season", "away_team_name", "home_team_name",
    "away_pitcher_name", "home_pitcher_name", "home_win_prob", "predicted",
    "logged_at", "away_score", "home_score", "home_win", "correct", "resolved_at",
]


def _load_log() -> pd.DataFrame:
    if os.path.exists(LOG_PATH):
        return pd.read_parquet(LOG_PATH)
    return pd.DataFrame(columns=LOG_COLUMNS)


def _save_log(df: pd.DataFrame) -> None:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df.to_parquet(LOG_PATH, index=False)


def log_predictions(date: str | None = None) -> int:
    """지정 날짜(기본 오늘) 슬레이트를 예측해 아직 기록되지 않은 game_pk만 추가한다."""
    target_date = date or today_us_eastern()
    result = predict(target_date)
    if result.empty:
        logger.info(f"{target_date}: 예측할 경기가 없어 기록할 것이 없음")
        return 0

    log = _load_log()
    existing_pks = set(log["game_pk"]) if not log.empty else set()

    new_rows = result[~result["game_pk"].isin(existing_pks)].copy()
    if new_rows.empty:
        logger.info(f"{target_date}: 이미 전부 기록된 경기 (신규 없음)")
        return 0

    new_rows["season"] = int(target_date[:4])
    new_rows["logged_at"] = datetime.now(timezone.utc).isoformat()
    for col in ["away_score", "home_score", "home_win", "correct", "resolved_at"]:
        new_rows[col] = pd.NA

    combined = pd.concat([log, new_rows[LOG_COLUMNS]], ignore_index=True)
    _save_log(combined)
    logger.info(f"{target_date}: {len(new_rows)}경기 신규 기록")
    return len(new_rows)


def _fetch_actual_results(dates: list[str]) -> pd.DataFrame:
    """주어진 날짜들의 실제 결과(Final 상태인 경기만)를 game_pk 기준으로 반환한다."""
    rows = []
    for date in dates:
        url = f"{MLB_API_BASE}/schedule"
        params = {"sportId": SPORT_ID, "date": date, "gameType": "R"}
        payload = fetch_json(url, params=params)
        for date_entry in payload.get("dates", []):
            for game in date_entry.get("games", []):
                status = game.get("status", {}).get("detailedState", "")
                if status != "Final":
                    continue
                home = game["teams"]["home"]
                away = game["teams"]["away"]
                rows.append({
                    "game_pk": game["gamePk"],
                    "away_score": away.get("score"),
                    "home_score": home.get("score"),
                    "home_win": bool(home.get("isWinner", False)),
                })
    return pd.DataFrame(rows)


def resolve_predictions() -> int:
    """기록된 예측 중 결과가 없는 것을 실제 결과와 대조해 채운다."""
    log = _load_log()
    if log.empty:
        logger.info("기록된 예측이 없음")
        return 0

    pending = log[log["home_win"].isna()]
    if pending.empty:
        logger.info("미해결 예측 없음 (전부 대조 완료)")
        return 0

    dates = sorted(pending["game_date"].unique())
    actual = _fetch_actual_results(dates)
    if actual.empty:
        logger.info("아직 종료(Final)된 경기가 없음")
        return 0
    actual = actual.set_index("game_pk")

    now = datetime.now(timezone.utc).isoformat()
    resolved_count = 0
    for idx, row in pending.iterrows():
        if row["game_pk"] not in actual.index:
            continue
        a = actual.loc[row["game_pk"]]
        actual_predicted = "home" if a["home_win"] else "away"
        log.loc[idx, "away_score"] = a["away_score"]
        log.loc[idx, "home_score"] = a["home_score"]
        log.loc[idx, "home_win"] = a["home_win"]
        log.loc[idx, "correct"] = row["predicted"] == actual_predicted
        log.loc[idx, "resolved_at"] = now
        resolved_count += 1

    if resolved_count:
        _save_log(log)
    still_pending = len(pending) - resolved_count
    logger.info(f"{resolved_count}경기 결과 대조 완료 ({still_pending}경기 아직 미종료)")
    return resolved_count


def print_summary() -> None:
    log = _load_log()
    resolved = log.dropna(subset=["correct"])
    if resolved.empty:
        print("아직 대조된 예측이 없습니다.")
        return

    total = len(resolved)
    correct = int(resolved["correct"].sum())
    print(f"전체 누적: {correct}/{total} 적중 ({correct / total:.1%})")

    by_date = resolved.groupby("game_date")["correct"].agg(["sum", "count"])
    by_date["accuracy"] = (by_date["sum"] / by_date["count"]).map(lambda x: f"{x:.1%}")
    by_date = by_date.rename(columns={"sum": "적중", "count": "경기수", "accuracy": "적중률"})
    print(by_date.to_string())


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="경기 전 예측 기록 / 실제 결과 대조")
    sub = parser.add_subparsers(dest="command", required=True)

    log_p = sub.add_parser("log", help="지정 날짜(기본 오늘) 슬레이트를 예측해 기록")
    log_p.add_argument("--date", type=str, default=None, help="YYYY-MM-DD, 기본값은 오늘(미국 동부시간)")

    sub.add_parser("resolve", help="미해결 기록을 실제 결과와 대조")
    sub.add_parser("summary", help="누적 적중률 출력")

    args = parser.parse_args()
    if args.command == "log":
        log_predictions(args.date)
    elif args.command == "resolve":
        resolve_predictions()
    elif args.command == "summary":
        print_summary()


if __name__ == "__main__":
    main()
