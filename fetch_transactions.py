"""
MLB Stats API에서 로스터 트랜잭션 중 부상자명단(IL) 관련 항목만 수집한다.

/transactions 엔드포인트는 트레이드/DFA/콜업 등 모든 로스터 이동을 typeCode="SC"
(Status Change) 하나로 뭉쳐서 반환하므로, description 텍스트에 "injured list"가
포함된 행만 걸러내고 동사(placed/activated/transferred)로 IL 인원수 증감(net_delta)을
파싱한다.
  - placed on the N-day injured list           -> +1 (신규 IL행)
  - activated/reinstated from the injured list  -> -1 (IL 복귀)
  - transferred from the X-day IL to the Y-day IL -> 0 (이미 IL, 등급만 변경)
effectiveDate는 retroactive 표기(예: "retroactive to March 31")를 이미 반영한 값이라
point-in-time 재구성에는 date 대신 effectiveDate를 쓴다.

사용법:
    python fetch_transactions.py                 # config.py에 정의된 전체 시즌 수집
    python fetch_transactions.py --season 2023    # 특정 시즌만 수집

결과는 data/raw/transactions_{season}.parquet 로 저장된다 (IL 관련 트랜잭션만, 1건당 1행).
시즌 시작 전 스프링캠프에서 발생한 IL 이동도 시즌 개막일 상태에 영향을 주므로
TRANSACTION_LOOKBACK_DAYS만큼 시즌 첫 경기 이전부터 조회한다.
"""
import argparse
import os
import re

import pandas as pd

from config import MLB_API_BASE, RAW_DIR, START_SEASON, END_SEASON
from utils import fetch_json, logger

TRANSACTION_LOOKBACK_DAYS = 30

_ACTION_DELTA = {
    "placed": 1,
    "activated": -1,
    "reinstated": -1,
    "transferred": 0,
}
_ACTION_PATTERN = re.compile(r"\b(placed|activated|reinstated|transferred)\b")


def _season_date_range(season: int) -> tuple[str, str]:
    sched = pd.read_parquet(os.path.join(RAW_DIR, f"schedule_{season}.parquet"), columns=["game_date"])
    start = pd.to_datetime(sched["game_date"].min()) - pd.Timedelta(days=TRANSACTION_LOOKBACK_DAYS)
    end = pd.to_datetime(sched["game_date"].max())
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def _parse_action(description: str) -> tuple[str | None, int]:
    match = _ACTION_PATTERN.search(description.lower())
    if not match:
        return None, 0
    action = match.group(1)
    return action, _ACTION_DELTA[action]


def fetch_season_transactions(season: int) -> pd.DataFrame:
    start_date, end_date = _season_date_range(season)
    logger.info(f"{season} 시즌: 트랜잭션 수집 시작 ({start_date} ~ {end_date})")

    url = f"{MLB_API_BASE}/transactions"
    payload = fetch_json(url, params={"startDate": start_date, "endDate": end_date, "sportId": 1})

    rows = []
    for tx in payload.get("transactions", []):
        description = tx.get("description") or ""
        if "injured list" not in description.lower():
            continue
        person = tx.get("person") or {}
        to_team = tx.get("toTeam") or {}
        if "id" not in person or "id" not in to_team:
            continue
        action, net_delta = _parse_action(description)
        if action is None:
            logger.warning(f"{season} 시즌: IL 트랜잭션 동사 파싱 실패, 건너뜀: {description!r}")
            continue
        rows.append({
            "transaction_id": tx.get("id"),
            "person_id": person["id"],
            "player_name": person.get("fullName"),
            "team_id": to_team["id"],
            "team_name": to_team.get("name"),
            "date": tx.get("date"),
            "effective_date": tx.get("effectiveDate") or tx.get("date"),
            "action": action,
            "net_delta": net_delta,
            "description": description,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["transaction_id", "person_id"])
    df["season"] = season

    # effectiveDate는 retroactive 표기를 반영해 date보다 앞설 수는 있지만(정상),
    # 드물게 date보다 뒤인 오염 데이터가 섞여 있음(MLB API 자체 데이터 품질 이슈,
    # 시즌별로 1~4% 발생 확인). 그런 경우 date로 대체한다.
    eff = pd.to_datetime(df["effective_date"])
    dat = pd.to_datetime(df["date"])
    bad = eff > dat
    if bad.any():
        logger.warning(f"{season} 시즌: effective_date > date인 오염 행 {bad.sum()}건, date로 대체")
        df.loc[bad, "effective_date"] = df.loc[bad, "date"]
    logger.info(f"{season} 시즌: IL 트랜잭션 {len(df)}건 수집 완료")
    return df


def save_season(df: pd.DataFrame, season: int) -> str:
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"transactions_{season}.parquet")
    df.to_parquet(path, index=False)
    logger.info(f"저장 완료: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="MLB IL 관련 로스터 트랜잭션 수집")
    parser.add_argument("--season", type=int, default=None, help="특정 시즌만 수집 (예: 2023)")
    args = parser.parse_args()

    seasons = [args.season] if args.season else range(START_SEASON, END_SEASON + 1)

    for season in seasons:
        schedule_path = os.path.join(RAW_DIR, f"schedule_{season}.parquet")
        if not os.path.exists(schedule_path):
            logger.warning(f"{season} 시즌: schedule 파일 없음, 건너뜀")
            continue
        df = fetch_season_transactions(season)
        if not df.empty:
            save_season(df, season)


if __name__ == "__main__":
    main()
