"""
MLB Stats API 요청용 공통 유틸리티.
재시도 로직과 최소한의 rate limiting을 포함한다.
"""
import io
import time
import logging

import pandas as pd
import requests
from requests.adapters import HTTPAdapter, Retry

from config import REQUEST_DELAY_SEC

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("mlb_pipeline")

_session = None


def get_session() -> requests.Session:
    """재시도 정책이 설정된 requests.Session을 반환한다 (싱글턴)."""
    global _session
    if _session is not None:
        return _session

    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    _session = session
    return session


def fetch_json(url: str, params: dict | None = None) -> dict:
    """GET 요청을 보내고 JSON을 반환한다. 실패 시 예외를 던진다."""
    session = get_session()
    response = session.get(url, params=params, timeout=15)
    response.raise_for_status()
    time.sleep(REQUEST_DELAY_SEC)
    return response.json()


def fetch_csv(url: str, params: dict | None = None) -> pd.DataFrame:
    """GET 요청을 보내고 CSV 응답을 DataFrame으로 반환한다. 실패 시 예외를 던진다."""
    session = get_session()
    response = session.get(url, params=params, timeout=15)
    response.raise_for_status()
    time.sleep(REQUEST_DELAY_SEC)
    text = response.content.decode("utf-8-sig")
    return pd.read_csv(io.StringIO(text))
