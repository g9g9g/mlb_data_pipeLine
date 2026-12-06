"""
MLB 승부예측 프로젝트 - 공통 설정

MLB Stats API는 공식 무료 API로 인증이 필요 없습니다.
Base URL: https://statsapi.mlb.com/api/v1
문서가 따로 공개되어 있지 않아 실제 요청/응답을 보며 필드를 확인해야 합니다.
"""

MLB_API_BASE = "https://statsapi.mlb.com/api/v1"
# 경기 상세(날씨/라인업/불펜 사용) - feed/live 엔드포인트는 v1.1
MLB_GAME_FEED_BASE = "https://statsapi.mlb.com/api/v1.1"

# Baseball Savant (Statcast) - xwOBA, xERA 등 기대 지표 제공, 인증 불필요
# Statcast는 2015시즌부터 전 구장 트래킹 완료
BASEBALL_SAVANT_BASE = "https://baseballsavant.mlb.com"

# 수집할 시즌 범위
START_SEASON = 2015
END_SEASON = 2026

# MLB 정규시즌 sportId (1 = MLB)
SPORT_ID = 1

# 요청 간 최소 대기 시간 (초) - 공식 API지만 예의상 rate limit
REQUEST_DELAY_SEC = 0.3

# 데이터 저장 경로
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
