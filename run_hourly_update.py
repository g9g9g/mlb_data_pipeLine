"""
매일 자동 실행되는 파이프라인 오케스트레이터.

Windows 작업 스케줄러(schtasks)에 등록되어 매일 오전 6시(경기 종료 후) 아래 스크립트를
현재 시즌(config.END_SEASON) 기준으로 순서대로 재실행한다:
    0. track_predictions.py resolve        - 어제까지 기록해둔 예측을 실제 결과와 대조
    1. fetch_schedule.py                  - 방금 끝난 경기 결과 반영
    2. fetch_probable_pitchers.py          - 예상 선발투수 + 투수 시즌스탯
    3. fetch_team_stats.py                 - 팀 시즌스탯
    4. fetch_statcast_expected_stats.py    - xwOBA/xERA 등 기대지표
    5. fetch_team_gamelogs.py              - 팀 경기별 게임로그
    6. fetch_pitcher_gamelogs.py           - 투수 경기별 게임로그 (predict_upcoming_games.py의 SP 롤링스탯 재료)
    7. build_schedule_features.py          - 휴식일수/이동거리 재계산
    8. build_elo_ratings.py                - Elo 레이팅 재계산 (predict_upcoming_games.py 필수 의존성)
    9. build_pointintime_features.py       - model_features 재생성 (학습 데이터 갱신)
    10. fetch_game_details.py              - 날씨/라인업/불펜 (신규 완료 경기만, 증분 수집)
    11. track_predictions.py log           - 오늘 슬레이트를 예측해 predictions_log.parquet에 기록

7~9번은 predict_upcoming_games.py(경기 전 예측)가 최신 데이터를 쓰려면 반드시 필요한
파생 단계라 추가함 - 원래는 원본 raw fetch만 있었는데, 그러면 elo_ratings/model_features가
안 갱신돼서 예측이 stale한 데이터를 쓰는 버그가 있었음.

0번/11번(track_predictions.py)은 예측 기록/대조 자동화 단계(PROGRESS.md 17번). resolve를
raw fetch보다 먼저 두는 이유는 즉석에서 MLB API를 직접 조회해 대조하므로 순서 자체는 상관없지만
"어제 몫 정리 후 오늘 몫 시작"이 읽기에 자연스럽기 때문. log는 그날의 최신 Elo/투수 롤링스탯을
쓰도록 파생 단계(7~9번) 이후에 실행한다.

한 스크립트가 실패해도 나머지는 계속 진행하고, 실행 로그는 logs/hourly_update.log 에 누적된다.
"""
import logging
import os
import subprocess
import sys

from config import END_SEASON

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(SCRIPT_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "hourly_update.log"), encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("hourly_update")

# (스크립트, 추가 인자) - season 인자를 그대로 붙이면 안 되는 스크립트(build_elo_ratings.py는
# --season이 아니라 --start-season/--end-season을 쓰고 기본값이 이미 전체 시즌이라 인자 불필요)만 예외 처리.
STEPS: list[tuple[str, list[str] | None]] = [
    ("track_predictions.py", ["resolve"]),
    ("fetch_schedule.py", None),
    ("fetch_probable_pitchers.py", None),
    ("fetch_team_stats.py", None),
    ("fetch_statcast_expected_stats.py", None),
    ("fetch_team_gamelogs.py", None),
    ("fetch_pitcher_gamelogs.py", None),
    ("build_schedule_features.py", None),
    ("build_elo_ratings.py", []),
    ("build_pointintime_features.py", None),
    ("fetch_game_details.py", None),
    ("track_predictions.py", ["log"]),
]


def main():
    season = END_SEASON
    logger.info(f"===== 일별 업데이트 시작 (시즌 {season}) =====")

    for step, custom_args in STEPS:
        script_path = os.path.join(SCRIPT_DIR, step)
        args = custom_args if custom_args is not None else ["--season", str(season)]
        logger.info(f"실행: {step} {' '.join(args)}")
        result = subprocess.run(
            [sys.executable, script_path] + args,
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            logger.error(f"{step} 실패 (exit={result.returncode})\n{result.stderr[-2000:]}")
        else:
            logger.info(f"{step} 완료")

    logger.info("===== 일별 업데이트 종료 =====")


if __name__ == "__main__":
    main()
