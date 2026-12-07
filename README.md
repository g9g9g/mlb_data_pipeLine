# MLB 승부예측 - 데이터 파이프라인

MLB Stats API에서 정규시즌 경기 일정과 스코어를 수집합니다.

## 설치

```bash
pip install -r requirements.txt
```

## 실행

```bash
# 특정 시즌만 테스트
python fetch_schedule.py --season 2023
python fetch_team_stats.py --season 2023
python fetch_probable_pitchers.py --season 2023

# 전체 시즌 수집 (2015~2026)
python fetch_schedule.py
python fetch_team_stats.py
python fetch_probable_pitchers.py
```

결과는 `data/raw/schedule_{season}.parquet`, `data/raw/team_stats_{season}.parquet`, `data/raw/probable_pitchers_{season}.parquet`, `data/raw/pitcher_stats_{season}.parquet`로 저장됩니다.

## 결과 스키마

### schedule_{season}.parquet

| 컬럼 | 설명 |
|---|---|
| game_pk | 경기 고유 ID |
| season | 시즌 연도 |
| game_date | 경기 날짜 |
| home_team_id / home_team_name | 홈팀 |
| away_team_id / away_team_name | 원정팀 |
| home_score / away_score | 최종 스코어 |
| home_win | 홈팀 승리 여부 (예측 모델의 타겟 변수) |
| venue | 구장 |

### team_stats_{season}.parquet

시즌 종료 시점 팀 누적 스탯 (팀당 1행). 타격 스탯은 `bat_` 접두사, 투구 스탯은 `pit_` 접두사.

| 컬럼 | 설명 |
|---|---|
| season | 시즌 연도 |
| team_id / team_name | 팀 |
| bat_avg / bat_obp / bat_slg / bat_ops 등 | 팀 타격 스탯 |
| pit_era / pit_whip / pit_wins / pit_losses 등 | 팀 투구 스탯 |

주의: 이 스탯은 **시즌 최종 누적치**라서 그대로 쓰면 미래 정보 유출(look-ahead)이 발생한다. 예측 모델용 피처로 쓰려면 "경기 시점 이전까지의" 롤링 스탯으로 다시 계산해야 한다 (다음 단계에서 처리 예정).

### probable_pitchers_{season}.parquet

경기별 홈/원정 예상 선발투수 (경기당 1행).

| 컬럼 | 설명 |
|---|---|
| game_pk / season / game_date | 경기 식별 |
| home_team_id / home_pitcher_id / home_pitcher_name | 홈팀 예상 선발 |
| away_team_id / away_pitcher_id / away_pitcher_name | 원정팀 예상 선발 |

### pitcher_stats_{season}.parquet

투수 개인별 시즌 누적 스탯 (투수당 1행). `team_stats`와 마찬가지로 시즌 최종 누적치이므로 look-ahead 주의.

| 컬럼 | 설명 |
|---|---|
| season / pitcher_id / pitcher_name / team_id / team_name | 투수 식별 |
| era / whip / wins / losses / strikeOuts / inningsPitched 등 | 시즌 투구 스탯 |

## 대시보드 (로컬)

예측 결과, 적중 기록, 모델 보정, 팀 Elo를 브라우저에서 볼 수 있습니다.

```bash
pip install -r requirements.txt
streamlit run app.py
```

브라우저에서 http://localhost:8501 이 열립니다. `data/processed`의 parquet 파일을 읽기만 하며, 파이프라인이 파일을 갱신하면 1분 안에 화면에 반영됩니다.
접속은 이 PC에서만 가능합니다(`.streamlit/config.toml`).
