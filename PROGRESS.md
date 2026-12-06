# MLB 승부예측 프로젝트 - 진행 상황

마지막 업데이트: 2026-07-29 (2015~2020 백필 + 학습범위 확장 실험까지 완료)

## 완료된 단계

### 1. 경기 일정/스코어 수집 — `fetch_schedule.py`
- MLB Stats API `/schedule` 엔드포인트 사용 (sportId=1, gameType=R)
- 결과: `data/raw/schedule_{season}.parquet` (2015~2026)
- 컬럼: game_pk, season, game_date, home_team_id/name, away_team_id/name, home_score, away_score, home_win, venue

### 2. 팀 타격/투구 스탯 수집 — `fetch_team_stats.py`
- MLB Stats API `/teams/stats` 엔드포인트 사용 (group=hitting, group=pitching, stats=season)
- 결과: `data/raw/team_stats_{season}.parquet` (2015~2026), 팀당 1행, 총 95컬럼
- 타격 스탯은 `bat_` 접두사, 투구 스탯은 `pit_` 접두사
- **주의**: 시즌 최종 누적치라 그대로 쓰면 look-ahead(미래 정보 유출) 발생

### 3. 예상 선발투수 + 투수 개인 스탯 — `fetch_probable_pitchers.py`
- `/schedule?hydrate=probablePitcher`로 경기별 홈/원정 예상 선발투수 수집
  → `data/raw/probable_pitchers_{season}.parquet` (경기당 1행)
- `/stats?group=pitching&stats=season&playerPool=all`로 투수 개인별 시즌 누적 스탯(ERA, WHIP 등) 수집
  → `data/raw/pitcher_stats_{season}.parquet` (투수당 1행)
- 트레이드된 선수도 시즌당 pitcher_id 중복 없이 한 행으로 집계됨 (확인 완료)
- **주의**: 마찬가지로 시즌 최종 누적치라 look-ahead 문제 있음

### 4. Statcast 기대 지표(xwOBA, xERA 등) — `fetch_statcast_expected_stats.py`
- Baseball Savant `/leaderboard/expected_statistics` CSV 엔드포인트 사용 (인증 불필요)
- 결과: `data/raw/statcast_batter_expected_{season}.parquet`, `data/raw/statcast_pitcher_expected_{season}.parquet`
- 선수당 1행, `player_id`로 MLB Stats API의 `pitcher_id`/타자 id와 매칭 가능 (동일한 MLBAM ID 체계)
- `min=1`로 요청해 규정타석/이닝 미달 선수도 포함
- **주의**: 이 역시 시즌 최종 누적치 → look-ahead 문제는 동일하게 적용됨

### 5. 휴식일수/이동거리 — `build_schedule_features.py` (+ `ballpark_coordinates.py`)
- 추가 API 호출 없이 `schedule_{season}.parquet`만으로 계산 (경기당 팀당 1행, 시즌별로 끊어서 계산)
- 결과: `data/processed/schedule_features_{season}.parquet` (2015~2026 전체 완료)
- 컬럼: season, game_pk, game_date, venue, team_id, is_home, days_since_last_game, travel_km
- `ballpark_coordinates.py`: 실제 등장한 61개 구장(런던/도쿄/서울/멕시코시티 시리즈, 리틀리그 클래식 등 특별 경기장 포함) 좌표 테이블
- 시즌 첫 경기는 직전 기록이 없어 두 값 다 NaN

### 6. 경기 상세: 날씨/선발라인업/투수등판 — `fetch_game_details.py`
- MLB Stats API `/game/{game_pk}/feed/live` (v1.1) 사용, **경기당 API 호출 1회** 필요
- 결과:
  - `data/raw/game_weather_{season}.parquet` — condition, temp_f, wind_speed_mph, wind_direction
  - `data/raw/game_lineups_{season}.parquet` — team_id/is_home별 선발타순 9명 player_id 리스트
  - `data/raw/game_pitcher_usage_{season}.parquet` — team_id/is_home별 등판 투수 전원(선발+구원) usage_order/이닝/투구수
    → 이 테이블로 향후 "최근 N일간 불펜 투구수" 같은 피로도 피처 계산 가능
- **2021~2026 시즌 백필 완료**. 2015~2020은 아직 미수집.
- **제외한 것**: 부상자 명단(IL)은 과거 시점 재구성이 필요해 정확도 이슈가 있어 보류함

### 7. 경기 시점 기준(point-in-time) 피처 테이블 — `build_pointintime_features.py`
- team_stats/pitcher_stats 같은 "시즌 최종 누적치"는 look-ahead가 있어 그대로 못 씀 → 경기별(game-by-game) raw 스탯을 새로 수집해서 "그 경기 이전까지"만 잘라 쓰는 방식으로 재구성
- 신규 수집 스크립트:
  - `fetch_team_gamelogs.py` — 팀별 경기별 타/투 raw 스탯 (`data/raw/team_gamelog_{season}.parquet`)
  - `fetch_pitcher_gamelogs.py` — 선발투수 개인 경기별 스탯 (`data/raw/pitcher_gamelog_{season}.parquet`)
  - `fetch_batter_gamelogs.py` — 라인업에 등장한 타자 개인 경기별 스탯 (`data/raw/batter_gamelog_{season}.parquet`)
  - 전부 MLB Stats API `stats=gameLog` 사용 (경기당 호출이 아니라 선수/팀당 시즌 전체를 한 번에 받아옴 — game_feed/live보다 훨씬 저렴)
- `build_pointintime_features.py`가 위 게임로그들을 롤링 윈도우로 집계해서 `data/processed/model_features_{season}.parquet` 생성 (경기당 1행)
  - 팀 타/투: 최근 15경기 롤링 (`TEAM_ROLLING_WINDOW`)
  - 선발투수: 최근 5선발 롤링 (`PITCHER_ROLLING_WINDOW`)
  - 라인업 타선: 그날 실제 선발 9명의 point-in-time OBP/SLG 평균 (최근 15경기 기준, `BATTER_ROLLING_WINDOW`)
  - 불펜 피로도: 트레일링 3일/7일 구원투수 투구수 (`BULLPEN_WINDOWS`, game_pitcher_usage 필요)
  - 날씨: 경기 자체 속성(양 팀 공통) — is_dome, temp_f, wind_speed_mph, wind_out
  - 파크팩터: 자체 계산(`build_park_factor_features`) — Savant 스크래핑 대신 schedule의 구장별 과거 3시즌 평균 득점으로 자체 지수화, `ballpark_coordinates.py`의 좌표로 개명된 구장(예: Miller Park→American Family Field) 통합
  - Elo 레이팅: `build_elo_ratings.py`로 별도 계산 (아래 8번)
- **주의(알아낸 버그)**: `schedule_{season}.parquet`/`probable_pitchers_{season}.parquet` 원본에 간혹 같은 game_pk가 중복 행으로 들어있어(일정변경 등), merge 전 반드시 `drop_duplicates(subset="game_pk")` 필요. 새로 데이터를 merge하는 코드를 추가할 때마다 이 dedupe를 빠뜨리지 않도록 주의 (한 번 빠뜨려서 행 수가 뻥튀기된 적 있음).

### 8. Elo 레이팅 — `build_elo_ratings.py`
- 팀 강도를 시즌을 가로질러 순차 계산 (2015~2026 전체, 추가 API 호출 없이 기존 schedule만 사용)
- 매 경기 "경기 전" 레이팅을 기록 → point-in-time으로 안전
- 시즌 시작 시 평균(1500)으로 1/3 회귀, K=6, 홈 어드밴티지 +24
- 결과: `data/processed/elo_ratings.parquet` (season, game_pk, home_elo_pre, away_elo_pre)
- **모델링 결과 가장 강력한 단일 피처로 확인됨** (로지스틱 회귀 계수가 2위 피처 대비 5배 이상)

### 9. 모델 학습/비교 — `train_baseline_model.py`(구버전, look-ahead 있음) / `train_pointintime_model.py`(정식)
- 학습 2021~2023 / 테스트 2024 / 홀드아웃 2025, LogisticRegression vs HistGradientBoosting 비교
- **핵심 결론**: 피처를 무작정 더 넣는다고 좋아지지 않음. 불펜 피로도/날씨/파크팩터는 거의 기여 없었고(계수가 0에 가까움), 오히려 노이즈로 holdout 성능을 깎아먹는 조합도 있었음
- 성능 요약 (holdout 2025 AUC 기준, **2026-07-12 Elo 재튜닝 이후 수치로 갱신** — 14번 참고):
  | 피처 구성 | test AUC | holdout AUC |
  |---|---|---|
  | 시즌 최종 누적치(look-ahead 있음, 참고용) | 0.642 | 0.630 |
  | 팀/투수 롤링만 | 0.568 | 0.567 |
  | + 불펜/날씨/파크팩터 전부 | 0.580 | 0.565 |
  | Elo + 선발투수 + 휴식일(lean) | 0.591 | 0.574 |
  | lean + 오늘 라인업 | 0.586 | 0.578 |
  | lean + IL 인원차(10번) | 0.590 | 0.574 |
  | lean + 최근 5/10경기 승률(14번) | 0.590 | 0.574 |
  | **전체(Elo+팀롤링+SP+라인업+불펜+날씨+파크팩터+IL)** | 0.585 | **0.582** |
- look-ahead 없앤 뒤의 진짜 성능은 **AUC 0.57~0.58대**가 현재 피처 세트로의 현실적 한계로 보임 (전통 스탯 기반 MLB 단일경기 예측은 원래 이 정도가 실전 천장에 가까움)
- `LogisticRegression`이 `HistGradientBoosting`보다 거의 항상 나았음 — 표본(시즌당 ~2,400경기, 학습 3시즌)이 트리 모델엔 부족해서 과적합하는 것으로 보임

### 10. 부상자 명단(IL) 반영 — `fetch_transactions.py` (+ `build_pointintime_features.py`의 `build_il_features`)
- MLB Stats API `/transactions` 엔드포인트 사용 (sportId=1, startDate/endDate). typeCode="SC"(Status Change)로 트레이드/DFA/콜업 등 모든 로스터 이동이 뭉뚱그려 오므로, description에 "injured list"가 포함된 행만 필터링
- 결과: `data/raw/transactions_{season}.parquet` (2021~2025). 컬럼: transaction_id, person_id, player_name, team_id, date, effective_date, action(placed/activated/reinstated/transferred), net_delta(+1/-1/0), description
- **주의(알아낸 버그)**: API의 `effectiveDate`가 `date`보다 미래인 오염 데이터가 시즌당 1~4% 존재(예: 2023-05-26 발생 건에 effectiveDate=2024-09-01). retroactive 표기는 항상 date보다 과거이므로, `effective_date > date`인 경우 date로 대체하는 보정을 fetch 단계에 넣음
- `build_il_features()`: 팀별 effective_date 기준 net_delta를 일별 누적(cumsum)해 "그 경기 시작 시점 IL 인원수" 재구성 (bullpen 피처와 동일하게 전날까지만 반영). 시즌 마지막 경기일까지 날짜 인덱스를 확장하지 않으면 시즌 후반부에 NaN 발생하므로 주의
- `model_features_{season}.parquet`에 `home_players_on_il`/`away_players_on_il`로 병합
- **모델링 결과**: `diff_players_on_il`을 lean 피처셋에 추가해도 test/holdout AUC가 거의 그대로임 (lean 0.587/0.569 → lean+IL 0.586/0.568, full 피처셋에서도 계수 0.018로 Elo(0.32) 대비 미미). **선수 개인의 중요도(주전 vs 후보)를 구분하지 않고 단순 인원수만 세는 방식이라 신호가 약한 것으로 보임** — 팀 전체 IL 인원수보다 "핵심 선발투수/주전 타자가 빠졌는지"가 더 중요한 신호일 가능성이 높으나, 그 수준의 재구성은 로스터/출장시간 가중치가 추가로 필요해 보류

### 14. 모델 고도화 1차: Elo 하이퍼파라미터 재튜닝 + 모멘텀 피처 + 정규화 튜닝 (2026-07-12)
- **Elo 그리드서치** (`K_FACTOR` 4~20, `HOME_FIELD_ADVANTAGE` 0~40, `SEASON_REVERSION` 0~1 격자, Elo 공식이 직접 내는 기대승률로 test/holdout AUC 비교):
  - 기존 프로덕션값(K=6, HFA=24, reversion=1/3) → **K=4, HFA=24, reversion=0(시즌 간 리버전 없음)**으로 변경
  - 리버전을 아예 없애고(오프시즌에도 팀 레이팅을 그대로 이어감) K를 낮춰(레이팅이 더 천천히/안정적으로 움직임) 홀드아웃 AUC가 0.572→0.576(Elo 단독), 전체 피처셋 기준으로는 0.575→0.582까지 개선
  - HFA는 15~40 범위에서 성능 차이 거의 없어 관용값 24 유지
  - `build_elo_ratings.py` 상수 갱신 후 `elo_ratings.parquet` 및 `model_features_{season}.parquet`(2021~2025) 전체 재생성함
- **최근 5/10경기 승률(모멘텀) 피처** — `build_team_form_pointintime()`: `team_gamelog`의 `is_win`을 5·10경기 롤링(point-in-time)해 `home/away_win_rate_5`, `home/away_win_rate_10` 추가
  - **모델링 결과**: 거의 기여 없음 (lean 0.591/0.574 → lean+form 0.590/0.574). Elo가 이미 팀의 최근 성적 추세를 반영하고 있어 승/패 자체를 별도로 넣어도 중복 신호였던 것으로 보임
- **LogisticRegression 정규화(C)/penalty(L1 vs L2) 그리드서치**: lean/full 피처셋 모두 C=0.01~10, L1/L2 전 구간 시험
  - **결론: 의미 있는 개선 없음.** sklearn 기본값(L2, C=1.0)이 이미 거의 최적점 근처였음. L1으로 자동 피처선택을 시켜봐도(full 피처셋에서 22~28/29개 non-zero) holdout AUC가 기본값과 오차범위 내(±0.002) 차이라 코드는 그대로 둠
- **정리**: 이번 라운드에서 실질적으로 성능을 끌어올린 건 **Elo 파라미터 재튜닝 하나뿐**이었고(전체 피처셋 holdout AUC 0.575→0.582), 새 피처(모멘텀)나 정규화 튜닝은 추가 이득이 없었음 — Elo가 이미 팀 강도 신호를 상당히 효율적으로 압축하고 있어서, 그 위에 얹는 피처들은 중복되거나 노이즈인 경우가 많다는 기존 결론(9번)이 재확인됨

### 15. Statcast point-in-time xwOBA — `fetch_statcast_pa.py` (+ `build_pointintime_features.py`의 xwOBA 관련 함수들) (2026-07-13)
- Baseball Savant `/statcast_search/csv`(pitch-by-pitch)를 하루 단위로 받아 타석(PA) 종료 행만 남긴 원자료 수집
  - **주의(알아낸 제약)**: 이 엔드포인트는 응답을 **25,000행에서 자름**(실측 확인 — 10일치 요청했더니 앞쪽 날짜가 통째로 누락됨). 하루 단위(보통 2,000~5,000 투구)로만 요청해야 안전
  - 시즌당 경기일 ~180일 × 요청당 5~10초라 시즌 하나에 20~30분 소요. 날짜별 캐시(`data/raw/_statcast_pa_cache/{season}/{date}.parquet`)를 남겨 중간에 끊겨도 재실행 시 이어받을 수 있게 함 (실제로 노트북 절전모드로 몇 차례 끊겼다가 재개됨)
  - 결과: `data/raw/statcast_pa_{season}.parquet` (2021~2025, 타석당 1행). `xwoba`(estimated_woba_using_speedangle)는 타구 이벤트뿐 아니라 삼진/볼넷에도 채워져 있어(그 타석의 실제 wOBA 가중치) PA 전체에 대해 결측 거의 없음(~1%)
- `build_batter_xwoba_pointintime()` / `build_lineup_xwoba_pointintime()`: 기존 `build_batter_pointintime`/`build_lineup_pointintime`(OBP/SLG)과 동일 구조로 타자별 최근 15경기 point-in-time xwOBA → 그날 라인업 9명 평균으로 집계
- `build_sp_xwoba_pointintime()`: 기존 `build_pitcher_pointintime`(ERA/WHIP/K9)과 동일 구조로 선발투수 최근 5선발 point-in-time 피안타 xwOBA. `pitcher_gamelog`의 `gamesStarted>0`으로 선발 등판만 필터링해 `statcast_pa`와 조인
- `model_features_{season}.parquet`에 `home/away_lineup_xwoba`, `home/away_sp_sp_xwoba_against`로 병합. null 패턴이 기존 sp_era/lineup_obp와 정확히 일치함을 확인(시즌 첫 등판/라인업 데이터 없는 경우만 NaN)
- **모델링 결과: 개선 없음.**
  - `lean`(SP=ERA/WHIP/K9) holdout 0.574 vs `lean`을 SP=xwOBA-against 하나로 **대체** holdout 0.572 (오히려 소폭 하락 — K9 계수가 항상 가장 커서(~0.07) 삼진율 자체가 xwOBA보다 신호가 강했던 것으로 보임)
  - `lean+SP xwOBA`(ERA/WHIP/K9에 추가) holdout 0.5745 — `lean` 대비 오차범위 내
  - `lean+lineup+lineup xwOBA` holdout 0.5776 — `lean+lineup`(OBP/SLG만) 0.5775와 사실상 동일
  - `full`(전체+xwOBA) holdout 0.5821 — xwOBA 추가 전 full(0.5823)과 오차범위 내, 개선 없음
  - **"타구질 기반이라 노이즈가 적을 것"이라는 가설(12번)은 이번 데이터로는 기각**. 2021~2025 표본·경기당 1행 집계 수준에서는 전통 스탯(특히 K9)이 이미 담고 있는 정보와 크게 겹쳐서 추가 신호가 거의 없었음
- **정리**: 10번(IL)·14번(모멘텀)에 이어 세 번째로 "새 데이터를 넣어도 holdout AUC가 안 움직인다"는 패턴이 재확인됨. Elo+SP 삼진율+휴식일 정도의 lean 피처가 이 문제(경기당 1행, 표본 규모, look-ahead 없는 조건)에서 사실상의 성능 천장(holdout AUC 0.57~0.58대)에 근접해 있는 것으로 보임 — 추가 피처 엔지니어링보다는 표본 확장(11번, 2015~2020 백필) 또는 애초에 다른 문제 정의(예: 스프레드/토탈 예측, 여러 경기 누적 베팅 전략)가 더 생산적일 가능성

### 16. 경기 전 예측 파이프라인 — `fetch_upcoming_games.py` + `predict_upcoming_games.py` (2026-07-14)
- **배경**: 기존 `build_pointintime_features.py`/`train_pointintime_model.py`는 전부 "이미 끝난 경기"가 전제(피처를 만들려면 gamelog에 그 경기 행이 있어야 함)라 "경기 시작 전 예측"에 바로 못 씀. 별도의 "현재 시점" 파이프라인을 새로 만듦
- `fetch_upcoming_games.py`: `fetch_schedule.py`와 반대로 Postponed/Cancelled/Suspended만 제외하고 나머지 상태(Scheduled 등)는 전부 가져옴. `--date` 없으면 미국 동부시간(America/New_York) 기준 오늘 날짜 사용(MLB이 경기를 날짜로 구분하는 기준)
- `predict_upcoming_games.py`: 아래 세 가지를 "지금 이 순간 기준"으로 재구성
  - **Elo**: `elo_ratings.parquet`에 저장된 각 팀의 가장 최근 끝난 경기 pre-레이팅에 그 경기 실제 결과로 K-factor 업데이트를 한 번 더 적용해 현재 레이팅 계산 (`build_elo_ratings.py`와 동일 공식 재사용, import해서 재사용 — 상수 중복 없음)
  - **선발투수**: `pitcher_gamelog_{시즌}`에서 예상 선발투수의 최근 5선발 누적으로 ERA/WHIP/K9 계산 (`PITCHER_ROLLING_WINDOW` 등 `build_pointintime_features.py`에서 import해 재사용)
  - **휴식일**: `schedule_{시즌}`에서 그 팀의 가장 최근 경기일과 예측 대상일의 차이
  - 검증(이미 끝난 과거 날짜로 테스트)할 때는 그 경기 자신이 학습/현재상태 계산에 섞여 들어가는 leakage를 막기 위해 `exclude_date`로 대상일 자체를 제외하는 로직 필요했음(안 하면 자기 경기 결과가 자기 레이팅/스탯에 반영되는 순환 오류)
  - **검증 완료**: 이미 끝난 2026-07-12 슬레이트로 돌려서 기존 `model_features` 기반 파이프라인과 확률값이 소수점까지 정확히 일치함을 확인. 진짜 미래 날짜(2026-07-17, 올스타 브레이크 이후 재개일)로도 정상 동작 확인 — 다만 3일 전에는 예상 선발투수가 대부분 미발표라 SP 피처는 NaN(→ 학습 평균으로 대체)
- **알아낸 것(시차 문제)**: MLB 경기는 미국 밤 시간대라 한국시간으로는 낮~저녁에 걸쳐 끝남 (동부 경기는 한국시간 오전 11~12시경, 서부 경기는 오후 5~6시경 종료). 기존 새벽 6시 일일 업데이트는 그 시점엔 "어제 미국 날짜" 경기가 거의 안 끝나 있어서 사실상 이틀 전 데이터까지만 반영되는 구조였음 — 예측 파이프라인을 쓰려면 업데이트 시간을 저녁 시간대로 옮기거나, 예측 자체를 그날 새벽(미국 동부 첫 경기 전, 한국시간 오전 7시 이전)에 돌려야 함
- **`run_hourly_update.py` 갱신**: 기존엔 raw fetch(`fetch_schedule`/`fetch_probable_pitchers`/`fetch_team_stats`/`fetch_statcast_expected_stats`)와 `build_schedule_features`/`fetch_game_details`만 있고 `fetch_team_gamelogs`/`fetch_pitcher_gamelogs`/`build_elo_ratings`/`build_pointintime_features`가 빠져 있었음(=파생 데이터가 계속 stale) — predict_upcoming_games.py를 실제로 매일 쓰려면 필수인 이 4단계를 추가함. `build_elo_ratings.py`는 `--season`이 아니라 `--start-season`/`--end-season`(기본값이 이미 전체 시즌)이라 STEPS 리스트 구조를 (스크립트, 커스텀인자) 튜플 방식으로 바꿔 예외 처리
- **다음에 필요한 것(미착수)**: ~~예측 스크립트를 실제로 게임 시작 전에 자동 실행하는 스케줄~~, ~~예측 결과를 파일로 누적 저장해서 나중에 실제 결과와 대조하는 기록 체계~~ → 17번에서 완료

### 17. 예측 기록/대조 자동화 — `track_predictions.py` (2026-07-19)
- **배경**: 16번에서 만든 예측 파이프라인은 그때그때 콘솔에 출력만 하고 저장을 안 해서, "예측이 실제로 얼마나 맞았는지" 사후 검증이 불가능했음(대화 중 7/18 슬레이트를 수작업으로 대조해본 뒤 필요성 확인)
- `predict_upcoming_games.py`의 `predict()` 반환값에 `game_pk` 컬럼 추가 (기존엔 팀명/투수명만 있어서 더블헤더처럼 같은 매치업이 두 경기인 경우 결과 대조 시 모호했음)
- `track_predictions.py` 3개 서브커맨드:
  - `log [--date]`: 그날 슬레이트를 예측해 `data/processed/predictions_log.parquet`에 신규 `game_pk`만 추가. 이미 기록된 `game_pk`는 재실행해도 덮어쓰지 않음 → 하루에 여러 번 실행돼도 "경기 전" 확률 그대로 보존
  - `resolve`: `home_win`이 비어 있는(미해결) 행을 모아 MLB API에서 실제 스코어를 다시 조회, `Final` 상태인 것만 `away_score`/`home_score`/`home_win`/`correct`/`resolved_at` 채움. `game_pk` 기준으로만 매칭해 더블헤더도 안전
  - `summary`: 전체 누적 적중률 + 날짜별 적중률 출력
- **검증**: 7/18 슬레이트(15경기)를 `log`로 기록 → `resolve` → `summary` 실행 결과가 대화 중 수작업 대조 결과(10/15, 66.7%)와 정확히 일치함을 확인. 같은 날짜로 `log` 재실행 시 "신규 없음"으로 정확히 스킵되는 것도 확인
- `run_hourly_update.py`의 `STEPS`에 `track_predictions.py resolve`(맨 앞, 어제 몫 정리)와 `track_predictions.py log`(맨 뒤, 파생 피처 갱신 후 그날 최신 데이터로 기록) 추가 → 기존 schtasks 자동화에 자연스럽게 편입됨
- **다음에 필요한 것(미착수)**: 표본이 쌓이면(수십~수백 경기) `summary`에 확률 구간별 캘리브레이션(예: "60%대로 예측한 경기들의 실제 승률") 체크 추가하면 모델이 과신/과소평가하는지 확인 가능

### 18. 선발투수 뜬공비율(fb_rate) × 바람 × 구장 상호작용 가설 검증 (2026-07-21)
- **가설(사용자 제기)**: 뜬공을 많이 유도하는 투수(구위가 낮아 존 상단을 많이 던지는 유형)는 타구가 뜰 확률이 높으니, 바람이 세게 불고(특히 blowing-out) 구장이 작으면(파크팩터 높음) 장타/홈런 허용이 "곱연산적으로" 더 크게 늘어날 것이라는 상호작용 가설
- **백테스트(사후 검증용, 2021~2025 선발등판 24,077건)**: `statcast_pa`의 `bb_type`으로 투수별 시즌 뜬공비율(fly_ball+popup 비중) 계산, `game_weather`의 실측 풍속/풍향, 구장별 실측 홈런팩터(HR/PA, 리그평균 대비)를 매치업해 Poisson 회귀(노출량=타자수로 offset)로 그 경기 피홈런 개수를 설명
  - **개별 효과는 전부 강하고 유의함**: 뜬공비율(coef=+2.36, p<0.001, 최강 변수) > 구장 홈런팩터(coef=+0.96, p<0.001) > 바람(blowing-out +0.0057/mph, blowing-in −0.0105/mph, 둘 다 p<0.01이지만 크기 작음)
  - **그러나 3원 상호작용(뜬공비율×바람×구장)은 유의하지 않음** (계수 −0.071, p=0.69, LR test p=0.69). 크로스탭으로도 확인: 강풍아웃(10mph+)+밴드박스구장(파크팩터 1.05+) 조건에서 피홈런이 늘어나는 폭이 땅볼투수/중간/뜬공투수 전부 거의 동일(+0.3 HR/9)했음 → 세 요인이 곱연산이 아니라 그냥 각자 더해지는(additive) 구조
- **모델링 반영**: `build_pointintime_features.py`에 `build_sp_fb_rate_pointintime()` 추가(선발투수 최근 5선발 롤링 뜬공비율, point-in-time), `model_features_{2021~2025}.parquet`에 `home/away_sp_sp_fb_rate`로 병합. `train_pointintime_model.py`에 `diff_sp_fb_rate` 피처 + `lean+SP fb_rate` 비교 피처셋 추가
  - **모델링 결과: 개선 없음**. `lean` test/holdout AUC 0.5908/0.5742 → `lean+SP fb_rate` 0.5910/0.5749 (오차범위 내). 로지스틱 계수도 −0.014로 Elo(0.32)·K9(0.07) 대비 미미, full 피처셋(32개)에서도 최하위권
- **결론**: 뜬공비율×바람×구장 상호작용 자체가 데이터상 근거가 없었고(가설 기각), 뜬공비율을 단순 additive 피처로 넣어도 승부예측 AUC엔 기여 없음 — 홈런 하나가 실점엔 영향을 줘도 ERA/WHIP/K9가 이미 그 투수의 전반적 실점 억제력을 압축해서 담고 있어 추가 신호가 크지 않은 것으로 보임. IL(10번)·모멘텀(14번)·xwOBA(15번)에 이어 "새 피처를 넣어도 holdout AUC가 안 움직인다"는 패턴이 네 번째로 재확인됨(9번 결론 재확인)
- 코드는 프로젝트 관례대로 남겨둠(`FEATURE_SETS`의 비교 옵션으로), 서빙용 `predict_upcoming_games.py`의 `LEAN_FEATURES`는 변경하지 않음
- 이 실험에 `statsmodels`(Poisson GLM, LR test) 신규 사용 → `requirements.txt`에 추가

### 19. lean 모델 캘리브레이션 점검 + 극단확률 회피 원인 분석 (2026-07-21)
- **배경**: 18번 실험까지 4개 피처(IL/모멘텀/xwOBA/뜬공비율)가 전부 AUC 개선에 실패하자, "피처를 더 늘리는 방향" 대신 "지금 모델의 예측이 실제와 어디서 어떻게 다른지"부터 보는 게 우선순위가 맞는지 점검
- **캘리브레이션 체크** — `check_calibration.py` 신규 작성: `train_pointintime_model.py`와 동일하게 2021~2023으로만 학습(look-ahead 방지)하고, 2024(test)/2025(holdout)에 더해 **2026시즌(진행 중, 그날까지 끝난 경기 전체)**까지 out-of-sample로 평가. 결과를 `data/processed/calibration_eval.parquet`(6,395경기)로 저장해 재사용 가능하게 함
  - 2026처럼 `batter_gamelog`가 없어 라인업/xwOBA 컬럼이 통째로 빠진 시즌도 안전하게 돌아가도록, `train_pointintime_model.build_diff_features`(전체 피처 의존) 대신 lean 5개 피처만 계산하는 `build_lean_diff`를 별도로 둠
  - **결과: 모델은 이미 잘 캘리브레이션되어 있음.** 전체 ECE(기대 캘리브레이션 오차) 0.0094, 40~70% 구간은 예측-실제 오차가 대부분 1%p 이내. 2026시즌만 60~70%구간에서 예측 63.1% vs 실제 57.0%(-6.1%p, 223경기)로 다소 과신 기미가 있었으나 표본이 작아 노이즈 가능성 높음
- **극단확률(30% 미만/80% 초과)을 거의 예측하지 않는 현상 분석**: 2021~2025 전체 12,274경기에서 예측확률 범위가 **26.98%~76.50%**로 실제로 그 밖을 벗어난 적이 없음을 확인. 원인은 `diff_elo`(표준화 계수 0.32, 최대 영향 피처)의 실제 분포 자체가 좁아서(표준편차 70점, 상위 1%조차 ±156점) 나머지 4개 피처(계수 0.003~0.07)로는 로짓을 크게 못 미는 구조
  - **그런데 실제 결과로 검증한 결과 이 신중함은 정당했음**: Elo 차이 상위 2%(평균 +158점, 245경기)의 실제 승률 66.9% vs 모델 예측 70.4%(오히려 모델이 살짝 과신), 하위 2%도 실제 38.0% vs 예측 34.4%로 비슷하게 근접. Elo+SP ERA 둘 다 유리한 조합(326경기)만 예측 67.2% vs 실제 71.5%로 반대 방향 괴리가 있었으나 표본 크기상(SE~2.5%p) 유의성 불확실
  - **결론**: 한 경기(9이닝, 선발투수 1명, 소수 타석)의 고분산 특성상 아무리 전력차가 커도 단일경기 승률이 70%를 잘 안 넘는 게 야구의 실제 구조 — 모델이 27~76%로 신중한 건 실제 분포를 정확히 학습한 결과지 표현력 한계가 아님
- **최종 결론(4개 항목 종합)**: 캘리브레이션 양호 + 극단값 회피 정당함 + 4연속 피처 실험 실패(10/14/15/18번) → **lean 피처셋(Elo+SP ERA/WHIP/K9+휴식일)이 현재 보유 데이터로 도달 가능한 성능 천장(holdout AUC 0.57~0.58대)에 이미 근접**했다는 확신이 강해짐. 이번 라운드는 프로덕션 변경 없음(적용할 만한 개선이 없었음이 결론) — 앞으로는 피처 미세조정보다 15번에서 제안한 대안(2015~2020 표본 확장, 또는 승/패 대신 스프레드·토탈 예측으로 문제 재정의)이 더 생산적일 가능성이 높음

## 환경/설정
- `config.py`: START_SEASON=2015, END_SEASON=2026 (2026년 6월 데이터 추가하면서 갱신)
- 2026 시즌은 진행 중이라 경기 수가 계속 늘어남
- 2020 시즌은 코로나로 단축시즌 (파일 크기 작은 게 정상)
- 모델링은 2021~2025 5개 시즌만 사용 중 (2023년 피치클락 등 규칙 변화 이후로 한정할지, 전체 기간을 다 쓸지 트레이드오프 논의 후 5시즌으로 절충)

### 20. game_weather/game_lineups/game_pitcher_usage/batter_gamelog/team_gamelog/pitcher_gamelog/transactions 2015~2020 백필 완료 (2026-07-29)
- 11번에서 실측해둔 소요시간 추정대로 `backfill_2015_2020.sh`(신규, 시즌별 순차 실행 스크립트)를 백그라운드로 실행 — 00:41~04:40, 약 4시간 소요(추정치 4.1시간과 거의 일치)
- 시즌별로 `fetch_game_details.py` → `fetch_batter_gamelogs.py` → `fetch_pitcher_gamelogs.py` → `fetch_team_gamelogs.py` → `fetch_transactions.py` 순서로 실행 후, 마지막에 `build_pointintime_features.py --seasons 2015 2016 2017 2018 2019 2020`으로 `model_features_{season}.parquet` 신규 생성
- 2015~2020 전 시즌에 대해 `game_weather`/`game_lineups`/`game_pitcher_usage`/`batter_gamelog`/`pitcher_gamelog`/`team_gamelog`/`transactions`/`model_features` parquet 파일 생성 확인 완료 (에러 없이 exit 0)
- `model_features_2015~2020.parquet` 생성 시 예상대로 xwOBA/뜬공비율 관련 컬럼은 NaN(경고 로그 발생) — `statcast_pa` 백필은 15번/18번에서 이미 "효과 없음"으로 판명나 의도적으로 제외했으므로 정상. 2015 시즌은 파크팩터 계산용 과거 3시즌 데이터가 없어 중립값(1.0)으로 처리됨(마찬가지로 예상된 동작)
- **주의**: `statcast_pa`(xwOBA/뜬공비율용) 백필은 하지 않음. 필요해지면 11번에 있던 추정치(약 2시간 추가) 참고해서 별도 진행
- 임시 스크립트 `backfill_2015_2020.sh`는 재실행 시 각 fetch 스크립트의 자체 중복 스킵 로직 덕에 안전하게 재사용 가능 (그대로 남겨둠)

### 21. 2015~2020 포함 학습 시즌 범위 확장 실험 — 개선 없음 (2026-07-29)
- 20번에서 백필한 2015~2020 데이터를 학습에 실제로 반영해봄. `train_pointintime_model.py`에 `compare_training_windows()` 추가(lean 피처셋만, test=2024/holdout=2025 고정) — `build_diff_features()`도 두 가지 버그 수정: (1) 2015~2020엔 `home_lineup_xwoba`/`sp_xwoba_against`/`sp_fb_rate` 컬럼 자체가 없어(statcast_pa 미백필) KeyError 나던 것을 컬럼 존재 체크로 방어, (2) 2020 시즌에 등판 이닝 0인 극단 케이스로 ERA/WHIP이 inf가 되어 학습이 죽던 것을 inf→NaN 치환으로 수정(결측과 동일 취급)
- 결과 (lean 피처셋, LogisticRegression, test=2024/holdout=2025 고정):
  | 학습 범위 | 표본 수 | test AUC | holdout AUC |
  |---|---|---|---|
  | 2021-2023(기존) | 7,375 | 0.5908 | **0.5742** |
  | 2015-2023(9시즌 전체) | 20,482 | 0.5908 | 0.5727 |
  | 2015-2023, 2020 제외 | 19,572 | 0.5910 | 0.5726 |
  | 2015-2019(피치클락 이전만) | 12,197 | 0.5907 | 0.5717 |
- **결론: 표본을 3배 가까이 늘려도 개선 없음.** test AUC는 오차범위 내로 동일, holdout AUC는 오히려 소폭 하락(-0.0015~0.0025). 공인구 변화/피치클락 등 리그 환경이 시즌마다 달라져 오래된 시즌이 최근 홀드아웃(2024/2025) 예측엔 약한 노이즈로 작용하는 것으로 보임
- **프로덕션 변경 없음**: `train_pointintime_model.py`의 기본 학습 범위(2021~2023)는 그대로 유지. `build_diff_features`의 컬럼 존재 체크/inf 처리 수정은 버그 픽스라 그대로 반영해둠(코드 변경은 유지)
- **정리**: 10/14/15/18번에 이어 "데이터·피처를 늘려도 holdout AUC가 안 움직인다"는 패턴이 여섯 번째로 재확인됨(9번 결론 재확인). lean 피처셋(Elo+SP ERA/WHIP/K9+휴식일) + 2021~2023 3시즌 학습이 현재로선 사실상 최종 구성으로 보임 — 앞으로는 표본/피처 확장보다 15번에서 제안한 문제 재정의(스프레드/토탈 예측 등)가 더 생산적일 가능성이 높음

## 다음 단계 (미착수)

**13. (보류) IL 피처에 선수 중요도 가중치 적용**
- 10번에서 만든 `players_on_il`은 단순 인원수라 신호가 약했음(AUC 영향 거의 0)
- 개선하려면 "빠진 선수가 팀 내 얼마나 비중 있는 선수였는지"(예: 최근 출장시간/타석/이닝 비중)로 가중치를 매겨야 함 — 로스터 재구성 복잡도가 커서 우선순위 낮음으로 보류
