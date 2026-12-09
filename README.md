# ⚽ Gegenbot

An autonomous, AI-augmented Fantasy Premier League (FPL) tactical decision daemon, mathematical solver, and live web dashboard built to run 24/7 on lightweight hardware (such as a Raspberry Pi) via Docker or directly with Python.

Gegenbot pairs mathematical mixed-integer linear programming (**HiGHS MILP**) with an **AI Decision Director** (powered by LLMs like Google Gemini / OpenAI) to optimize lineups, automate transfers, evaluate game-theoretic Effective Ownership (EO%), decode live press conference quotes, manage chip deployment, and dispatch natural-language briefings to Telegram before every gameweek deadline.

---
## ⚡ Architecture Overview

```text
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                             Live Data Feeds & Real-Time Intelligence                             │
│  ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐ ┌──────────────┐ ┌─────────────┐ │
│  │ Official FPL API │ │FPL Core Insights │ │Vaastav Match Logs│ │ The-Odds-API │ │Price Tracker│ │
│  │•Bootstrap & Sells│ │•Multi-GW xP Proj.│ │•xGI/90 & xGC/90  │ │•Vig Removal  │ │•Net Velocity│ │
│  │•Set-Piece Roles  │ │•Def. Contribution│ │•xGI Mean Revers. │ │•Implied CS % │ │•Rise/Fall Δ │ │
│  │•Mini-League Ranks│ │•Underlying Threat│ │•Rolling Mins/BPS │ │•Implied Goal%│ │•±95% Targets│ │
│  └────────┬─────────┘ └────────┬─────────┘ └────────┬─────────┘ └──────┬───────┘ └──────┬──────┘ │
└───────────┼────────────────────┼────────────────────┼──────────────────┼────────────────┼────────┘
            ▼                    ▼                    ▼                  ▼                ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                           fpl-worker                                             │
│  ┌──────────────────────────────────────────────┐  ┌──────────────────────────────────────────┐  │
│  │           HiGHS MILP Solver Engine           │  │     Moneyball & Sabermetrics Engine      │  │
│  │ • Multi-Period Lookahead Decay (γᵗ)          │  │ • Mean Reversion (xGI - (G+A) Δ)         │  │
│  │ • Exact Half-Profit Selling Prices           │  │ • VORP per Marginal Million (£m Yield)  │  │
│  │ • Bench Sub-Factor Utility Weighting (10%)   │  │ • "Barbell" Portfolio (Anchor + Enabler) │  │
│  │ • Banked Free Transfer Valuation (+1.5 xP)   │  │ • Set-Piece Baseline Bonus (Pen/FK/Cor)  │  │
│  └──────────────────────┬───────────────────────┘  └────────────────────┬─────────────────────┘  │
│                         │                                               │                        │
│                         ▼                                               ▼                        │
│  ┌────────────────────────────────────────────────────────────────────────────────────────────┐  │
│  │                                  AI Decision Director                                      │  │
│  │ • Press Conference Decryption     • Emergency Veto Loop      • Dynamic Captaincy Armband   │  │
│  │ • Mini-League Shielding & Daggers • Risk Mode (DEFEND/CHASE) • Contextual Tactical Rationale│  │
│  └──────────────────────────────────────────────┬─────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┼────────────────────────────────────────────────┘
                                                  │
                                                  ▼
                         ┌─────────────────────────────────────────────────┐
                         │              Automated Dispatch                 │
                         │  • Live Squad Execution & FPL API Lock-in       │
                         │  • Natural-Language Telegram Match Briefing     │
                         │  • Flask Live Dashboard Pitch Visualization     │
                         └─────────────────────────────────────────────────┘
```

---

## 🧠 Core Engine Capabilities

### 1. Mathematical Solver (HiGHS MILP)
* **Lightning-Fast Open-Source Solving:** Solves the entire 15-man squad integer program with positional and budget constraints in **$\approx 15\text{ms}$** using `highspy`.
* **Multi-Gameweek Horizon Decay ($\gamma^t$):** Optimizes across a configurable lookahead horizon ($N=1\dots 5$, default $N=3$ with $\gamma=0.85$), preventing short-sighted 1-week punts.
* **Bench Strength / Sub-Factor Optimization:** Weighs substitute players at $10\%$ expected auto-sub utility, ensuring reliable £4.0m/£4.5m playing bench depth while avoiding non-playing deadwood.
* **Exact Selling Price Accounting:** Ingests live `selling_price` from the FPL API to calculate precise squad liquidation values (half-profit rule), preventing HTTP 400 transfer rejections.
* **Game-Theoretic Effective Ownership (EO%) Shielding:** Scans rival squads in configured mini-leagues to identify **Shields** (high-ownership rivals), **Vulnerabilities**, and **Daggers** (differentials) to protect or gain rank.
* **Overall-Rank Objective (`src/engine/field.py`, `OBJECTIVE=overall_rank`, default):** Plays against the managers you must pass, not your mini-league. Each week it samples 30 managers at the next overall-rank milestone above you (1M, 100k, 10k, 1k, or `OVERALL_RANK_TARGET`), averages their latest lineups into one composite rival (captain 2, bench 0) and takes the points gap to that rank. The head-to-head maths below then prices spread against that composite: differentials are sought when behind the target and avoided when ahead. It cannot be backtested (no history of other managers' teams), so it rests on the same maths as head-to-head mode. `OBJECTIVE=mini_league` restores the league target.
* **Head-to-Head Risk Pricing (`src/engine/rivalry.py`):** With `OBJECTIVE=mini_league`, targets the mini-league leader when behind (or the nearest chaser when leading) and measures risk on *your score minus theirs*, using that rival's last lineup. Rival ownership never changes expected advantage, only its spread (per-player variance ≈ 3.5 × xP, from a 2025-26 backtest). Spread is priced at `gap ÷ (weeks left × weekly spread)`, capped at ±1: sought when behind, avoided when ahead, and small early in the season. The solver and rolling planner both use it, and the planner weighs the top three captain options. Falls back to the DEFEND/NEUTRAL/CHASE weights when rival picks are unavailable.
* **Banked Free Transfer Valuation:** Awards $+1.5\text{ xP}$ strategic value to banking a free transfer, preventing unnecessary lateral churn.

### 2. Moneyball Analytics & Sabermetrics Engine
* **Luck vs. Skill Mean Reversion ($xGI\text{ Delta}$):** Quantifies variance between underlying threat and actual returns ($xGI\text{ Delta} = xGI - (G+A)$) to spot high-threat assets *before* they haul while flagging overvalued, lucky haulers.
* **VORP per Marginal Million (£m Efficiency):** Calculates Value Over Replacement Player relative to positional floors (GKP: £4.0m, DEF: £4.0m, MID: £4.5m, FWD: £4.5m) to find hyper-efficient budget enablers.
* **"Barbell" Portfolio Architecture:** Maximizes marginal points per pound across the £4.5m–£6.5m supporting cast, seamlessly funding elite £15.0m captaincy engines (Haaland / Salah).
* **Set-Piece & Penalty Hierarchy Registry:** Ingests official penalty orders, direct free-kick orders, and corner duties to award baseline threat boosts and spot cheap set-piece specialists.
* **Price Change Target Predictor:** Computes net transfer velocity targets to identify imminent $+£0.1\text{m}$ price rises and $-£0.1\text{m}$ price falls, locking in squad value.
* **Mini-League `CHASE` Mode Daggers:** Injects high-EV, low-EO% Moneyball differentials into tactical candidate screening to overcome mini-league point deficits.

| Tag Archetype | Criteria | Strategic Action |
| :--- | :--- | :--- |
| `ELITE_ANCHOR` | Cost $\ge £9.5\text{m}$, $\text{xP} \ge 5.5$ | Permanent captaincy engine; protected from budget stripping |
| `UNDERVALUED_REGRESSION` | $xGI\text{ Delta} \ge +0.60$, Cost $\le £8.5\text{m}$ | Prime buy target; expected positive mean reversion |
| `HIGH_EFFICIENCY_ENABLER` | $\text{VORP/£m} \ge 1.50$, Cost $\le £6.5\text{m}$ | Starting XI budget enabler to fund elite premiums |
| `OVERVALUED_HAULER` | $xGI\text{ Delta} \le -1.20$, $\text{Form} \ge 5.0$ | Sell candidate; lucky conversion rate overdue negative regression |

### 3. Multi-Source Ingestion & Underlying Statistics
* **Gegenbot points model (`src/engine/points_model.py`):** Builds fixture-level expected points from FPL's per-gameweek `event/{gw}/live` feeds (cached under `data/event_live/`): minutes and 60+ probability weighted to recent matches, xG/xA per 90 scaled by opponent strength and home advantage, clean-sheet, goals-conceded and save expectations from Poisson team rates, defensive contributions, bonus and cards. It drives every week of the horizon after the next one and any player without a published forecast. For the next gameweek, FPL's `ep_next` is primary until live replay evidence picks another forecast (see *Choosing the next-gameweek forecast*); the model's forecast is frozen in replay snapshots either way.
* **`olbauday/FPL-Core-Insights`:** Only used when a file carries `season`, `target_gameweek` and a recent `as_of`. The public `playerstats.csv` is a snapshot of FPL statistics rather than a forecast, so it is not used as a projection source.
* **`vaastav/Fantasy-Premier-League`:** Ingests match logs and computes rolling $xGI/90$, $xGC/90$, average minutes in recent appearances, and starts reliability.
* **Proactive Injury & Minutes Reliability Multipliers:** Dynamically scales availability ($75\% \rightarrow 0.8\times$, $50\% \rightarrow 0.4\times$, $25\% \rightarrow 0.1\times$, $0\% \rightarrow 0.0\times$) and flags minutes fragility.

### 4. Bookmaker Odds & Market Implied Probabilities
* **Vig-Free Probability Modeling:** Ingests live betting market odds (via `The-Odds-API` or calibrated team strength models) and removes bookmaker margin (overround) to derive pure statistical likelihoods.
* **Implied Clean Sheet ($P(\text{CS})$) & Goalscorer ($P(\text{Goal})$):** Translates liquid multi-million pound betting markets into fair percentages per player for tactical decision-making.
* **Market-Priced Expected Points ($xP_{\text{odds}}$):** Calculates independent mathematical valuations according to positional scoring rules, directly boosting high-ceiling captaincy locks and clean sheet anchors.

### 5. Expanded AI Decision Director
* **Manager Press Conference Decryption:** Decodes nuanced managerial quotes (e.g. Arteta, Slot, Emery, Maresca) for key targets and captains.
* **Emergency Veto & Instant Re-Solve Loop:** If late-breaking news reveals an unexpected injury or benching, the Director issues an emergency veto and the HiGHS solver instantly re-solves in 15ms for a clean alternative.
* **Armband Authority & Moneyball Intelligence:** Intelligently validates or overrides Captain and Vice-Captain picks based on market odds, press quotes, Moneyball regression tags, and mini-league risk mode (`DEFEND`, `CHASE`, `NEUTRAL`).

---

## 🚀 Quick Start

### Prerequisites
* Python 3.10+ or Docker & Docker Compose
* FPL account credentials or authentication cookie
* Telegram Bot Token & Chat ID (for deadline alerts)
* LLM API Key (Google Gemini, OpenAI, Groq, DeepSeek, or local Ollama)
* *(Optional)* The-Odds-API Key for live bookmaker lines

### 1. Clone the Repository
```bash
git clone git@github.com:<YOUR_GITHUB_USERNAME>/gegenbot.git
cd gegenbot
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```

Populate your `.env` configuration:

```env
# --- FPL Credentials & IDs ---
FPL_TEAM_ID=your_team_id
FPL_REFRESH_TOKEN=your_fpl_refresh_token   # see "FPL login tokens" below
FPL_LEAGUE_ID=your_primary_mini_league_id

# --- Data Feeds & Underlying Stats ---
VAASTAV_DATA_ENABLED=true
THE_ODDS_API_KEY=your_optional_odds_api_key

# --- Mathematical Solver Configuration ---
DECAY_FACTOR=0.85                # Horizon Decay Factor (gamma)
HORIZON_LENGTH=3                 # Lookahead horizon in Gameweeks (1 to 5)
POINTS_MODEL_ENABLED=true        # Build Gegenbot's own fixture-level points model
FORECAST_NEXT_GW_SOURCE=auto     # auto (default: live replay evidence picks), ep_next, model or learned; next gameweek only
HEAD_TO_HEAD_RISK=true           # Price risk against the target rival (false = fixed mode weights)
OBJECTIVE=overall_rank           # overall_rank (managers near the next rank milestone) or mini_league
MULTI_PERIOD_PLAN=true           # Add a multi-week transfer MILP plan as a candidate
MULTI_PERIOD_TIME_LIMIT=30       # Seconds the multi-week MILP may run
BENCH_WEIGHT_FACTOR=0.10         # Auto-sub utility weight for bench players
HIT_MIN_NET_XP_GAIN=5.0          # Minimum net xP gain required to justify taking a -4 hit
ROLLING_BONUS_XP=1.5             # Strategic valuation for rolling/banking a Free Transfer

# --- AI Decision Director (LLM) ---
LLM_API_KEY=your_llm_api_key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
DIRECTOR_MODE=auto               # auto | full | veto_only | off (see Director evaluation)
CAPTAIN_OVERRIDE_MAX_XP_COST=1.5 # most projected points a Director captain switch may give up
ENABLE_LIVE_NEWS=true
FIRECRAWL_API_KEY=your_optional_firecrawl_api_key

# --- Telegram Alert Dispatcher ---
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
```

#### Forecast data freshness

Gegenbot derives the season from the official GW1 deadline. Optional projection CSVs
must include `season` (for example `2026-2027`), `target_gameweek`, and an ISO 8601
`as_of` timestamp within 48 hours. Use explicit gameweek columns such as `GW11` for
forward projections. CSVs that lack usable provenance fall back to official FPL data.

Match archives must match official completed fixtures by fixture ID, round, and kickoff
time and cover the latest completed round. Otherwise the minutes model falls back to
official season minutes. Live decisions require an official fixture schedule. The model
sums heuristic points across each fixture in a double and gives blanks zero points.
Published gameweek totals are used once.

### Rolling strategy

With a verified fixture schedule, Gegenbot evaluates current MILP candidates over
up to four consecutive gameweeks. It forecasts the bank, selling prices, free
transfers and hits after each move, searches up to two future transfers per round,
and credits saved transfers at the end of the horizon. Future prices are held
constant. Only the current round can reach the execution journal.

The decision records discounted net expected points and a downside estimate for
appearance uncertainty, rotation, captaincy exposure and shared club results.
DEFEND penalizes that uncertainty more than NEUTRAL or CHASE. These risk estimates
are model assumptions and have yet to be calibrated in replay.

A multi-week MILP (`src/engine/horizon.py`) plans squad, lineup and captain for
every week of the horizon in one solve. It banks free transfers (up to five),
respects the hit cap, and never buys an original holding back because its sale
price would differ. Prices stay fixed, and chips are left to the planner. The
pool is the current squad plus the 20 strongest and 6 cheapest players in each
position. Its first move joins the candidates, or is attached to an identical
existing one. The rolling planner then scores both that plan's exact later
transfers and its own beam search, and keeps the better path. This lets the
planner value a move that only pays off later, such as banking a transfer for a
double move or buying a player a week before a good run.

Automatic chip proposals compare playing now with the strongest eligible use of
the same chip in the forecast horizon. The comparison carries Wildcard changes
forward and restores the original squad after a Free Hit. It keeps the existing
activation opt-in. With `CHIP_PLAN=true` (default) the season chip plan decides
instead of the thresholds, valuing every week up to each chip's expiry (see
Season simulator).

With `SAMPLED_PROJECTIONS` above 0, the shortlist is then re-scored across that
many sampled versions of the forecasts (`src/engine/sampling.py`). Each scenario
scales players' forecasts by errors shared by their club, lasting for the player,
and varying week to week (`SAMPLE_SIGMA`, mean one). The rolling planner re-plans
the following weeks in each scenario, and the solver picks the best average
(`SAMPLE_CHOICE=mean`) or the option best most often (`vote`). Off: over
2024-25 and 2025-26 (final schedule, chip plan on) 20 scenarios at sigma 0.2
scored +56 (+76, -20), sigma 0.35 +1, and voting -128 against the single forecast.

### Historical replay and Director evaluation

A live decision with a verified schedule freezes its first pre-deadline replay
snapshot in `data/replay/snapshots/<season>/gwNN.json`. It records forecast
numbers and scoring lineups. It does not store auth tokens, account details, or
Director prompts. The archive evaluates recommendations even if a later write
fails. A dry run does not create a production snapshot.

Collect finalized results and score the snapshots separately:

```bash
python -m src.replay fetch-outcomes data/replay/snapshots data/replay/outcomes
python -m src.replay score data/replay/snapshots data/replay/outcomes --output data/replay/report.json
```

The fetch command uses only public current-season FPL results marked finished and
checked. For earlier seasons, supply one outcome JSON file per gameweek under the
season directory. It needs `version: 1`, `season`, `gameweek`, `finalized: true`,
`deadline`, `collected_at`, and `players` keyed by FPL ID with `minutes`,
`points`, and optional `cards`. The scoring command is offline. It handles substitutions, captain and vice
captain, chips, and points hits. Player forecast error and calibration compare
Gegenbot, official `ep_next`, and season points per game times scheduled fixtures
on the same player-gameweeks. Coverage is reported separately.

Optimizer-only, immediate-xP, and roll policies share the same starting state
and candidate pool. The Director's paired score (`ai_director_vs_optimizer`)
covers its final selection and captaincy. `director_breakdown` splits it into
three parts:
- `option_choice`: the Director's option as the solver built it, minus the solver's pick.
- `lineup_overrides`: captain and vice overrides, plus lineup-chip rechecks, on top of that option.
- `news_vetoes`: the solver's pick after a veto re-solve, minus its pick before it.

It also reports `same_pick_rate`. Forced chips and model fallbacks are excluded
from the AI comparison.

`DIRECTOR_MODE` sets the Director's authority:
- `full` lets it pick an option and override the captain.
- `veto_only` keeps the solver's pick plus any news vetoes from either side. The
  Director's own pick is still recorded, so measurement continues.
- `off` skips the LLM.
- `auto` (the default) behaves as `full` until `director_verdict` reads
  `costs_points`. That needs eight paired gameweeks, with the 95% interval
  entirely below zero. It then switches to `veto_only`, and switches back if the
  evidence changes.

A Director captain override is checked before it is applied. It is rejected when
it gives up more than `CAPTAIN_OVERRIDE_MAX_XP_COST` projected points, unless the
solver's captain is flagged doubtful or out, and goalkeepers and defenders are
never captained. In a close call, ownership decides: DEFEND keeps the higher-EO
captain, and CHASE keeps the lower-EO one. Ownership does not change expected
points, only how far your rank swings.

The Director measures ownership against the same target the optimiser prices risk
against. With `OBJECTIVE=overall_rank` that is the managers sampled near the rank
target, and the risk mode also follows that target (CHASE when at least 1 point a
gameweek behind it, DEFEND when 1 a gameweek ahead); the mini-league mode is kept
as `mini_league_risk_mode` for reference. With `OBJECTIVE=mini_league` it is the
league rival, and with no target the whole mini-league (or, in CHASE, the rivals
above you). Each decision in `decisions_history.json` records the override that
was asked for, whether it was applied, and why.

The dashboard shows the running Director-vs-solver total. Bootstrap intervals are exploratory and only appear
after eight paired gameweeks. Each gameweek is a separate counterfactual, with no
simulated transfer carryover between historical observations.

To replay older weeks without a Gegenbot capture, run
`python -m src.replay reconstruct bundle.json data/replay/snapshots`.
A bundle supplies `captured_at` (UTC ISO timestamp), `provenance`, `gameweek`,
the archived `bootstrap` and `fixtures` responses, and the starting `squad`
(player IDs), `bank_m`, `free_transfers`, and `selling_prices` (ID to £m).
An optional `max_hit_points` defaults to zero. Use a separate snapshot directory
for alternate experiments. Reconstruction runs offline and reports optimizer
benchmarks without creating a retrospective AI decision.

`decision_quality` judges what the team actually played (the Director's pick
when it was in charge, else the solver's) on points rather than forecast error:
- `captaincy`: the armband's points against the best starter, and what the top
  starter by each forecast (Gegenbot, `ep_next`, points model, learned) scored on
  the same weeks.
- `transfers`: points scored by the players bought minus those sold, in the
  transfer week and the next two, less any hit. These are raw player totals, so
  they measure the transfer, not lineup selection. Wildcards and free hits are left out.

`report.json` also lists `solver_settings`: the bench weight, horizon discount,
multi-week blend, horizon length and rival variance weight each scored gameweek
was solved with, and the mean optimizer score under each. They are for review
only; nothing tunes them.

On the host, cron runs `python -m src.replay refresh data/replay` in the worker
every hour. It only adds results once FPL marks a gameweek finished and
data-checked. The daemon also sends a Telegram warning if a deadline passes
without a snapshot.

### Self-calibration of the points model

`src/calibrate.py` tunes the points model's `ModelConfig` (minutes, rate and
team decay half-lives, shrinkage priors, home advantage) from its own errors.
Each finalized gameweek from GW4 on is replayed walk-forward: the model is fitted
on earlier weeks of the same season only and scored against actual points. A
coordinate search minimises RMSE, the right target for expected points.

New settings go live only if all of these hold:
- the current season has at least 8 evaluated gameweeks (until then it only reports);
- they beat the active settings by at least 0.5% RMSE on the latest 4 gameweeks,
  which are kept out of the search;
- the next deadline is more than 24 hours away (otherwise it retries next run).

Accepted settings are saved as `data/model_config/<date>.json`, including the
settings they replace and the evidence, and switched on through
`data/model_config/active.json`. `ModelConfig`'s defaults are never edited. Each
change is announced on Telegram.

```bash
python -m src.calibrate run            # cron runs this daily; it skips if no new gameweek finished
python -m src.calibrate run --report-only --force
python -m src.calibrate status
python -m src.calibrate rollback       # previous settings, or the defaults
python -m src.calibrate backfill 2025-26
```

`backfill` downloads a finished season from vaastav/Fantasy-Premier-League into
`data/backfill/<season>/` so the search has more than the current season to learn
from. Every backfilled season is used for tuning. The held-out check always uses
the current season.

The AI Director sees the projected-vs-actual team score as a rolling bias and
absolute error over the last 8 completed gameweeks (nothing until 6), not week
by week.

### Learned forecast model (champion/challenger)

`src/learning/` trains a LightGBM model of next-gameweek points from
vaastav/Fantasy-Premier-League (2023-24 onward, downloaded to `data/vaastav/`),
this season's FPL live feeds, and facts frozen in replay snapshots before each
deadline (`ep_next`, price, availability, set-piece orders). For 2024-25 onwards
those pre-deadline facts, plus status, ownership and net transfers, also come from
[FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights)' per-gameweek FPL
snapshots (downloaded to `data/core_insights_history/`). Its row for gameweek N is
the state after N's matches and before the next deadline, so it is used for N+1.
That timing was checked: its `ep_next` matches our own frozen snapshots exactly, and
it correlates about 0.5 with the next week's points, as a pre-deadline forecast
should. With it, the learned model's held-out RMSE over six 10-week periods of
2024-27 was 1.925 (points model 1.984), and its top 20 scored 4.79 points each
(points model 4.90). The archive stores prices in £m and, in 2025-26, a 0% chance of
playing for many available players; both are corrected on load. Features use only
earlier gameweeks plus those pre-deadline facts; `tests/test_learning.py`
scrambles every later row to prove nothing leaks. vaastav's `xP` column is not
used: it tracks the week's actual points far more closely than pre-deadline
`ep_next` does, so it was recorded after the matches
(`LEARNING_USE_ARCHIVE_XP=true` overrides this).

Each run tries a direct points model and a two-part model (minutes bucket ×
points if playing), each in two sizes, and picks one on 6 validation weeks.
It then fits that recipe and the champion's recipe on data before the latest 6
finished gameweeks and scores both, plus `ep_next` and the points model, on them.
The challenger is promoted only with at least 1% lower RMSE and wins in at least
4 of the 6 weeks. Otherwise the champion's recipe is refitted on all data,
including the newest weeks, and stays champion. Nothing switches within 24
hours of a deadline. Training uses 2 threads under `nice`.

Every model is saved in `models/<date>/` (LightGBM text files plus `meta.json`
with scores, features and recipe). The current champion, past champions and the
last 10 challengers are kept. Every decision is appended to `logs/learning.log`,
and promotions and failures are sent to Telegram.

```bash
nice -n 19 python -m src.learning run   # cron runs this daily; trains only after a new gameweek is finalized
python -m src.learning status
python -m src.learning rollback         # previous champion, or none (ep_next)
```

The champion's forecast is frozen in every replay snapshot. If the model is
missing or fails, the pipeline logs a warning and carries on without it.

### Choosing the next-gameweek forecast

With `FORECAST_NEXT_GW_SOURCE=auto` (the default) the replay report picks it
(`next_gw_source`). Candidates are the points model, the learned model, and
`blend`, the mean of the two. In a 2024-27 backtest the blend had RMSE 1.929 vs
1.981 for the points model, top-5 points 5.80 vs 5.68 and an equal top 20, but a
weaker best player per position (5.47 vs 5.55). It stays
on `ep_next` until one of them has beaten `ep_next` over the latest 4 scored live gameweeks on **both**:
- lower RMSE on the same players, and
- at least as many actual points from its top 20 players (`top_gap` >= 0).

If both qualify, the larger top-20 gain wins, and the choice reverts when the
evidence does. Every change is sent to Telegram. `forecasts_vs_official` holds
the weekly numbers. Lower error alone is not enough. In a 2023-26 backtest over
five 10-week periods, the learned model had the lowest RMSE (1.943 vs 1.964 for
the points model), but its top 20 scored 4.58 points each against the points
model's 4.85. It pulls the best players' forecasts toward the average, which
hurts captaincy and transfers. Set `ep_next`, `model`, `learned`, `blend` or
`fplreview` to force a source.

### FPL Review projections

FPL Review (subscription) is a fourth candidate, `fplreview`. As an established
outside forecast it starts **on trial**: once exports are in `data/fplreview/` it
drives picks until 4 of its live gameweeks are scored (from GW15 of 2026-27), then
it must qualify by the same rule as the others or the choice reverts, with a
Telegram alert either way. Its projections have no public archive, so they cannot
be backtested on past seasons; the evidence builds up live.

Once per gameweek, after the previous deadline (ideally within a day of the next
one, so late news is in), download the Massive Data Planner CSV and copy it into
`data/fplreview/`:

```bash
scp ~/Downloads/fplreview*.csv <user>@<pi>:~/gegenbot/data/fplreview/   # from a Mac
```

To copy exports automatically from a Mac, install a background job once. It
watches `~/Downloads` and sends each new FPL Review CSV to the Pi, once. It asks
for the Pi's password the first time only:

```bash
scp <user>@<pi>:gegenbot/scripts/mac/install-fplreview-autocopy.sh ~/
bash ~/install-fplreview-autocopy.sh <user>@<pi>       # --uninstall removes it
```

It logs to `~/.gegenbot/fplreview-copy.log` and shows a notification for each file it sends.

- The newest file is used if its first gameweek is the one being decided; an older
  export is stale and ignored. It must name at least 90% of FPL's players.
- Each fresh export is frozen into the replay snapshot as `fplreview` (next week)
  and archived whole as `data/fplreview/archive/<season>/gw<N>.csv`, so the season
  simulator can replay FPL Review's full horizon later.
- When selected, its forecasts are used for every gameweek they cover, not just
  the next. If it is selected but there is no fresh export that week, the best
  of Gegenbot's own forecasts on the evidence (`fallback`) stands in.
- Two more candidates are built from each export and scored the same way:
  `review_blend`, the mean of FPL Review and the points model, and `hybrid`, the
  points model's scoring rates with FPL Review's expected minutes (`xMins`; the
  chances of appearing and of playing 60 minutes scale with them). On GW15 of
  2026-27 the hybrid correlated 0.98 with FPL Review against 0.92 for the points
  model alone: much of the gap is minutes, where the points model's shrinkage toward
  a squad-player prior underrates nailed starters. Neither is on trial; each must
  qualify on 4 scored weeks.
- The learned model takes FPL Review's points and minutes for the gameweek as two
  more inputs (`review_xp`, `review_xmins`): from the archive in training, from the
  fresh export live. They are missing (NaN) for every week before the first export,
  so they carry little weight until enough archived weeks build up; the
  champion/challenger loop decides when they help.
- The daemon sends a Telegram reminder 24 hours and again 4 hours before a deadline
  while no fresh export is in the folder. Downloads are by hand: Gegenbot does not
  log in to FPL Review.

### Season simulator

`src/simulate.py` runs the bot's own decision loop through a past season and scores
it on what actually happened. Each gameweek uses only what was known before its
deadline:
- **Players:** prices, status, chance of playing, form and `ep_next` from
  FPL-Core-Insights' per-gameweek snapshots, with positions and clubs from vaastav.
- **Fixtures:** the season's schedule, with results hidden from that gameweek on.
- **Forecasts:** the points model, fitted on earlier gameweeks only.

It then follows the live path: metrics, optimizer, rolling planner and multi-week
plan, then the solver's pick. The squad, bank, purchase prices, free transfers (up
to five) and hits carry over each week, and every gameweek is scored with
`src.replay.score_pick`. Chips follow the live rules (`ENABLE_AUTO_CHIPS`, the
four thresholds, the rolling planner's play-now-or-wait comparison and the final
Bench Boost / Triple Captain recheck) with each season's real chip set: in 2024-25
a Wildcard per half plus one Free Hit, Bench Boost and Triple Captain; from 2025-26
two of each, one per half (GW1-19, GW20-38). A Free Hit squad reverts the next week,
and saved free transfers survive a Wildcard or Free Hit. Not simulated: the LLM
Director, news vetoes and the learned model.

Every run starts from a fresh £100m squad at GW3, and the schedule is the final
one, so rearranged fixtures are known early. Season totals therefore run high;
compare settings with each other, not with real managers.

```bash
python -m src.simulate run --season 2025-26 --set FPL_MAX_HIT_POINTS=4   # one configuration
python -m src.simulate grid --workers 3          # each standard alternative vs live defaults, 2024-25 and 2025-26
python -m src.simulate grid --grid chips --workers 3   # chip thresholds, results in logs/simulations/chips/
python -m src.simulate grid --grid chipplan --workers 3   # season chip plan variants
python -m src.simulate grid --grid sampling --workers 3   # sampled projections vs the single forecast
```

Results go to `logs/simulations/` (one JSON per season and configuration, plus
`summary.txt`). A full grid takes about two hours on a Raspberry Pi 5.

Settings grid results on 2024-25 and 2025-26, run before chips were simulated
(points over both seasons, vs live defaults):

| Change from live | Points | Read |
|---|---|---|
| `ep_next` instead of the points model | −299 | Worse in both seasons; confirms the switch |
| No multi-week plan | −146 | The multi-week plan earns its keep |
| Horizon 1 | −124 | Planning ahead matters |
| Decay 1.0 / 0.7 | −98 / −62 | 0.85 stays |
| Rolling bonus 3 / 0 | −66 / −26 | 1.5 stays |
| Bench weight 0.25 | −45 | 0.10 stays |
| Hit cap 4 or 8 | +23 | One hit in two seasons; the solver rarely wants one |
| Horizon 5 | +73 | +60 and +13, then −19 on 2026-27 GW3-10; noise, 3 stays |

Chip grid (same two seasons, chips simulated). Live thresholds are Wildcard 18,
Free Hit 14, Bench Boost 16 and Triple Captain 11.5:

| Change from live | Points | Chips played (2024-25 / 2025-26) |
|---|---|---|
| Live defaults | 4405 | TC GW25, FH GW33 / FH GW33 |
| No chips | −29 | none |
| Wildcard gain 12 | +99 | adds WC GW31 and BB GW33 in 2024-25 only |
| Bench Boost 12 | +32 | adds BB GW3 and GW20 in 2025-26 only |
| Free Hit 20 / Triple Captain 14 | −9 / −20 | plays fewer chips |
| Free Hit 10, Bench Boost 20, Triple Captain 9, Wildcard 25 | 0 | no change |

The live rules play 2 of 5 chips in 2024-25 and 1 of 8 in 2025-26: thresholds
on absolute gain leave most chips to expire. Lower thresholds help, but each
gain comes from one season and one or two chips, so it is not evidence for a
specific number.

**Season chip plan** (`src/engine/chipplan.py`, `CHIP_PLAN=true`). Each week every
available chip is placed in its best week up to its expiry, one chip per week, and
a chip is played only when the plan puts it in the current week. The current week
and the rest of the horizon use the rolling planner's gains. Later weeks use
fixture-count estimates: a player's points per fixture times his club's fixtures
that week, so doubles lift Bench Boost and Triple Captain and blanks lift Free Hit.
The Wildcard, and the Free Hit in ordinary weeks, keep a standing value
(`WILDCARD_MIN_XP_GAIN`, `FREE_HIT_MIN_XP_GAIN`). Bench Boost and Triple Captain
estimates are raised by the expected best of the weeks left (`CHIP_PLAN_SPREAD`),
and every later estimate is discounted (`CHIP_PLAN_DISCOUNT`). As a window closes
the value of waiting falls, so chips are spent rather than lost.

| Chip rule (2024-25 + 2025-26) | Points | vs thresholds | Chips played |
|---|---|---|---|
| Thresholds only (`CHIP_PLAN=false`) | 4405 | — | 2 of 5, 1 of 8 |
| Plan, discount 0.7 (live) | 4541 | +136 | 4 of 5, 8 of 8 |
| Plan, spread 0 | 4450 | +45 | 5, 8 |
| Plan, discount 0.85 | 4449 | +44 | 4, 8 |
| Plan, discount 1.0 or spread 0.5 | 4440 | +35 | 5, 8 |

Every variant beats the thresholds; 0.7 is the only one ahead in both seasons
(+31, +105). It was picked from five, and part of its gain is a GW3 Bench Boost
on the simulator's fresh squad, so read +136 as an upper estimate.

These runs used each season's final fixture list, which foresees every blank and
double. The simulator now rebuilds the list as known before each deadline
(`SIM_SCHEDULE=known`, `src/engine/fixture_risk.py`), and the chip plan can add
predicted blanks and doubles (`FIXTURE_RISK`, fitted on earlier seasons only):

| Fixture knowledge (2024-25 + 2025-26) | Points |
|---|---|
| Final list, perfect foresight | 4541 |
| List as known at each deadline | 4545 |
| As known + predicted blanks/doubles (live) | 4578 |
| As known, thresholds instead of the chip plan | 4405 |

The chip plan's lead over the thresholds survives without foresight (+140).
Predictions add +33, all in 2024-25 and from one moved Bench Boost, so treat it
as noise that costs nothing. The live model is fitted with
`python -m src.engine.fixture_risk` (saved to `data/model_config/fixture_risk.json`).
A later fix (the Wildcard/Free Hit standing value now shrinks with the weeks
left, `CHIP_PLAN_EVENT_RATE`, and GW38 is planned too) took the live settings to
4600 and every chip played; event rates 0.05 and 0.2 scored 4574 and 4448.

### FPL login tokens
FPL signs in through PingOne (`account.premierleague.com`) and has no password login for scripts, so Gegenbot uses an OAuth refresh token taken from your browser:

1. Log in at https://fantasy.premierleague.com.
2. Send the tokens to Gegenbot with the dashboard bookmarklet (`/api/auth/sync`), or copy `refresh_token` from DevTools → Application → Local Storage → `oidc.user:...` into `FPL_REFRESH_TOKEN` in `.env`.

Token syncing requires a pairing secret. After starting the dashboard, open `data/dashboard_sync_secret.json` locally and copy its `secret` value. You can instead set `DASHBOARD_SYNC_SECRET` in `.env` before starting the dashboard. Keep this value private; it authorizes replacing the bot's login tokens.

Replace any older sync bookmarklet with a bookmark whose URL is the following code. Run it while signed in at `https://fantasy.premierleague.com`; enter your dashboard URL and pairing secret when prompted. The secret is not stored in the bookmark.

```javascript
javascript:(async()=>{try{const k=Object.keys(localStorage).find(k=>k.startsWith('oidc.user:'));if(!k)throw Error('No FPL login found. Sign in first.');const t=JSON.parse(localStorage.getItem(k));const u=prompt('Gegenbot dashboard URL','http://localhost:5000');if(!u)return;const s=prompt('Gegenbot pairing secret');if(!s)return;const r=await fetch(new URL('/api/auth/sync',u),{method:'POST',headers:{'Content-Type':'application/json','X-Gegenbot-Sync-Secret':s},body:JSON.stringify({access_token:t.access_token,refresh_token:t.refresh_token||''})});const d=await r.json();alert(d.message||'Sync finished');}catch(e){alert('Sync failed: '+e.message);}})();
```

Browser security settings may block requests from the HTTPS FPL site to a plain HTTP dashboard. In that case, use HTTPS for the dashboard or copy the refresh token into `.env` as described above.

To check the login works, run `python3 src/main.py --check-auth` (or `docker exec fpl_worker python src/main.py --check-auth`). It prints `OK` or `FAILED` with the reason.

PingOne issues a new refresh token every time one is used and revokes the old one. Gegenbot saves each new pair to `data/auth_state.json`, which is the live copy (Docker mounts `.env` read-only), so don't delete that file. If the token is ever rejected, the daemon sends a Telegram alert; repeat the steps above.

### 3. Run with Python or Docker Compose

#### Option A: Run Directly with Python
```bash
# Install dependencies
pip install -r requirements.txt

# Run a dry-run preview (generates candidates, consults AI Director, dispatches Telegram alert)
python3 src/main.py --dry-run

# Run live transfer execution
python3 src/main.py --execute
```

#### Option B: Launch via Docker Compose
```bash
docker compose up -d --build
```
Access the web dashboard at `http://localhost:5000`.

Live execution keeps a journal under `data/executions/`, keyed by team, gameweek, and deadline. Restarting resumes the saved plan. Completed plans are not submitted again, and failed runs are not marked complete. When a response is lost, the bot compares the live squad, lineup, and chip history before continuing. If the outcome cannot be confirmed, it leaves execution paused and sends an alert. Check the FPL app and the journal before taking further action; deleting a journal can allow a second submission. A paused plan can be completed manually in FPL, then reconciled by running `--execute` again before the deadline. Do not delete `data/` during upgrades.

---

## 🛠️ Testing & Verification

Gegenbot includes a comprehensive unit test suite covering auth, data fetchers, news tracking, Moneyball metrics, HiGHS solver formulations, chip evaluations, and AI Director decision logic.

```bash
pytest
```
The suite includes mocked execution recovery checks and blocks unmocked network requests. Tests use temporary state directories and do not load `.env`.

---

## 📁 Repository Structure

```text
├── docker-compose.yml       # Multi-container orchestration (worker, dashboard)
├── Dockerfile               # Container build definition
├── requirements.txt         # Python dependencies (PuLP, highspy, requests, pandas, Flask, etc.)
├── .env.example             # Template configuration file
├── data/                    # Local cache (projections, decisions, auth tokens)
├── tests/                   # Full unit and integration test suite
└── src/
    ├── agent/               # AI Decision Director (LLM reasoning, quote decryption, veto logic)
    ├── api/                 # FPL API clients, auth token manager, and endpoint handlers
    ├── dashboard/           # Flask web UI, live pitch visualization, and mini-league tables
    ├── engine/              # HiGHS MILP optimizer, horizon scoring, and metrics calculation
    ├── notifier/            # Telegram alerting module with press conference alerts
    ├── tracker/             # Mini-league scanner, EO% analyzer, and live news tracker
    ├── data_fetcher.py      # Multi-source data pipeline (FPL Core Insights & Vaastav)
    ├── odds_tracker.py      # Bookmaker odds ingestion, vig removal, and implied probabilities
    ├── price_tracker.py     # Price change target predictor and transfer velocity tracker
    └── main.py              # CLI entry point, scheduler loop, and pipeline orchestrator
```

---

## 🛡️ License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.