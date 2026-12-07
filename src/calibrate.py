"""Tune the points model's ModelConfig from its own forecast errors.

Every finalized gameweek is replayed walk-forward: the model is fitted only on
data from earlier gameweeks of the same season, forecasts that gameweek, and is
scored against what players actually scored. A coordinate search over the decay
half-lives, shrinkage priors and home advantage picks the settings with the
lowest squared error (expected points are a mean, so squared error is the right
target; absolute error would reward forecasting the median of ~1 point).

Safeguards before anything goes live:

* nothing changes until the current season has ``MIN_GAMEWEEKS`` evaluated weeks;
* settings are tuned without the most recent ``HOLDOUT_GAMEWEEKS`` weeks and must
  beat the active settings on those held-out weeks by ``MIN_IMPROVEMENT``;
* nothing changes within ``DEADLINE_BUFFER_HOURS`` of a deadline.

Accepted settings are written to ``data/model_config/<date>.json`` and switched on
through ``active.json``. ModelConfig's defaults are never edited, and ``rollback``
returns to the previous file (or the defaults).

    python -m src.calibrate run [--force] [--report-only]
    python -m src.calibrate status
    python -m src.calibrate rollback
    python -m src.calibrate backfill 2025-26
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests

from src.data_fetcher import forecast_season
from src.engine import points_model as pm
from src.state import atomic_write_json, state_lock

logger = logging.getLogger(__name__)

API = "https://fantasy.premierleague.com/api"
VAASTAV = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
MIN_GAMEWEEKS = 8          # current-season walk-forward weeks before anything may change
HOLDOUT_GAMEWEEKS = 4      # most recent weeks kept out of tuning
FIRST_EVAL_GW = 4          # earlier weeks have too little history to forecast from
MIN_IMPROVEMENT = 0.005    # relative RMSE gain needed on the held-out weeks
DEADLINE_BUFFER_HOURS = 24
SEARCH_PASSES = 2
GRID = {
    "minutes_half_life": [0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    "rate_half_life": [5.0, 7.5, 10.0, 15.0, 25.0],
    "team_half_life": [4.0, 6.0, 8.0, 12.0, 20.0, 30.0, 50.0],
    "rate_prior_minutes": [100.0, 200.0, 400.0, 600.0, 900.0, 1500.0],
    "minutes_prior_matches": [0.1, 0.25, 0.5, 1.0, 2.0, 4.0],
    "team_prior_matches": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
    "home_advantage": [0.0, 0.05, 0.10, 0.15, 0.20],
}
POSITIONS = {"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}

Week = Tuple[str, int]  # (season, gameweek)


class Season:
    """Model history, fixtures and actual points for one season."""

    def __init__(self, name: str, history: pd.DataFrame, fixtures: List[dict], actuals: pd.DataFrame):
        self.name = name
        self.history = history
        self.fixtures = fixtures
        self.actuals = actuals.set_index(["gw", "element"])["points"]

    def weeks(self) -> List[int]:
        played = set(self.history["gw"].unique()) & set(self.actuals.index.get_level_values("gw"))
        return sorted(int(gw) for gw in played if gw >= FIRST_EVAL_GW)

    def errors(self, gw: int, config: pm.ModelConfig) -> List[float]:
        """Forecast minus actual for every previously seen player with a fixture."""
        state = pm.fit(self.history, gw, config)
        rows = self.history.loc[(self.history["gw"] == gw) & (self.history["matches"] > 0)]
        rows = rows.loc[rows["element"].isin(state.players.index)]
        players = [(int(r.element), int(r.element_type), int(r.team_id), 1.0) for r in rows.itertuples()]
        fixtures = [dict(f, finished=False) for f in self.fixtures if f.get("event") == gw]
        forecast = pm.predict(state, players, fixtures, [gw])
        actual = self.actuals.loc[gw]
        return [forecast[pid][gw] - float(actual[pid]) for pid, _, _, _ in players if pid in actual.index]


def _rmse(errors: Iterable[float]) -> Optional[float]:
    errors = list(errors)
    return round(math.sqrt(sum(e * e for e in errors) / len(errors)), 4) if errors else None


def _metrics(errors: List[float]) -> Dict[str, Any]:
    if not errors:
        return {"players": 0, "rmse": None, "mae": None, "bias": None}
    return {"players": len(errors), "rmse": _rmse(errors),
            "mae": round(sum(map(abs, errors)) / len(errors), 4),
            "bias": round(sum(errors) / len(errors), 4)}


class Backtest:
    def __init__(self, seasons: List[Season]):
        self.seasons = {s.name: s for s in seasons}
        self._cache: Dict[Tuple[pm.ModelConfig, Week], List[float]] = {}

    def errors(self, config: pm.ModelConfig, weeks: Iterable[Week]) -> List[float]:
        out: List[float] = []
        for season, gw in weeks:
            key = (config, (season, gw))
            if key not in self._cache:
                self._cache[key] = self.seasons[season].errors(gw, config)
            out.extend(self._cache[key])
        return out

    def rmse(self, config: pm.ModelConfig, weeks: List[Week]) -> float:
        return _rmse(self.errors(config, weeks))

    def search(self, start: pm.ModelConfig, weeks: List[Week]) -> pm.ModelConfig:
        """Coordinate descent over GRID, keeping a change only if it lowers RMSE."""
        best, best_rmse = start, self.rmse(start, weeks)
        for _ in range(SEARCH_PASSES):
            improved = False
            for field, values in GRID.items():
                for value in values:
                    candidate = replace(best, **{field: value})
                    if candidate == best:
                        continue
                    score = self.rmse(candidate, weeks)
                    if score < best_rmse - 1e-9:
                        best, best_rmse, improved = candidate, score, True
                logger.info("Searched %s: RMSE %.4f", field, best_rmse)
            if not improved:
                break
        return best


# ---------------------------------------------------------------------------
# Data loading


def _public_json(endpoint: str) -> Any:
    response = requests.get(f"{API}/{endpoint}/", timeout=30)
    response.raise_for_status()
    return response.json()


def load_current_season(state_dir: Path, bootstrap: Dict[str, Any], fixtures: List[dict]) -> Optional[Season]:
    season = forecast_season(bootstrap.get("events", []))
    finalized = [e["id"] for e in bootstrap.get("events", []) if e.get("finished") and e.get("data_checked")]
    if not season or not finalized:
        return None
    cache = Path(state_dir) / "event_live"
    history = pm.load_event_history(lambda gw: _public_json(f"event/{gw}/live"), bootstrap,
                                    max(finalized) + 1, cache, season)
    actuals = []
    for gw in finalized:
        feed = json.loads((cache / season / f"gw{gw:02}.json").read_text(encoding="utf-8"))
        actuals.extend({"gw": gw, "element": row["id"], "points": row["stats"].get("total_points", 0)}
                       for row in feed.get("elements", []))
    return Season(season, history, fixtures, pd.DataFrame(actuals))


def convert_vaastav(merged_gw: pd.DataFrame, teams: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """vaastav merged_gw rows (one per player per fixture) to model history and actuals."""
    team_ids = dict(zip(teams["name"], teams["id"]))
    df = merged_gw.loc[merged_gw["position"].isin(POSITIONS)].copy()
    df["element_type"] = df["position"].map(POSITIONS)
    df["team_id"] = df["team"].map(team_ids)
    if df["team_id"].isna().any():
        raise ValueError(f"Unknown teams in merged_gw: {sorted(df.loc[df['team_id'].isna(), 'team'].unique())}")
    df["gw"] = df["round"].astype(int)
    df["matches"] = 1
    summed = ["matches", "minutes", "starts", "expected_goals_conceded", *pm.RATE_COLUMNS, "total_points"]
    for column in summed:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0.0)
    grouped = df.groupby(["element", "gw"]).agg(
        {**{c: "sum" for c in summed}, "element_type": "last", "team_id": "last"}).reset_index()
    history = grouped[list(pm.HISTORY_COLUMNS)].astype({"element": int, "gw": int, "element_type": int,
                                                         "team_id": int})
    actuals = grouped[["gw", "element", "total_points"]].rename(columns={"total_points": "points"})
    return history, actuals


def backfill(season: str, state_dir: Path) -> Path:
    """Download a finished season from vaastav/Fantasy-Premier-League for calibration."""
    if not (len(season) == 7 and season[4] == "-"):
        raise ValueError("Season must look like 2025-26")

    def get(path: str) -> str:
        response = requests.get(f"{VAASTAV}/{season}/{path}", timeout=60)
        response.raise_for_status()
        return response.text

    merged = pd.read_csv(io.StringIO(get("gws/merged_gw.csv")))
    teams = pd.read_csv(io.StringIO(get("teams.csv")))
    fixtures = pd.read_csv(io.StringIO(get("fixtures.csv")))
    history, actuals = convert_vaastav(merged, teams)
    fixtures = fixtures.dropna(subset=["event"])
    fixture_rows = [{"event": int(f.event), "team_h": int(f.team_h), "team_a": int(f.team_a)}
                    for f in fixtures.itertuples()]
    name = f"{season[:4]}-{int(season[:4]) + 1}"
    out = Path(state_dir) / "backfill" / name
    out.mkdir(parents=True, exist_ok=True)
    history.to_csv(out / "history.csv", index=False)
    actuals.to_csv(out / "actuals.csv", index=False)
    atomic_write_json(out / "fixtures.json", {"fixtures": fixture_rows}, mode=0o644)
    return out


def load_backfills(state_dir: Path, exclude: Optional[str]) -> List[Season]:
    seasons = []
    for folder in sorted((Path(state_dir) / "backfill").glob("*")):
        if folder.name == exclude or not (folder / "history.csv").exists():
            continue
        fixtures = json.loads((folder / "fixtures.json").read_text(encoding="utf-8"))["fixtures"]
        seasons.append(Season(folder.name, pd.read_csv(folder / "history.csv"), fixtures,
                              pd.read_csv(folder / "actuals.csv")))
    return seasons


# ---------------------------------------------------------------------------
# Config files


def _config_dir(state_dir: Path) -> Path:
    return Path(state_dir) / "model_config"


def _read_active(root: Path) -> Dict[str, Any]:
    try:
        return json.loads((root / "active.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"file": None, "history": []}


def _write_config(root: Path, config: pm.ModelConfig, previous: pm.ModelConfig, evidence: Dict[str, Any],
                  now: datetime) -> str:
    active = _read_active(root)
    name = f"{now.date().isoformat()}.json"
    suffix = 2
    while (root / name).exists():
        name = f"{now.date().isoformat()}-{suffix}.json"
        suffix += 1
    atomic_write_json(root / name, {
        "created_at": now.isoformat(),
        "config": asdict(config),
        "replaces": {"file": active.get("file"), "config": asdict(previous)},
        "evidence": evidence,
    }, mode=0o644)
    history = list(active.get("history") or [])
    history.append(name)
    atomic_write_json(root / "active.json", {"file": name, "history": history}, mode=0o644)
    return name


def rollback(state_dir: Path) -> Optional[str]:
    """Activate the previous config file, or the ModelConfig defaults if there is none."""
    root = _config_dir(state_dir)
    with state_lock(root / "active.json"):
        active = _read_active(root)
        history = list(active.get("history") or [])
        if history:
            history.pop()
        current = history[-1] if history else None
        atomic_write_json(root / "active.json", {"file": current, "history": history}, mode=0o644)
    return current


# ---------------------------------------------------------------------------
# Calibration run


def _next_deadline(bootstrap: Dict[str, Any], now: datetime) -> Optional[datetime]:
    upcoming = []
    for event in bootstrap.get("events", []):
        try:
            deadline = datetime.fromisoformat(event["deadline_time"].replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError):
            continue
        if deadline > now:
            upcoming.append(deadline)
    return min(upcoming) if upcoming else None


def calibrate(seasons: List[Season], current: str, active: pm.ModelConfig, *,
              allow_change: bool) -> Dict[str, Any]:
    """Search for better settings and decide whether they may replace ``active``."""
    backtest = Backtest(seasons)
    by_season = {s.name: s.weeks() for s in seasons}
    current_weeks = [(current, gw) for gw in by_season.get(current, [])]
    report: Dict[str, Any] = {
        "current_season": current,
        "evaluated_gameweeks": {name: len(weeks) for name, weeks in by_season.items()},
        "min_current_season_gameweeks": MIN_GAMEWEEKS,
        "active_config": asdict(active),
    }
    if len(current_weeks) < MIN_GAMEWEEKS:
        report.update(decision="report_only",
                      reason=f"{len(current_weeks)} of {MIN_GAMEWEEKS} current-season gameweeks evaluated")
        if current_weeks:
            report["active_metrics"] = _metrics(backtest.errors(active, current_weeks))
        return report

    holdout = current_weeks[-HOLDOUT_GAMEWEEKS:]
    tuning = [(name, gw) for name, weeks in by_season.items() for gw in weeks if (name, gw) not in holdout]
    candidate = backtest.search(active, tuning)
    active_holdout = backtest.errors(active, holdout)
    candidate_holdout = backtest.errors(candidate, holdout)
    evidence = {
        "tuning_gameweeks": len(tuning),
        "holdout_gameweeks": [f"{s} GW{gw}" for s, gw in holdout],
        "tuning": {"active": _metrics(backtest.errors(active, tuning)),
                   "candidate": _metrics(backtest.errors(candidate, tuning))},
        "holdout": {"active": _metrics(active_holdout), "candidate": _metrics(candidate_holdout)},
    }
    gain = 1 - _rmse(candidate_holdout) / _rmse(active_holdout)
    evidence["holdout_rmse_improvement"] = round(gain, 4)
    report.update(candidate_config=asdict(candidate), evidence=evidence)
    if candidate == active:
        report.update(decision="keep", reason="no setting in the grid lowers tuning error")
    elif gain < MIN_IMPROVEMENT:
        report.update(decision="keep",
                      reason=f"held-out RMSE gain {gain:.2%} is below the {MIN_IMPROVEMENT:.1%} threshold")
    elif not allow_change:
        report.update(decision="recommend", reason="better on held-out weeks; not applied (report only)")
    else:
        report.update(decision="apply", reason=f"held-out RMSE improved by {gain:.2%}")
    return report


def run(state_dir: Path, *, force: bool = False, report_only: bool = False,
        now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    root = _config_dir(state_dir)
    bootstrap = _public_json("bootstrap-static")
    finalized = [e["id"] for e in bootstrap["events"] if e.get("finished") and e.get("data_checked")]
    latest = max(finalized, default=0)
    previous = {}
    try:
        previous = json.loads((root / "last_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    active = pm.active_config(root)
    if (not force and previous.get("latest_finalized_gw") == latest
            and previous.get("active_config") == asdict(active) and previous.get("decision") != "deferred"):
        return {"decision": "skipped", "reason": f"no new finalized gameweek since GW{latest}"}

    current = load_current_season(state_dir, bootstrap, _public_json("fixtures"))
    if current is None:
        return {"decision": "skipped", "reason": "no finalized gameweeks this season"}
    seasons = [current, *load_backfills(state_dir, exclude=current.name)]
    report = calibrate(seasons, current.name, active, allow_change=not report_only)
    report.update(generated_at=now.isoformat(), latest_finalized_gw=latest)

    if report["decision"] == "apply":
        deadline = _next_deadline(bootstrap, now)
        if deadline is not None and deadline - now < timedelta(hours=DEADLINE_BUFFER_HOURS):
            report.update(decision="deferred",
                          reason=f"next deadline {deadline.isoformat()} is within {DEADLINE_BUFFER_HOURS}h")
        else:
            with state_lock(root / "active.json"):
                candidate = pm.ModelConfig(**report["candidate_config"])
                report["applied_file"] = _write_config(root, candidate, active, report["evidence"], now)
            _notify_applied(report)
    atomic_write_json(root / "last_report.json", report, mode=0o644)
    return report


def _notify_applied(report: Dict[str, Any]) -> None:
    try:
        from src.notifier.telegram import TelegramNotifier

        old, new = report["active_config"], report["candidate_config"]
        changes = "\n".join(f"• {k}: {old[k]} → {new[k]}" for k in new if new[k] != old[k])
        holdout = report["evidence"]["holdout"]
        TelegramNotifier().send_message(
            "🧪 *Points model recalibrated*\n\n"
            f"{changes}\n\n"
            f"Held-out RMSE {holdout['active']['rmse']} → {holdout['candidate']['rmse']} "
            f"({', '.join(report['evidence']['holdout_gameweeks'])}).\n"
            f"Saved as model\\_config/{report['applied_file']}. Undo with "
            "`python -m src.calibrate rollback`."
        )
    except Exception as exc:
        logger.warning("Could not send calibration alert (%s)", type(exc).__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state-dir", type=Path, default=Path(os.getenv("STATE_DIR", "data")))
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="backtest settings and apply them if they pass every check")
    run_cmd.add_argument("--force", action="store_true", help="run even if no new gameweek has finished")
    run_cmd.add_argument("--report-only", action="store_true", help="never change the active settings")
    commands.add_parser("status", help="show the active settings and the last calibration result")
    commands.add_parser("rollback", help="switch back to the previous settings")
    fill = commands.add_parser("backfill", help="download a finished season for calibration")
    fill.add_argument("season", help="vaastav season folder, e.g. 2025-26")
    args = parser.parse_args()

    if args.command == "run":
        report = run(args.state_dir, force=args.force, report_only=args.report_only)
        print(f"{report['decision']}: {report.get('reason', '')}")
        if "evidence" in report:
            print(json.dumps(report["evidence"], indent=2))
    elif args.command == "status":
        root = _config_dir(args.state_dir)
        active = _read_active(root)
        print(f"Active file: {active.get('file') or 'none (ModelConfig defaults)'}")
        print(json.dumps(asdict(pm.active_config(root)), indent=2))
        try:
            last = json.loads((root / "last_report.json").read_text(encoding="utf-8"))
            print(f"Last run {last.get('generated_at')}: {last.get('decision')} ({last.get('reason')})")
        except (OSError, ValueError):
            print("No calibration run yet.")
    elif args.command == "rollback":
        current = rollback(args.state_dir)
        print(f"Active settings: {current or 'ModelConfig defaults'}")
    elif args.command == "backfill":
        out = backfill(args.season, args.state_dir)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
