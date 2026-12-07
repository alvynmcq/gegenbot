"""Weekly champion/challenger loop for the learned forecast model.

1. Rebuild the training set: past vaastav seasons plus this season's finished weeks.
2. Hold out the latest ``HOLDOUT_WEEKS`` finished gameweeks. Pick the challenger
   recipe (direct vs minutes x points-if-playing, two sizes) on the
   ``VALIDATION_WEEKS`` before them.
3. Fit the challenger's and the champion's recipes on the same data (everything
   before the held-out weeks), and score both and FPL's ep_next on those weeks.
   The champion's saved model has already seen some of those weeks, so its recipe
   is refitted at the same cut-off to keep the comparison fair.
4. Promote the challenger only with ``MARGIN`` lower RMSE and wins in at least
   two thirds of the held-out weeks. If the challenger uses the champion's recipe,
   or loses, the champion's recipe is refitted on all data, including the newest
   weeks, and stays champion.
5. Save every model with its date, scores and feature list; log the decision.

Nothing switches within ``DEADLINE_BUFFER_HOURS`` of a deadline, and any failure
leaves the current champion (or ep_next) in place.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from src.data_fetcher import forecast_season
from src.engine import points_model as pm
from src.learning import data
from src.learning.features import season_frame
from src.learning.model import RECIPES, LearnedModel
from src.learning.store import Store
from src.state import atomic_write_json

logger = logging.getLogger(__name__)

API = "https://fantasy.premierleague.com/api"
HOLDOUT_WEEKS = 6
VALIDATION_WEEKS = 6
MIN_EVAL_GW = 4
MARGIN = 0.01
DEADLINE_BUFFER_HOURS = 24
TOP_PLAYERS = 20

Weekly = Dict[int, Tuple[float, int]]  # order key -> (sum of squared errors, rows)


def _public_json(endpoint: str) -> Any:
    response = requests.get(f"{API}/{endpoint}/", timeout=30)
    response.raise_for_status()
    return response.json()


def weekly_errors(frame: pd.DataFrame, predictions: np.ndarray) -> Weekly:
    errors = (np.asarray(predictions, dtype=float) - frame["points"].to_numpy()) ** 2
    grouped = pd.DataFrame({"order": frame["order"].to_numpy(), "se": errors}).groupby("order")["se"]
    return {int(k): (float(v.sum()), int(v.count())) for k, v in grouped}


def pooled_rmse(weekly: Weekly) -> Optional[float]:
    rows = sum(n for _, n in weekly.values())
    return round(math.sqrt(sum(s for s, _ in weekly.values()) / rows), 4) if rows else None


def top_points(frame: pd.DataFrame, predictions: np.ndarray) -> Optional[float]:
    """Mean actual points of the top ``TOP_PLAYERS`` by forecast, averaged over weeks."""
    ranked = pd.DataFrame({"order": frame["order"].to_numpy(), "pred": np.asarray(predictions, dtype=float),
                           "points": frame["points"].to_numpy()})
    if ranked.empty:
        return None
    weekly = ranked.groupby("order").apply(lambda g: g.nlargest(TOP_PLAYERS, "pred")["points"].mean())
    return round(float(weekly.mean()), 3)


def decide(challenger: Weekly, champion: Optional[Weekly], same_recipe: bool,
           challenger_top: Optional[float] = None, champion_top: Optional[float] = None) -> Tuple[str, str]:
    if champion is None:
        return "promote", "no champion yet"
    if same_recipe:
        return "refresh", "challenger uses the champion's recipe; champion refitted on the newest weeks"
    ours, theirs = pooled_rmse(challenger), pooled_rmse(champion)
    wins = sum(challenger[k][0] / challenger[k][1] < champion[k][0] / champion[k][1] for k in challenger)
    summary = f"held-out RMSE {ours} vs {theirs}, better in {wins}/{len(challenger)} weeks"
    if challenger_top is not None and champion_top is not None:
        summary += f", top-{TOP_PLAYERS} points {challenger_top} vs {champion_top}"
    # Lower error from shrinking the best players' forecasts is not an improvement.
    top_ok = challenger_top is None or champion_top is None or challenger_top >= champion_top
    if ours <= theirs * (1 - MARGIN) and wins * 3 >= len(challenger) * 2 and top_ok:
        return "promote", summary
    return "keep", f"{summary}; needs {MARGIN:.0%} lower RMSE, 2/3 of weeks and no weaker top {TOP_PLAYERS}"


def _order(frame: pd.DataFrame) -> pd.Series:
    return frame["season"].str[:4].astype(int) * 100 + frame["gw"].astype(int)


def build_dataset(state_dir: Path, bootstrap: Dict[str, Any], fixtures: List[dict],
                  config: pm.ModelConfig) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    season = forecast_season(bootstrap["events"])
    finalized = [e["id"] for e in bootstrap["events"] if e.get("finished") and e.get("data_checked")]
    vaastav_root = Path(state_dir) / "vaastav"
    current_name = data.vaastav_name(season)
    data.download_vaastav([*data.PAST_SEASONS, current_name], vaastav_root, refresh=[current_name])
    # Make sure every finished week of this season is cached locally.
    pm.load_event_history(lambda gw: _public_json(f"event/{gw}/live"), bootstrap, max(finalized) + 1,
                          Path(state_dir) / "event_live", season)
    insights_root = Path(state_dir) / "core_insights_history"
    data.download_core_insights([*data.PAST_SEASONS, current_name], insights_root, refresh=[current_name])
    seasons = [data.load_vaastav_season(vaastav_root, s, insights_root) for s in data.PAST_SEASONS]
    seasons.append(data.current_season(season, bootstrap, fixtures, state_dir, vaastav_root, insights_root))
    current = seasons[-1]
    current["history"] = current["history"].loc[current["history"]["gw"].isin(finalized)]
    frame = pd.concat([season_frame(s, config) for s in seasons], ignore_index=True)
    frame["order"] = _order(frame)
    info = {"season": season, "latest_finalized": max(finalized),
            "rows_by_season": frame.groupby("season").size().to_dict(),
            "availability_coverage": frame.groupby("season")["status_code"].apply(
                lambda c: round(float(c.notna().mean()), 3)).to_dict(),
            "xp_check": data.xp_agreement(season, state_dir, vaastav_root)}
    return frame, info


def evaluate(frame: pd.DataFrame, champion: Optional[str], config: pm.ModelConfig) -> Dict[str, Any]:
    """``champion`` is the champion's recipe name: only its recipe is refitted and compared."""
    keys = sorted(frame.loc[frame["gw"] >= MIN_EVAL_GW, "order"].unique())
    if len(keys) < HOLDOUT_WEEKS + VALIDATION_WEEKS:
        raise ValueError(f"Only {len(keys)} evaluable gameweeks")
    holdout, validation = keys[-HOLDOUT_WEEKS:], keys[-HOLDOUT_WEEKS - VALIDATION_WEEKS:-HOLDOUT_WEEKS]
    val_rows = frame["order"].isin(validation)
    hold_rows = frame["order"].isin(holdout)

    validation_rmse = {}
    for name in RECIPES:
        model = LearnedModel.fit(frame.loc[frame["order"] < validation[0]], name, config)
        validation_rmse[name] = pooled_rmse(weekly_errors(frame.loc[val_rows], model.predict(frame.loc[val_rows])))
        logger.info("Validation RMSE %s: %s", name, validation_rmse[name])
    recipe = min(validation_rmse, key=validation_rmse.get)

    train, test = frame.loc[frame["order"] < holdout[0]], frame.loc[hold_rows]
    predictions = {"challenger": LearnedModel.fit(train, recipe, config).predict(test)}
    same_recipe = champion is not None and champion == recipe
    if champion is not None:
        predictions["champion"] = (predictions["challenger"] if same_recipe else
                                   LearnedModel.fit(train, champion, config).predict(test))
    challenger = weekly_errors(test, predictions["challenger"])
    champion_weekly = weekly_errors(test, predictions["champion"]) if champion is not None else None

    # Four-way comparison on the rows where FPL's ep_next is known.
    known = test["ep_next"].notna().to_numpy()
    common, common_scores, common_top = test.loc[known], {}, {}
    if known.any():
        columns = {"ep_next": common["ep_next"].to_numpy(), "points_model": common["pm_xp"].to_numpy(),
                   **{name: pred[known] for name, pred in predictions.items()}}
        common_scores = {name: pooled_rmse(weekly_errors(common, values)) for name, values in columns.items()}
        common_top = {name: top_points(common, values) for name, values in columns.items()}
    top = {"points_model": top_points(test, test["pm_xp"].to_numpy()),
           **{name: top_points(test, pred) for name, pred in predictions.items()}}
    decision, reason = decide(challenger, champion_weekly, same_recipe, top["challenger"], top.get("champion"))
    return {
        "recipe": recipe, "validation_rmse": validation_rmse, "decision": decision, "reason": reason,
        "holdout_weeks": [_label(k) for k in holdout], "validation_weeks": [_label(k) for k in validation],
        "holdout_rmse": {"challenger": pooled_rmse(challenger),
                         "champion": pooled_rmse(champion_weekly) if champion_weekly else None},
        "holdout_rmse_by_week": {_label(k): {"challenger": round(math.sqrt(s / n), 4),
                                             **({"champion": round(math.sqrt(champion_weekly[k][0] / champion_weekly[k][1]), 4)}
                                                if champion_weekly else {})}
                                 for k, (s, n) in challenger.items()},
        "holdout_rmse_where_ep_next_known": {**common_scores, "rows": int(len(common))},
        "holdout_top_points": top,
        "holdout_top_points_where_ep_next_known": common_top,
        "training_rows": int(len(train)),
    }


def _label(order: int) -> str:
    return f"{order // 100} GW{order % 100}"


def _next_deadline(bootstrap: Dict[str, Any], now: datetime) -> Optional[datetime]:
    deadlines = []
    for event in bootstrap.get("events", []):
        try:
            deadline = datetime.fromisoformat(event["deadline_time"].replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if deadline > now:
            deadlines.append(deadline)
    return min(deadlines, default=None)


def _log(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}\n")


def _telegram(text: str) -> None:
    try:
        from src.notifier.telegram import TelegramNotifier

        TelegramNotifier().send_message(text)
    except Exception as exc:
        logger.warning("Telegram alert failed (%s)", type(exc).__name__)


def run(state_dir: Path, models_dir: Path, log_path: Path, *, force: bool = False,
        now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    store = Store(models_dir)
    store.root.mkdir(parents=True, exist_ok=True)
    state_path = store.root / "state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    try:
        bootstrap = _public_json("bootstrap-static")
        latest = max((e["id"] for e in bootstrap["events"] if e.get("finished") and e.get("data_checked")), default=0)
        if latest == 0:
            return {"decision": "skipped", "reason": "no finalized gameweek this season yet"}
        if not force and state.get("latest_finalized") == latest and state.get("decision") != "deferred":
            atomic_write_json(state_path, state, mode=0o644)
            return {"decision": "skipped", "reason": f"no new finalized gameweek since GW{latest}"}

        started = time.monotonic()
        config = pm.active_config(Path(state_dir) / "model_config")
        frame, info = build_dataset(state_dir, bootstrap, _public_json("fixtures"), config)
        # Only the recipe is needed, so a champion saved before a feature change still counts.
        champion = store.champion_recipe()
        result = evaluate(frame, champion, config)
        result.update(info, created_at=now.isoformat(), points_model_config=asdict(config))

        winner = result["recipe"] if result["decision"] == "promote" else (
            champion if champion else result["recipe"])
        challenger_dir = store.new_dir(now)
        final = LearnedModel.fit(frame, result["recipe"], config)
        final.save(challenger_dir, {**result, "role": "challenger", "trained_through": _label(int(frame["order"].max()))})
        new_champion = challenger_dir.name if winner == result["recipe"] else None
        if new_champion is None:
            refresh_dir = store.new_dir(now)
            LearnedModel.fit(frame, winner, config).save(
                refresh_dir, {**result, "role": "champion_refresh", "trained_through": _label(int(frame["order"].max()))})
            new_champion = refresh_dir.name
            result["reason"] += "; champion refitted on the newest weeks"

        deadline = _next_deadline(bootstrap, now)
        if deadline is not None and deadline - now < timedelta(hours=DEADLINE_BUFFER_HOURS):
            result.update(decision="deferred", reason=f"{result['reason']}; deadline {deadline:%a %H:%M} UTC "
                          f"is within {DEADLINE_BUFFER_HOURS}h, so nothing switched")
        else:
            store.set_champion(new_champion)
            result["champion"] = new_champion
        result["seconds"] = round(time.monotonic() - started)
        result["pruned"] = store.prune()
        state.update(latest_finalized=latest, decision=result["decision"], last_run=now.isoformat())

        scores = result["holdout_rmse_where_ep_next_known"]
        _log(log_path, (
            f"GW{latest} decision={result['decision']} recipe={result['recipe']} champion={result.get('champion')} "
            f"holdout_rmse challenger={result['holdout_rmse']['challenger']} champion={result['holdout_rmse']['champion']} "
            f"| where ep_next known ({scores.get('rows')} rows): {', '.join(f'{k}={v}' for k, v in scores.items() if k != 'rows')} "
            f"| top-{TOP_PLAYERS} points {', '.join(f'{k}={v}' for k, v in result['holdout_top_points'].items())} "
            f"| xP check {info['xp_check'] or 'no overlap with snapshots yet'} | {result['reason']}"))
        if result["decision"] == "promote":
            _telegram(f"🤖 *New forecast champion* ({result['recipe']})\n\n{result['reason']}.\n"
                      f"Undo with `python -m src.learning rollback`.")
        return result
    except Exception as exc:
        logger.exception("Learning run failed")
        _log(log_path, f"decision=failed champion={store.current()} unchanged | {type(exc).__name__}: {exc}")
        _telegram(f"⚠️ *Forecast model training failed*\n\n{type(exc).__name__}: {exc}\n"
                  "The current champion (or ep\\_next) stays in use.")
        state["decision"] = "failed"
        return {"decision": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        atomic_write_json(state_path, state, mode=0o644)

