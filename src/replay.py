"""Freeze pre-deadline decisions and score them later, without a live account."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
import json
from math import isfinite, sqrt
from pathlib import Path
from random import Random
import re
from statistics import mean

import requests

from src.data_fetcher import forecast_season
from src.state import atomic_write_json, state_lock

API = "https://fantasy.premierleague.com/api"
VERSION = 1
FORECAST_MODELS = ("gegenbot", "official_ep_next", "season_ppg")
HEAD_TO_HEAD = ("points_model", "official_ep_next")
# Decisions where the LLM answered: in charge, or limited to vetoes with its pick recorded.
DIRECTOR_SOURCES = ("LLM_DIRECTOR", "SOLVER_DIRECTOR_VETOES")


def _timestamp(value):
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError("Replay timestamps must include a timezone")
    return timestamp


def _key(record):
    season, week = record["season"], record["gameweek"]
    if (not re.fullmatch(r"\d{4}-\d{4}", season) or int(season[:4]) + 1 != int(season[5:])
            or type(week) is not int or not 1 <= week <= 38):
        raise ValueError("Invalid replay season or gameweek")
    return season, week


def _path(root, key):
    season, week = key
    return Path(root) / season / f"gw{week:02}.json"


def _number(value):
    try:
        value = float(value)
        return value if isfinite(value) else None
    except (ValueError, TypeError):
        return None


def freeze_forecasts(players, bootstrap):
    """Freeze the three pre-deadline estimates on the same player IDs."""
    official = {element["id"]: _number(element.get("ep_next")) for element in bootstrap["elements"]}
    forecasts = {}
    for row in players.itertuples(index=False):
        forecasts[str(row.id)] = {
            "gegenbot": _number(row.xp),
            "official_ep_next": official.get(row.id),
            "season_ppg": round(row.points_per_game * row.fixtures_in_gw, 2),
            # Gegenbot's own points model, frozen even when it is not the primary forecast.
            "points_model": _number(getattr(row, "model_xp", None)),
            # Which input produced the Gegenbot number, so each source can be judged separately.
            "source": getattr(row, "xp_source", None),
            # The learned champion model, frozen even when it is not the primary forecast.
            "learned": _number(getattr(row, "learned_xp", None)),
            "blend": _number(getattr(row, "blend_xp", None)),
            "fplreview": _number(getattr(row, "review_xp", None)),
            "review_blend": _number(getattr(row, "review_blend_xp", None)),
            "hybrid": _number(getattr(row, "hybrid_xp", None)),
        }
        # Pre-deadline facts the historical archives lack, kept as training features.
        forecasts[str(row.id)]["known"] = {
            "price": _number(getattr(row, "cost_m", None)),
            "status": getattr(row, "status", None),
            "chance_of_playing": _number(getattr(row, "chance_of_playing_next_round", None)),
            "penalties_order": _number(getattr(row, "penalties_order", None)),
            "corners_order": _number(getattr(row, "corners_order", None)),
            "direct_freekicks_order": _number(getattr(row, "direct_freekicks_order", None)),
        }
    return forecasts


def freeze_pick(candidate, previous_hit):
    chip = candidate.active_chip
    return {
        "starters": [[p.id, p.element_type] for p in candidate.starters],
        "bench": [[p.id, p.element_type] for p in candidate.bench],
        "captain": candidate.captain.id,
        "vice": candidate.vice_captain.id,
        "chip": chip,
        "hit": 0 if chip in ("wildcard", "freehit") else previous_hit + candidate.hit_cost,
        "projected_net_xp": round(candidate.net_xp - (0 if chip in ("wildcard", "freehit") else previous_hit), 2),
    }


def capture_snapshot(root, *, season, gameweek, deadline, players, bootstrap, optimization,
                     decision=None, model=None, previous_hit=0, forced_chip=None, veto_count=0,
                     captured_at=None, provenance="gegenbot", director=None, pre_veto=None,
                     director_mode=None, solver_settings=None):
    """Keep the first frozen decision for a season and gameweek.

    ``director`` is the LLM's own decision when it differs from ``decision`` (the
    Director was limited to vetoes and its pick was only recorded). ``pre_veto``
    is the candidate set before any news veto forced a re-solve.
    """
    from src.engine.optimizer import optimizer_choice_index

    captured_at = captured_at or datetime.now(timezone.utc)
    if captured_at >= _timestamp(deadline):
        return None
    key = _key({"season": season, "gameweek": gameweek})
    path = _path(root, key)
    with state_lock(path):
        if path.exists():
            return path
        options = optimization.candidates
        baseline = options[optimizer_choice_index(optimization)]
        immediate = max(options, key=lambda c: c.net_xp)
        policies = {"optimizer_only": freeze_pick(baseline, previous_hit),
                    "immediate_xp": freeze_pick(immediate, previous_hit)}
        roll = next((c for c in options if not c.transfers_count and not c.active_chip), None)
        if roll is not None:
            policies["roll"] = freeze_pick(roll, previous_hit)
        source = decision.source if decision else None
        if director is None and source == "LLM_DIRECTOR":
            director = decision
        if director is not None and not forced_chip:
            policies["ai_director"] = freeze_pick(director.selected_candidate, previous_hit)
            index = director.selected_candidate_index
            if 0 <= index < len(options):
                # The Director's option as the solver built it: separates choosing an
                # option from overriding its captain or lineup chip.
                policies["ai_candidate"] = freeze_pick(options[index], previous_hit)
        if pre_veto is not None and pre_veto.candidates:
            policies["pre_veto_optimizer"] = freeze_pick(
                pre_veto.candidates[optimizer_choice_index(pre_veto)], previous_hit)
        snapshot = {
            "version": VERSION,
            "season": season,
            "gameweek": gameweek,
            "deadline": deadline,
            "captured_at": captured_at.isoformat(),
            "provenance": provenance,
            "forecasts": freeze_forecasts(players, bootstrap),
            "policies": policies,
            "director_source": source,
            "director_model": model if director is not None else None,
            "director_mode": director_mode,
            "forced_chip": forced_chip,
            "veto_count": veto_count,
            "solver_settings": solver_settings,
        }
        if datetime.now(timezone.utc) >= _timestamp(deadline) and provenance == "gegenbot":
            return None
        atomic_write_json(path, snapshot)
        return path


def _valid_formation(players):
    positions = Counter(position for _, position in players)
    return (positions[1] == 1 and 3 <= positions[2] <= 5 and 2 <= positions[3] <= 5
            and 1 <= positions[4] <= 3)


def score_pick(pick, actuals):
    """Score a legal selection using finalized official gameweek totals."""
    starters = [tuple(player) for player in pick["starters"]]
    bench = [tuple(player) for player in pick["bench"]]
    squad = starters + bench
    ids = {pid for pid, _ in squad}
    captain, vice = pick["captain"], pick["vice"]
    starter_ids = {pid for pid, _ in starters}
    chip, hits = pick["chip"], pick["hit"]
    if (len(starters) != 11 or len(bench) != 4 or len(ids) != 15 or not _valid_formation(starters)
            or Counter(pos for _, pos in squad) != {1: 2, 2: 5, 3: 5, 4: 3}
            or captain == vice or not {captain, vice} <= starter_ids
            or chip not in (None, "3xc", "bboost", "wildcard", "freehit")
            or type(hits) is not int or hits < 0 or hits % 4):
        raise ValueError("Invalid lineup in replay snapshot")
    if not ids <= actuals.keys():
        return None

    def played(pid):
        row = actuals[pid]
        return row["minutes"] > 0 or row.get("cards", 0) > 0

    if chip == "bboost":
        scoring = squad
    else:
        scoring = starters.copy()
        reserve_keeper = next(p for p in bench if p[1] == 1)
        keeper_index = next(i for i, p in enumerate(scoring) if p[1] == 1)
        if not played(scoring[keeper_index][0]) and played(reserve_keeper[0]):
            scoring[keeper_index] = reserve_keeper
        missing = [p for p in scoring if p[1] != 1 and not played(p[0])]
        reserves = [p for p in bench if p[1] != 1 and played(p[0])]
        # Try legal replacements in bench priority order, allowing a defender to
        # cover a missing defender when using an earlier attacker elsewhere.
        best = ()
        best_priority = ()
        for size in range(1, min(len(missing), len(reserves)) + 1):
            for added in combinations(reserves, size):
                priority = tuple(int(player in added) for player in reserves)
                if priority <= best_priority:
                    continue
                for removed in combinations(missing, size):
                    lineup = [p for p in scoring if p not in removed] + list(added)
                    if _valid_formation(lineup):
                        best, best_priority = lineup, priority
                        break
        if best:
            scoring = best

    points = sum(actuals[pid]["points"] for pid, _ in scoring if played(pid))
    armband = captain if actuals[captain]["minutes"] > 0 else vice
    if actuals[armband]["minutes"] > 0:
        points += actuals[armband]["points"] * (2 if chip == "3xc" else 1)
    return points - hits


def _metrics(rows):
    errors = [predicted - actual for predicted, actual in rows]
    bands = defaultdict(list)
    for predicted, actual in rows:
        band = "<2" if predicted < 2 else "2–<4" if predicted < 4 else "4–<6" if predicted < 6 else "6+"
        bands[band].append((predicted, actual))
    return {
        "samples": len(rows),
        "mae": round(mean(map(abs, errors)), 3),
        "rmse": round(sqrt(mean(error ** 2 for error in errors)), 3),
        "bias": round(mean(errors), 3),
        "calibration": {
            band: {"samples": len(pairs), "predicted": round(mean(p for p, _ in pairs), 3),
                   "actual": round(mean(a for _, a in pairs), 3)}
            for band, pairs in sorted(bands.items())
        },
    }


def _paired(deltas):
    if not deltas:
        return {"gameweeks": 0, "mean_delta": None, "bootstrap_95": None}
    interval = None
    if len(deltas) >= 8:
        rng = Random(0)
        draws = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(2000))
        interval = [round(draws[50], 3), round(draws[1949], 3)]
    return {
        "gameweeks": len(deltas), "mean_delta": round(mean(deltas), 3),
        "total_delta": sum(deltas), "wins": sum(d > 0 for d in deltas),
        "ties": sum(d == 0 for d in deltas), "losses": sum(d < 0 for d in deltas),
        "bootstrap_95": interval,
    }


def _validate_snapshot(snapshot):
    key = _key(snapshot)
    if snapshot["version"] != VERSION or _timestamp(snapshot["captured_at"]) >= _timestamp(snapshot["deadline"]):
        raise ValueError(f"Invalid pre-deadline snapshot for {key}")
    return key


def score_replay(snapshots, outcomes, trial=()):
    forecasts = defaultdict(list)
    by_source = defaultdict(list)
    head_to_head = defaultdict(list)
    projections = defaultdict(list)
    coverage = Counter()
    reports, seen, ai_deltas, roll_deltas, immediate_deltas = [], set(), [], [], []
    choice_deltas, override_deltas, veto_deltas, same_pick = [], [], [], []
    by_model = defaultdict(list)
    source_weeks, captaincy, transfers = defaultdict(list), [], []
    for snapshot in sorted(snapshots, key=_key):
        key = _validate_snapshot(snapshot)
        if key in seen:
            raise ValueError(f"Duplicate snapshot for {key}")
        seen.add(key)
        outcome = outcomes.get(key)
        if outcome is None:
            reports.append({"season": key[0], "gameweek": key[1], "status": "missing_outcome"})
            continue
        official_deadline = _timestamp(outcome["deadline"])
        if (_key(outcome) != key or outcome["version"] != VERSION or outcome["finalized"] is not True
                or _timestamp(outcome["collected_at"]) <= official_deadline
                or _timestamp(snapshot["captured_at"]) >= official_deadline):
            raise ValueError(f"Invalid finalized outcome for {key}")
        actuals = {int(pid): row for pid, row in outcome["players"].items()}
        if any(type(row["minutes"]) is not int or row["minutes"] < 0
               or type(row["points"]) is not int for row in actuals.values()):
            raise ValueError(f"Invalid player outcomes for {key}")
        for pid, predictions in snapshot["forecasts"].items():
            for model in FORECAST_MODELS:
                if _number(predictions.get(model)) is not None and int(pid) in actuals:
                    coverage[model] += 1
            gegenbot = _number(predictions.get("gegenbot"))
            if gegenbot is not None and int(pid) in actuals:
                by_source[predictions.get("source") or "unknown"].append(
                    (gegenbot, actuals[int(pid)]["points"]))
            pair = [_number(predictions.get(model)) for model in HEAD_TO_HEAD]
            if None not in pair and int(pid) in actuals:
                for model, prediction in zip(HEAD_TO_HEAD, pair):
                    head_to_head[model].append((prediction, actuals[int(pid)]["points"]))
            values = [_number(predictions.get(model)) for model in FORECAST_MODELS]
            if None in values or int(pid) not in actuals:
                continue
            for model, prediction in zip(FORECAST_MODELS, values):
                forecasts[model].append((prediction, actuals[int(pid)]["points"]))
        for source in CHALLENGER_SOURCES:
            rows = [(_number(p.get(source)), _number(p.get("official_ep_next")), actuals[int(pid)]["points"])
                    for pid, p in snapshot["forecasts"].items() if int(pid) in actuals]
            rows = [row for row in rows if None not in row]
            if rows:
                source_weeks[source].append({
                    "season": key[0], "gameweek": key[1], "samples": len(rows),
                    "rmse": round(sqrt(mean((c - a) ** 2 for c, _, a in rows)), 3),
                    "official_rmse": round(sqrt(mean((o - a) ** 2 for _, o, a in rows)), 3),
                    # Captaincy and transfers turn on the top of the ranking, not the error on
                    # fringe players: mean actual points of each forecast's top players.
                    "top": _top_mean(rows, 0), "official_top": _top_mean(rows, 1),
                })
        scores = {name: score_pick(pick, actuals) for name, pick in snapshot["policies"].items()}
        executed = _executed_policy(snapshot)
        captain = _captaincy(snapshot, executed, actuals)
        if captain is not None:
            captaincy.append(captain)
        transfer = _transfer_value(snapshot, executed, key, outcomes)
        if transfer is not None:
            transfers.append(transfer)
        for name, pick in snapshot["policies"].items():
            projected = _number(pick.get("projected_net_xp"))
            if projected is not None and scores[name] is not None:
                projections[name].append((projected, scores[name]))
        ai = scores.get("ai_director")
        baseline = scores.get("optimizer_only")
        candidate = scores.get("ai_candidate")
        pre_veto = scores.get("pre_veto_optimizer")
        roll = scores.get("roll")
        immediate = scores.get("immediate_xp")
        row = {"season": key[0], "gameweek": key[1], "status": "scored",
               "provenance": snapshot.get("provenance"), "scores": scores,
               "captured_at": snapshot["captured_at"], "deadline": outcome["deadline"],
               "director_source": snapshot.get("director_source"), "veto_count": snapshot.get("veto_count", 0),
               "solver_settings": snapshot.get("solver_settings")}
        if (ai is not None and baseline is not None and not snapshot.get("forced_chip")
                and snapshot.get("director_source") in DIRECTOR_SOURCES):
            row["ai_delta"] = ai - baseline
            ai_deltas.append(ai - baseline)
            by_model[snapshot.get("director_model") or "unknown"].append(ai - baseline)
            same_pick.append(_same_pick(snapshot["policies"]["ai_director"],
                                        snapshot["policies"]["optimizer_only"]))
            if candidate is not None:
                choice_deltas.append(candidate - baseline)
                override_deltas.append(ai - candidate)
        if pre_veto is not None and baseline is not None:
            row["veto_delta"] = baseline - pre_veto
            veto_deltas.append(baseline - pre_veto)
        if baseline is not None and roll is not None:
            roll_deltas.append(baseline - roll)
        if baseline is not None and immediate is not None:
            immediate_deltas.append(baseline - immediate)
        reports.append(row)
    return {
        "rounds": reports,
        "forecast_metrics_common_players": {model: _metrics(rows) for model, rows in forecasts.items()},
        "forecast_coverage": dict(coverage),
        "points_model_vs_official": {model: _metrics(rows) for model, rows in head_to_head.items()},
        # Each of Gegenbot's own forecasts against ep_next on the same players, per live
        # gameweek, and which one should drive next-gameweek picks.
        "forecasts_vs_official": {source: _source_summary(source_weeks[source]) for source in CHALLENGER_SOURCES},
        "next_gw_source": choose_next_gw_source(source_weeks, trial),
        "gegenbot_forecast_by_source": {source: _metrics(rows) for source, rows in sorted(by_source.items())},
        "team_projection_by_policy": {name: _metrics(rows) for name, rows in sorted(projections.items())},
        "optimizer_vs_roll": _paired(roll_deltas),
        "optimizer_vs_immediate_xp": _paired(immediate_deltas),
        "ai_director_vs_optimizer": _paired(ai_deltas),
        "director_breakdown": {
            # Picking a different solver option vs the solver's own choice.
            "option_choice": _paired(choice_deltas),
            # Captain/vice overrides (and lineup-chip rechecks) on top of the chosen option.
            "lineup_overrides": _paired(override_deltas),
            # Re-solving without news-vetoed players vs ignoring the news.
            "news_vetoes": _paired(veto_deltas),
            "same_pick_rate": round(mean(same_pick), 3) if same_pick else None,
        },
        # Hand-set solver weights per scored gameweek, with the solver's own pick score,
        # for reviewing later in the season. Nothing tunes them automatically.
        "solver_settings": _solver_settings_summary(reports),
        "director_verdict": director_verdict(_paired(ai_deltas)),
        # What the team actually played, judged on points rather than forecast error.
        "decision_quality": {"captaincy": _captaincy_summary(captaincy),
                             "transfers": _transfer_summary(transfers)},
        "director_models": {model: _paired(deltas) for model, deltas in sorted(by_model.items())},
    }


CAPTAIN_SOURCES = ("gegenbot", "official_ep_next", "points_model", "learned", "blend", "fplreview",
                   "review_blend", "hybrid")
TRANSFER_WEEKS = 3


def _executed_policy(snapshot):
    """The policy the bot submitted: the LLM's pick when it was in charge, else the solver's."""
    policies = snapshot["policies"]
    if snapshot.get("director_source") == "LLM_DIRECTOR" and "ai_director" in policies:
        return "ai_director"
    return "optimizer_only"


def _captaincy(snapshot, policy, actuals):
    """Captain points against the best starter, and what each forecast's top starter scored."""
    pick = snapshot["policies"].get(policy)
    if not pick:
        return None
    starters = [pid for pid, _ in pick["starters"]]
    if not set(starters) <= actuals.keys() or pick["captain"] not in actuals:
        return None
    played = [pid for pid in starters if actuals[pid]["minutes"] > 0]
    if not played:
        return None
    armband = pick["captain"] if actuals[pick["captain"]]["minutes"] > 0 else pick["vice"]
    row = {"gameweek": snapshot["gameweek"],
           "captain": actuals[armband]["points"] if actuals.get(armband, {}).get("minutes", 0) > 0 else 0,
           "best": max(actuals[pid]["points"] for pid in played)}
    forecasts = snapshot["forecasts"]
    for source in CAPTAIN_SOURCES:
        ranked = [(_number((forecasts.get(str(pid)) or {}).get(source)), pid) for pid in starters]
        ranked = [(xp, pid) for xp, pid in ranked if xp is not None]
        if len(ranked) == len(starters):
            row[source] = actuals[max(ranked)[1]]["points"]
    return row


def _captaincy_summary(rows):
    if not rows:
        return {"gameweeks": 0}
    summary = {"gameweeks": len(rows), "mean_captain_points": round(mean(r["captain"] for r in rows), 2),
               "mean_best_starter_points": round(mean(r["best"] for r in rows), 2),
               "picked_best": sum(r["captain"] == r["best"] for r in rows)}
    # Same weeks for every source, so the means are comparable.
    sources = [s for s in CAPTAIN_SOURCES if all(s in r for r in rows)]
    summary["by_forecast_top_starter"] = {s: round(mean(r[s] for r in rows), 2) for s in sources}
    summary["by_gameweek"] = rows
    return summary


def _squad(pick):
    return {pid for pid, _ in pick["starters"] + pick["bench"]}


def _transfer_value(snapshot, policy, key, outcomes):
    """Points the players bought scored minus those sold, this week and the next two, less the hit.

    Raw player totals, not lineup-adjusted: it measures the transfers, not selection.
    Wildcards and free hits are left out (whole-squad changes, no hit).
    """
    policies = snapshot["policies"]
    pick, roll = policies.get(policy), policies.get("roll")
    if not pick or not roll or pick.get("chip") in ("wildcard", "freehit"):
        return None
    bought, sold = _squad(pick) - _squad(roll), _squad(roll) - _squad(pick)
    if not bought:
        return None
    weeks = []
    for week in range(key[1], key[1] + TRANSFER_WEEKS):
        outcome = outcomes.get((key[0], week))
        if outcome is None:
            break
        points = {int(pid): row["points"] for pid, row in outcome["players"].items()}
        weeks.append(sum(points.get(pid, 0) for pid in bought) - sum(points.get(pid, 0) for pid in sold))
    if not weeks:
        return None
    return {"gameweek": key[1], "bought": sorted(bought), "sold": sorted(sold), "hit": pick["hit"],
            "weeks_scored": len(weeks), "net_points": sum(weeks) - pick["hit"], "by_week": weeks}


def _transfer_summary(rows):
    complete = [r for r in rows if r["weeks_scored"] == TRANSFER_WEEKS]
    return {
        "transfer_weeks": len(rows), "complete": len(complete),
        f"mean_net_points_{TRANSFER_WEEKS}gw": round(mean(r["net_points"] for r in complete), 2) if complete else None,
        "first_week_net_points": round(mean(r["by_week"][0] - r["hit"] for r in rows), 2) if rows else None,
        "by_gameweek": rows,
    }


TOP_PLAYERS = 20
CHALLENGER_SOURCES = ("points_model", "learned", "blend", "fplreview", "review_blend", "hybrid")
SELECT_GAMEWEEKS = 4


def _top_mean(rows, column):
    top = sorted(rows, key=lambda row: row[column], reverse=True)[:TOP_PLAYERS]
    return round(mean(row[-1] for row in top), 3)


def _pooled_rmse(weeks, name):
    samples = sum(w["samples"] for w in weeks)
    return round(sqrt(sum(w[name] ** 2 * w["samples"] for w in weeks) / samples), 3) if samples else None


def _window(weeks):
    return sorted(weeks, key=lambda w: (w.get("season", ""), w["gameweek"]))[-SELECT_GAMEWEEKS:]


def _source_summary(weeks):
    window = _window(weeks)
    return {
        "gameweeks": len(weeks),
        "rmse": _pooled_rmse(weeks, "rmse"), "official_rmse": _pooled_rmse(weeks, "official_rmse"),
        "top_gap": round(mean(w["top"] - w["official_top"] for w in weeks), 3) if weeks else None,
        f"latest_{SELECT_GAMEWEEKS}": {
            "rmse": _pooled_rmse(window, "rmse"), "official_rmse": _pooled_rmse(window, "official_rmse"),
            "top_gap": round(mean(w["top"] - w["official_top"] for w in window), 3) if window else None,
        },
        "by_gameweek": weeks,
    }


SOURCE_SETTING = {"points_model": "model", "learned": "learned", "blend": "blend", "fplreview": "fplreview",
                  "review_blend": "review_blend", "hybrid": "hybrid"}
# Forecasts that need a fresh FPL Review export; ``fallback`` excludes them.
REVIEW_SOURCES = ("fplreview", "review_blend", "hybrid")
# Trusted outside sources start in use, on trial, until their first SELECT_GAMEWEEKS live
# gameweeks are scored; then they must qualify like any other forecast.
TRIAL_SOURCES = ("fplreview",)


def choose_next_gw_source(source_weeks, trial=()):
    """ep_next, unless one of Gegenbot's forecasts has beaten it live on both counts.

    A forecast qualifies with ``SELECT_GAMEWEEKS`` scored live gameweeks in which it
    had lower pooled RMSE than ep_next on the same players AND its top
    ``TOP_PLAYERS`` scored at least as many actual points on average. Lower error
    alone is not enough: a 2023-26 backtest found the learned model's lower RMSE
    came with weaker top-of-ranking picks. Among qualifiers the larger top-player
    gain wins. Both forecasts keep being frozen, so the choice follows the evidence.

    A source in ``trial`` (an outside forecast whose input is present) is used until
    it has ``SELECT_GAMEWEEKS`` scored weeks. ``fallback`` is the best choice that
    does not depend on an outside source, for a week whose input is missing.
    """
    verdicts, best, best_own = {}, None, None
    for source in CHALLENGER_SOURCES:
        window = _window(source_weeks.get(source, []))
        if len(window) < SELECT_GAMEWEEKS:
            verdicts[source] = f"{len(window)} of {SELECT_GAMEWEEKS} live gameweeks scored"
            continue
        rmse, official = _pooled_rmse(window, "rmse"), _pooled_rmse(window, "official_rmse")
        gap = round(mean(w["top"] - w["official_top"] for w in window), 3)
        detail = f"RMSE {rmse} vs ep_next {official}, top-{TOP_PLAYERS} points gap {gap:+}"
        if rmse < official and gap >= 0:
            verdicts[source] = f"beats ep_next ({detail})"
            if best is None or gap > best[1]:
                best = (source, gap)
            if source not in REVIEW_SOURCES and (best_own is None or gap > best_own[1]):
                best_own = (source, gap)
        else:
            verdicts[source] = f"does not beat ep_next ({detail})"
    fallback = SOURCE_SETTING[best_own[0]] if best_own else "ep_next"
    source = SOURCE_SETTING[best[0]] if best else "ep_next"
    for name in trial:
        scored = len(_window(source_weeks.get(name, [])))
        if scored < SELECT_GAMEWEEKS:
            verdicts[name] = f"on trial: {scored} of {SELECT_GAMEWEEKS} live gameweeks scored"
            source = SOURCE_SETTING[name]
    return {"source": source, "verdicts": verdicts, "fallback": fallback}


def _solver_settings_summary(rounds):
    groups = {}
    for row in rounds:
        if row.get("status") != "scored":
            continue
        settings = row.get("solver_settings")
        key = json.dumps(settings, sort_keys=True)
        group = groups.setdefault(key, {"settings": settings, "gameweeks": [], "optimizer_scores": []})
        group["gameweeks"].append(row["gameweek"])
        if row["scores"].get("optimizer_only") is not None:
            group["optimizer_scores"].append(row["scores"]["optimizer_only"])
    for group in groups.values():
        scores = group.pop("optimizer_scores")
        group["mean_optimizer_score"] = round(mean(scores), 2) if scores else None
    return list(groups.values())


def _same_pick(a, b):
    keys = ("starters", "bench", "captain", "vice", "chip", "hit")
    return all(a.get(k) == b.get(k) for k in keys)


MIN_VERDICT_GAMEWEEKS = 8


def director_verdict(paired):
    """'collecting' until enough weeks; then whether the 95% interval excludes zero."""
    if paired["gameweeks"] < MIN_VERDICT_GAMEWEEKS or paired["bootstrap_95"] is None:
        return "collecting"
    low, high = paired["bootstrap_95"]
    if high < 0:
        return "costs_points"
    if low > 0:
        return "adds_points"
    return "no_clear_difference"


def _public_json(endpoint):
    response = requests.get(f"{API}/{endpoint}/", timeout=20)
    response.raise_for_status()
    return response.json()


def fetch_outcomes(snapshots, destination):
    bootstrap = _public_json("bootstrap-static")
    season = forecast_season(bootstrap["events"])
    finalized = {event["id"]: event["deadline_time"] for event in bootstrap["events"]
                 if event.get("finished") and event.get("data_checked")}
    count = 0
    for snapshot in snapshots:
        key = _validate_snapshot(snapshot)
        if key[0] != season or key[1] not in finalized:
            continue
        deadline = finalized[key[1]]
        if _timestamp(snapshot["captured_at"]) >= _timestamp(deadline):
            raise ValueError(f"Snapshot is later than the official deadline for {key}")
        path = _path(destination, key)
        if path.exists():
            continue
        elements = _public_json(f"event/{key[1]}/live")["elements"]
        players = {str(row["id"]): {
            "minutes": row["stats"]["minutes"],
            "points": row["stats"]["total_points"],
            "cards": row["stats"].get("yellow_cards", 0) + row["stats"].get("red_cards", 0),
        } for row in elements}
        atomic_write_json(path, {
            "version": VERSION, "season": season, "gameweek": key[1], "finalized": True,
            "deadline": deadline, "collected_at": datetime.now(timezone.utc).isoformat(),
            "players": players,
        })
        count += 1
    return count


def reconstruct_snapshot(bundle, destination):
    """Run a historical optimizer against an explicitly supplied archived starting state."""
    from src.engine.metrics import calculate_player_metrics, verified_fixture_schedule
    from src.engine.optimizer import FPLOptimizer
    from src.engine.strategy import RollingPlanner

    bootstrap, fixtures = bundle["bootstrap"], bundle["fixtures"]
    gameweek = bundle["gameweek"]
    captured_at = _timestamp(bundle["captured_at"])
    events = bootstrap["events"]
    season = forecast_season(events)
    target = next(event for event in events if event["id"] == gameweek)
    deadline = _timestamp(target["deadline_time"])
    if (not target.get("is_next") or target.get("finished") or captured_at >= deadline
            or season is None or not bundle.get("provenance")):
        raise ValueError("Historical bundle must contain a dated pre-deadline snapshot for the next gameweek")
    team_ids = {team["id"] for team in bootstrap["teams"]}
    if not verified_fixture_schedule(fixtures, team_ids, gameweek):
        raise ValueError("Historical bundle requires a complete archived fixture schedule")
    if any(f.get("event") is not None and f["event"] >= gameweek
           and (f.get("started") or f.get("finished") or f.get("team_h_score") is not None
                or f.get("team_a_score") is not None) for f in fixtures):
        raise ValueError("Historical fixture snapshot contains target or future results")

    players = calculate_player_metrics(bootstrap, fixtures, current_event=gameweek,
                                       odds_data={}, schedule_complete=True)
    optimizer = FPLOptimizer(players)
    squad = bundle["squad"]
    bank = float(bundle["bank_m"])
    free = bundle["free_transfers"]
    prices = {int(pid): float(value) for pid, value in bundle["selling_prices"].items()}
    if (len(squad) != 15 or len(set(squad)) != 15 or set(prices) != set(squad)
            or not set(squad) <= optimizer.player_map.keys()
            or not isfinite(bank) or bank < 0 or any(not isfinite(p) or p <= 0 for p in prices.values())
            or type(free) is not int or not 0 <= free <= 5):
        raise ValueError("Historical bundle needs 15 players, their sale prices, bank, and free transfers")
    hit_cap = bundle.get("max_hit_points", 0)
    if type(hit_cap) is not int or hit_cap < 0:
        raise ValueError("Invalid historical hit cap")
    result = optimizer.optimize(squad, bank_m=bank, free_transfers=free, selling_prices=prices,
                                current_gw=gameweek, evaluate_chips=False, include_chip_candidates=False)
    result.candidates = [c for c in result.candidates if c.hit_cost <= hit_cap]
    scheduled = {fixture.get("event") for fixture in fixtures if not fixture.get("finished")}
    weeks = [gameweek]
    for week in range(gameweek + 1, gameweek + min(4, optimizer.horizon_length)):
        if week not in scheduled:
            break
        weeks.append(week)
    if len(weeks) > 1:
        planner = RollingPlanner(optimizer, gameweek, weeks, squad, bank, free,
                                 selling_prices=prices, max_hit_points=hit_cap)
        planner.annotate(result, inventory=[], offer_chips=False)
    return capture_snapshot(
        destination, season=season, gameweek=gameweek, deadline=target["deadline_time"],
        players=players, bootstrap=bootstrap, optimization=result,
        captured_at=captured_at, provenance=f"reconstructed: {bundle['provenance']}",
    )


def _read_directory(path):
    return [json.loads(file.read_text()) for file in sorted(path.glob("*/*.json"))]


def _read_outcomes(path):
    outcomes = {}
    for row in _read_directory(path):
        key = _key(row)
        if key in outcomes:
            raise ValueError(f"Duplicate outcomes for {key}")
        outcomes[key] = row
    return outcomes


def refresh_report(root):
    """Collect any newly finalized outcomes and rescore every snapshot under root."""
    root = Path(root)
    snapshots = _read_directory(root / "snapshots")
    if not snapshots:
        return None
    fetch_outcomes(snapshots, root / "outcomes")
    # FPL Review goes on trial once its exports are being dropped in (STATE_DIR/fplreview).
    exports = root.parent / "fplreview"
    trial = TRIAL_SOURCES if exports.is_dir() and any(exports.glob("*.csv")) else ()
    report = score_replay(snapshots, _read_outcomes(root / "outcomes"), trial)
    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(root / "report.json", report)
    _alert_source_change(root, report["next_gw_source"])
    return report


def read_next_gw_source(root):
    """The live-evidence choice of next-gameweek forecast; ep_next without a report."""
    try:
        report = json.loads((Path(root) / "report.json").read_text(encoding="utf-8"))
        return report["next_gw_source"]
    except (OSError, ValueError, KeyError, TypeError):
        return {"source": "ep_next", "verdicts": {"report": "no replay report yet"}}


def _alert_source_change(root, choice):
    path = Path(root) / "source_state.json"
    try:
        previous = json.loads(path.read_text(encoding="utf-8")).get("source")
    except (OSError, ValueError, AttributeError):
        previous = "ep_next"
    if previous == choice["source"]:
        return
    atomic_write_json(path, {"source": choice["source"], "changed_at": datetime.now(timezone.utc).isoformat()})
    try:
        from src.notifier.telegram import TelegramNotifier

        lines = "\n".join(f"{name}: {verdict}" for name, verdict in choice["verdicts"].items())
        TelegramNotifier().send_message(
            f"📈 *Next-gameweek forecast: {choice['source']}* (was {previous})\n\n{lines}".replace("_", "\\_"))
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    refresh = commands.add_parser("refresh", help="fetch new outcomes and rewrite <root>/report.json")
    refresh.add_argument("root", type=Path)
    for command in ("fetch-outcomes", "score"):
        sub = commands.add_parser(command)
        sub.add_argument("snapshots", type=Path)
        sub.add_argument("outcomes", type=Path)
        if command == "score":
            sub.add_argument("--output", type=Path)
    reconstruct = commands.add_parser("reconstruct")
    reconstruct.add_argument("bundle", type=Path)
    reconstruct.add_argument("snapshots", type=Path)
    args = parser.parse_args()
    if args.command == "refresh":
        report = refresh_report(args.root)
        if report is None:
            parser.error("No replay snapshots found")
        print(f"Scored {sum(r['status'] == 'scored' for r in report['rounds'])} gameweeks; "
              f"wrote {args.root / 'report.json'}")
        return
    if args.command == "reconstruct":
        print(reconstruct_snapshot(json.loads(args.bundle.read_text()), args.snapshots))
        return
    snapshots = _read_directory(args.snapshots)
    if not snapshots:
        parser.error("No replay snapshots found")
    if args.command == "fetch-outcomes":
        print(f"Wrote {fetch_outcomes(snapshots, args.outcomes)} finalized outcomes.")
        return
    try:
        outcomes = _read_outcomes(args.outcomes)
    except ValueError as exc:
        parser.error(str(exc))
    report = score_replay(snapshots, outcomes)
    if args.output:
        atomic_write_json(args.output, report)
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
