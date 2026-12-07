"""Sampled projections: choose moves that hold up when the forecasts are wrong.

A forecast is an estimate. A move that looks best only because one player's
forecast happens to be high is fragile; a move that is best across many
plausible versions of the forecasts is robust. Each scenario scales every
player's forecasts by a random factor: a part shared by his club (a team's
attack or defence misjudged), a part his own (role, minutes, form) that lasts
the whole horizon, and a small part that changes week to week. Factors have mean
one, so the scenarios average back to the forecast.

Every candidate on the shortlist is then re-scored in every scenario with the
rolling planner, which re-plans the following weeks (transfers, lineup and
captain) for that scenario. That rewards moves that keep options open, not
only those with the highest single forecast.

``SAMPLED_PROJECTIONS`` sets the number of scenarios (0 turns sampling off);
``SAMPLE_SIGMA`` the size of forecast errors; ``SAMPLE_CHOICE`` picks by the
mean score across scenarios (``mean``) or by how often a candidate is best
(``vote``, the solvers' "sensitivity analysis").
"""
from __future__ import annotations

import logging
import os
from copy import copy
from math import exp
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

TEAM_SHARE = 0.3  # share of a player's error variance shared with his club
WEEKLY_SHARE = 0.25  # share that changes from week to week


def settings() -> Dict[str, object]:
    return {
        "samples": max(0, int(os.getenv("SAMPLED_PROJECTIONS", "0"))),
        "sigma": max(0.0, float(os.getenv("SAMPLE_SIGMA", "0.2"))),
        "choice": os.getenv("SAMPLE_CHOICE", "mean").strip().lower(),
    }


def scenarios(players: Dict[int, dict], weeks: List[int], samples: int, sigma: float,
              seed: int = 0) -> List[Dict[int, dict]]:
    """``samples`` copies of the player map with scaled forecasts (``discounted_xp`` and
    ``xp_by_gameweek``)."""
    rng = np.random.default_rng(seed)
    teams = sorted({row["team_id"] for row in players.values()})
    pids = sorted(players)
    lasting = sigma * np.sqrt(1 - WEEKLY_SHARE)
    weekly = sigma * np.sqrt(WEEKLY_SHARE)
    out = []
    for _ in range(samples):
        team_z = dict(zip(teams, rng.standard_normal(len(teams))))
        own_z = dict(zip(pids, rng.standard_normal(len(pids))))
        week_z = rng.standard_normal((len(pids), len(weeks)))
        scenario = {}
        for i, pid in enumerate(pids):
            row = players[pid]
            z = np.sqrt(TEAM_SHARE) * team_z[row["team_id"]] + np.sqrt(1 - TEAM_SHARE) * own_z[pid]
            factors = {week: exp(lasting * z + weekly * week_z[i, j] - sigma ** 2 / 2)
                       for j, week in enumerate(weeks)}
            new = copy(row)
            forecasts = row.get("xp_by_gameweek") or {}
            new["xp_by_gameweek"] = {week: value * factors.get(week, 1.0) for week, value in forecasts.items()}
            new["discounted_xp"] = row["discounted_xp"] * factors[weeks[0]]
            scenario[pid] = new
        out.append(scenario)
    return out


def _first_week(candidate, base: Dict[int, dict], scenario: Dict[int, dict]) -> float:
    """The candidate's first-week net points under a scenario, lineup and captain unchanged."""
    def delta(pid):
        return scenario[pid]["discounted_xp"] - base[pid]["discounted_xp"] if pid in base else 0.0

    chip = candidate.active_chip
    change = sum(delta(p.id) for p in candidate.starters)
    if candidate.captain is not None:
        change += (2 if chip == "3xc" else 1) * delta(candidate.captain.id)
    if chip == "bboost":
        change += sum(delta(p.id) for p in candidate.bench)
    return candidate.net_xp + change


def rescore(planner, candidates, samples: int, sigma: float, choice: str = "mean",
            seed: Optional[int] = None) -> Optional[Dict[str, object]]:
    """Score each candidate in each scenario; store ``candidate.robust_value``.

    ``robust_value`` is the mean scenario score (``mean``) or the share of scenarios
    in which the candidate scores best (``vote``, ties broken by the mean). Chip
    candidates keep their opportunity cost.
    """
    if not samples or planner is None or len(candidates) < 2:
        return None
    base = planner.players
    seed = planner.gameweek if seed is None else seed
    scores = np.zeros((len(candidates), samples))
    for s, scenario in enumerate(scenarios(base, list(planner.weeks), samples, sigma, seed)):
        sampled = planner.with_players(scenario)
        for c, candidate in enumerate(candidates):
            moved = copy(candidate)
            moved.net_xp = _first_week(candidate, base, scenario)
            plan = getattr(candidate, "rolling_plan", None) or {}
            cost = plan.get("chip_opportunity_cost", 0.0) if candidate.active_chip else 0.0
            scores[c, s] = sampled._rank(sampled.plan(moved)) - cost
    means = scores.mean(axis=1)
    wins = np.bincount(scores.argmax(axis=0), minlength=len(candidates)) / samples
    for c, candidate in enumerate(candidates):
        value = means[c] if choice != "vote" else wins[c] + 1e-6 * means[c]
        candidate.robust_value = round(float(value), 4)
        if getattr(candidate, "rolling_plan", None) is not None:
            candidate.rolling_plan["sampled"] = {
                "mean": round(float(means[c]), 2), "sd": round(float(scores[c].std()), 2),
                "best_share": round(float(wins[c]), 2)}
    return {"samples": samples, "sigma": sigma, "choice": choice,
            "best": int(np.argmax([c.robust_value for c in candidates]))}


def apply(planner, result) -> Optional[Dict[str, object]]:
    """Re-score ``result.candidates`` when sampling is switched on (see module docs)."""
    config = settings()
    if not config["samples"] or planner is None:
        return None
    try:
        summary = rescore(planner, result.candidates, config["samples"], config["sigma"], config["choice"])
    except Exception as exc:  # never block a decision on the robustness check
        logger.warning("Sampled projections failed (%s); using the single forecast.", exc)
        for candidate in result.candidates:
            candidate.robust_value = None
        return None
    if summary:
        best = result.candidates[summary["best"]]
        logger.info("Sampled projections (%d scenarios, sigma %.2f, %s): best is %s",
                    summary["samples"], summary["sigma"], summary["choice"], getattr(best, "name", summary["best"]))
    return summary
