"""Season-long chip scheduling.

Each available chip is placed in at most one week of its window (one chip per
week) to maximise the total expected gain. A chip is played now only when the
best schedule puts it in the current week, so a chip whose window is closing is
spent in its best remaining week rather than left to expire.

Gains for the current week and the rest of the planning horizon come from the
rolling planner. Later weeks use fixture-count estimates: a player's expected
points per fixture times the fixtures his club plays that week. That makes
double and blank gameweeks visible months ahead. The Wildcard and Free Hit
also carry a standing value (their gain thresholds) times the chance that an
opportunity arises in the weeks left (``CHIP_PLAN_EVENT_RATE`` per week). Later estimates are discounted
(``CHIP_PLAN_DISCOUNT``) because the squad and forecasts will change. Bench
Boost and Triple Captain estimates are raised by the expected best of the
remaining weeks (``CHIP_PLAN_SPREAD``): waiting keeps the chance of a better week.
"""
from __future__ import annotations

import os
from statistics import NormalDist
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

FORMATION = {1: (1, 1), 2: (3, 5), 3: (2, 5), 4: (1, 3)}  # position: (min, max) starters


def fixture_counts(fixtures: Iterable[dict], weeks: Iterable[int]) -> Dict[int, Counter]:
    """``{week: {team id: fixtures that week}}`` for unfinished fixtures."""
    wanted = set(weeks)
    counts: Dict[int, Counter] = {week: Counter() for week in wanted}
    for fixture in fixtures:
        week = fixture.get("event")
        if week in wanted and not fixture.get("finished"):
            counts[week][fixture["team_h"]] += 1
            counts[week][fixture["team_a"]] += 1
    return counts


def per_fixture_rates(players: Mapping[int, dict], counts: Mapping[int, Counter], weeks: Iterable[int]) -> Dict[int, float]:
    """Expected points per fixture, from each player's forecasts over the planning weeks."""
    rates = {}
    for pid, row in players.items():
        forecasts = row.get("xp_by_gameweek") or {}
        points = fixtures = 0.0
        for week in weeks:
            played = counts.get(week, Counter())[row["team_id"]]
            if played and week in forecasts:
                points += float(forecasts[week])
                fixtures += played
        rates[pid] = points / fixtures if fixtures else 0.0
    return rates


def best_xi(points: Mapping[int, float], positions: Mapping[int, int]) -> List[int]:
    """The highest-scoring legal starting eleven from a 15-man squad."""
    ranked = sorted(points, key=lambda pid: (-points[pid], pid))
    xi = []
    for position, (minimum, _) in FORMATION.items():
        xi += [pid for pid in ranked if positions[pid] == position][:minimum]
    for pid in ranked:
        if len(xi) == 11:
            break
        if pid not in xi and sum(positions[p] == positions[pid] for p in xi) < FORMATION[positions[pid]][1]:
            xi.append(pid)
    return xi


def estimated_gains(players: Mapping[int, dict], squad: Iterable[int], counts: Mapping[int, Counter],
                    rates: Mapping[int, float], week: int, wildcard_value: float,
                    free_hit_value: float = 0.0) -> Dict[str, float]:
    """Fixture-count estimates of each chip's gain in a later ``week``.

    The Wildcard, and the Free Hit outside blank and double weeks, are worth a
    standing value: what they are expected to gain when something unforeseen
    (injuries, a rescheduled blank) makes them useful.
    """
    squad = list(squad)
    teams = counts.get(week, Counter())
    positions = {pid: players[pid]["element_type"] for pid in squad}
    points = {pid: rates.get(pid, 0.0) * teams[players[pid]["team_id"]] for pid in squad}
    xi = best_xi(points, positions)
    ours = sum(points[pid] for pid in xi)
    typical = {pid: rates.get(pid, 0.0) for pid in squad}
    usual_xi = best_xi(typical, positions)
    usual = sum(typical[pid] for pid in usual_xi)
    # A Free Hit team: the same quality, each player playing the most fixtures the
    # week allows (at most three players per club; doubles come from weaker clubs).
    # Expected counts may be fractional (src.engine.fixture_risk).
    doubling = sum(max(0.0, min(1.0, n - 1)) for n in teams.values())
    playing = sum(max(0.0, min(1.0, n)) for n in teams.values())
    ideal = usual * min(1.0, 3 * playing / 11) + (0.6 * usual * min(1.0, 3 * doubling / 11))
    return {
        "3xc": max(points.values(), default=0.0),
        "bboost": sum(points[pid] for pid in squad if pid not in xi),
        "freehit": max(free_hit_value, ideal - ours),
        "wildcard": wildcard_value,
    }


def schedule(gains: Mapping[str, Mapping[int, float]]) -> Dict[str, Optional[int]]:
    """Best week for each chip, one chip per week; None when no week gains anything.

    ``gains[chip][week]`` lists the weeks the chip may be played in.
    """
    chips = sorted(gains)
    weeks = sorted({week for by_week in gains.values() for week in by_week})
    # Dynamic programme over weeks; state = chips already placed.
    best: Dict[Tuple[str, ...], Tuple[float, Tuple[Tuple[str, int], ...]]] = {(): (0.0, ())}
    for week in weeks:
        nxt = dict(best)
        for used, (value, placed) in best.items():
            for chip in chips:
                gain = gains[chip].get(week)
                if chip in used or gain is None or gain <= 0:
                    continue
                key = tuple(sorted(used + (chip,)))
                candidate = (value + gain, placed + ((chip, week),))
                if key not in nxt or candidate[0] > nxt[key][0]:
                    nxt[key] = candidate
        best = nxt
    _, placed = max(best.values(), key=lambda item: (item[0], -len(item[1])))
    plan: Dict[str, Optional[int]] = {chip: None for chip in chips}
    plan.update(dict(placed))
    return plan


def enabled() -> bool:
    return os.getenv("CHIP_PLAN", "true").lower() in ("true", "1", "yes")


def discount() -> float:
    return max(0.0, float(os.getenv("CHIP_PLAN_DISCOUNT", "0.7")))


def wildcard_value() -> float:
    """What a Wildcard is expected to gain in a later week, beyond the horizon."""
    return max(0.0, float(os.getenv("WILDCARD_MIN_XP_GAIN", "18.0")))


def spread() -> float:
    """Week-to-week spread of a chip's gain, relative to its estimate."""
    return max(0.0, float(os.getenv("CHIP_PLAN_SPREAD", "0.25")))


def expected_best(n: int) -> float:
    """Expected maximum of ``n`` standard normal draws (Blom's approximation)."""
    if n <= 1:
        return 0.0
    return NormalDist().inv_cdf((n - 0.375) / (n + 0.25))


def event_rate() -> float:
    """Weekly chance that an unforeseen opportunity for a Wildcard or Free Hit arises."""
    return min(1.0, max(0.0, float(os.getenv("CHIP_PLAN_EVENT_RATE", "0.1"))))


def free_hit_value() -> float:
    """What a Free Hit is expected to gain in an ordinary later week."""
    return max(0.0, float(os.getenv("FREE_HIT_MIN_XP_GAIN", "14.0")))


def later_estimates(players: Mapping[int, dict], squad: Iterable[int], fixtures: Iterable[dict],
                    planning_weeks: List[int], expiry: Mapping[str, int],
                    risk: Optional[Mapping] = None) -> Dict[str, Dict[int, float]]:
    """Discounted gain estimates for each chip in the weeks after the planning horizon.

    With ``risk`` (``{"model": RiskModel, "strengths": {club: strength}}``) later
    weeks use expected fixtures, including blanks and doubles not yet announced.
    """
    last = max(expiry.values(), default=0)
    later = list(range(planning_weeks[-1] + 1, last + 1))
    if not later:
        return {chip: {} for chip in expiry}
    fixtures = list(fixtures)
    counts = fixture_counts(fixtures, list(planning_weeks) + later)
    rates = per_fixture_rates(players, counts, planning_weeks)
    if risk and risk.get("model") is not None:
        from src.engine.fixture_risk import expected_counts

        counts.update(expected_counts(fixtures, planning_weeks[0], later, risk.get("strengths", {}),
                                      risk["model"]))
    squad = [pid for pid in squad if pid in players]
    factor = discount()
    scheduled = [week for week in later if counts[week]]  # skip unscheduled weeks
    out: Dict[str, Dict[int, float]] = defaultdict(dict)
    # A standing value is an opportunity that may or may not arise in the weeks left
    # (an injury crisis, a late blank): worth more with more weeks to wait for it.
    left = {chip: sum(1 for w in scheduled if w <= stop) for chip, stop in expiry.items()}
    chance = {chip: 1 - (1 - event_rate()) ** n for chip, n in left.items()}
    for week in scheduled:
        estimate = estimated_gains(players, squad, counts, rates, week,
                                   wildcard_value() * chance.get("wildcard", 0.0),
                                   free_hit_value() * chance.get("freehit", 0.0))
        for chip, stop in expiry.items():
            if week <= stop:
                # Bench Boost and Triple Captain: the best of n uncertain later weeks beats
                # their average, so each later week is worth its estimate raised by the
                # expected maximum of n draws.
                lift = 1.0
                if chip in ("3xc", "bboost"):
                    lift += spread() * expected_best(sum(1 for w in scheduled if w <= stop))
                out[chip][week] = round(factor * lift * estimate[chip], 2)
    return {chip: dict(out.get(chip, {})) for chip in expiry}
