"""Overall-rank objective: play against the managers around a target rank.

To climb the overall table you must outscore the managers just above you. Their
teams, not the whole game's, set what is "differential": a player owned by
everyone near rank 100k gains you nothing when he scores. This module samples
managers at the target rank, averages their lineups into one composite rival
(starter 1, captain 2, bench 0; chips ignored), and returns the points gap to
that rank. The rolling planner's head-to-head maths (src.engine.rivalry) then
prices spread: sought when behind the target, avoided when ahead, more strongly
as the season runs out.

The target is the next milestone above the current rank (``RANK_MILESTONES``),
or ``OVERALL_RANK_TARGET``. FPL only shows a manager's picks once a deadline has
passed, so the sample uses the latest finished gameweek's teams.
"""
from __future__ import annotations

import logging
import os
import random
from math import ceil
from typing import Any, Dict, Optional

from src.engine.rivalry import lineup_multipliers

logger = logging.getLogger(__name__)

OVERALL_LEAGUE = 314  # FPL's overall classic league
PAGE_SIZE = 50
RANK_MILESTONES = (1_000, 10_000, 100_000, 1_000_000)


def target_rank(current_rank: Optional[int]) -> Optional[int]:
    """The configured target, else the next milestone above ``current_rank``."""
    configured = os.getenv("OVERALL_RANK_TARGET", "").strip()
    if configured.isdigit() and int(configured) > 0:
        return int(configured)
    if not current_rank:
        return None
    above = [m for m in RANK_MILESTONES if m < current_rank]
    return max(above) if above else RANK_MILESTONES[0]


def composite(picks_by_entry: Dict[int, Dict[int, float]]) -> Dict[int, float]:
    """Average multipliers over the sampled managers."""
    total: Dict[int, float] = {}
    for picks in picks_by_entry.values():
        for pid, multiplier in picks.items():
            total[pid] = total.get(pid, 0.0) + multiplier
    n = max(1, len(picks_by_entry))
    return {pid: value / n for pid, value in total.items() if value}


def field_rival(client, my_total: float, current_rank: Optional[int], last_gameweek: int,
                weeks_remaining: int, sample: Optional[int] = None,
                seed: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """A head-to-head target made of managers at the target rank, or None.

    Returns ``{"entry", "name", "gap", "weeks_remaining", "rival", "target_rank",
    "target_total", "sampled"}`` in the shape ``src.main`` uses for head-to-head.
    """
    target = target_rank(current_rank)
    if not target or last_gameweek < 1:
        return None
    sample = sample or max(5, int(os.getenv("FIELD_SAMPLE", "30")))
    page = ceil(target / PAGE_SIZE)
    try:
        standings = client._request("GET", f"leagues-classic/{OVERALL_LEAGUE}/standings/",
                                    params={"page_standings": page}, authenticated=False)
        results = (standings.get("standings") or {}).get("results") or []
    except Exception as exc:
        logger.warning("Overall standings unavailable (%s); no rank target this week.", type(exc).__name__)
        return None
    if not results:
        return None
    target_total = sorted(r.get("total", 0) for r in results)[len(results) // 2]
    rng = random.Random(seed if seed is not None else last_gameweek)
    chosen = rng.sample(results, min(sample, len(results)))
    picks: Dict[int, Dict[int, float]] = {}
    for row in chosen:
        try:
            data = client.get_entry_picks(int(row["entry"]), last_gameweek)
        except Exception:
            continue
        lineup = lineup_multipliers(data.get("picks", []))
        if lineup:
            picks[int(row["entry"])] = lineup
    if len(picks) < max(3, sample // 3):
        logger.warning("Only %d of %d managers near rank %d could be read; no rank target.",
                       len(picks), sample, target)
        return None
    return {"entry": f"rank-{target}", "name": f"managers near rank {target:,}",
            "gap": float(target_total - my_total), "weeks_remaining": max(1, weeks_remaining),
            "rival": composite(picks), "target_rank": target, "target_total": target_total,
            "sampled": len(picks)}
