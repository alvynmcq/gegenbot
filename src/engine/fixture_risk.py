"""Blank and double gameweeks: what was known when, and what is likely.

FPL's fixture list shows a postponement only a few weeks ahead: a match leaves its
gameweek when a cup tie or a final is confirmed for that weekend, sits without a
date ("TBC", ``event`` None), and returns as a double once the league reschedules
it. Gegenbot's chip plan wants to know months ahead.

This module does two things:

* ``moved_matches`` and ``known_schedule`` rebuild, from a season's final
  fixture list, the list a manager saw before each deadline. The season simulator
  uses it so that backtests no longer foresee doubles and blanks.
* ``RiskModel`` learns from past seasons how often each gameweek blanks, how
  much more often strong clubs blank (they go further in the cups), and where
  postponed matches are replayed. ``expected_counts`` turns the fixture list a
  manager sees into expected fixtures per club and week.
"""
from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

BLANK_NOTICE = 4  # gameweeks before a blank that FPL shows the match as postponed
DOUBLE_NOTICE = 5  # gameweeks before a double that the new date is in the list
# Seasons whose postponements were mostly COVID, not cup clashes.
IRREGULAR = {"2019-20", "2020-21", "2021-22"}


def _counts(fixtures: Iterable[dict]) -> Dict[int, Counter]:
    counts: Dict[int, Counter] = defaultdict(Counter)
    for f in fixtures:
        if f.get("event") is not None:
            counts[int(f["event"])][f["team_h"]] += 1
            counts[int(f["event"])][f["team_a"]] += 1
    return counts


def moved_matches(fixtures: List[dict]) -> Dict[int, int]:
    """``{fixture id: original gameweek}`` for matches replayed outside their week.

    A postponed match leaves both clubs blank in its original gameweek and is
    replayed in a gameweek where both double. Each blank pair is matched to such a
    replay between the same clubs (nearest later week first).
    """
    counts = _counts(fixtures)
    teams = {f["team_h"] for f in fixtures} | {f["team_a"] for f in fixtures}
    weeks = sorted(counts)
    blanks = {week: {t for t in teams if counts[week][t] == 0} for week in weeks}
    used = set()
    moved = {}
    for week in weeks:
        waiting = set(blanks[week])
        if not waiting:
            continue
        candidates = sorted(
            (f for f in fixtures if f.get("event") is not None and f["id"] not in used
             and f["team_h"] in waiting and f["team_a"] in waiting
             and counts[int(f["event"])][f["team_h"]] >= 2 and counts[int(f["event"])][f["team_a"]] >= 2),
            key=lambda f: (int(f["event"]) < week, abs(int(f["event"]) - week)))
        for f in candidates:
            if f["team_h"] in waiting and f["team_a"] in waiting:
                moved[f["id"]] = week
                used.add(f["id"])
                waiting -= {f["team_h"], f["team_a"]}
    return moved


def known_schedule(fixtures: List[dict], gameweek: int, moved: Mapping[int, int],
                   blank_notice: int = BLANK_NOTICE, double_notice: int = DOUBLE_NOTICE) -> List[dict]:
    """The fixture list as a manager saw it before ``gameweek``'s deadline.

    A moved match shows in its original week until ``blank_notice`` weeks before
    it, then without a date until ``double_notice`` weeks before its replay.
    Finished matches keep their real week.
    """
    out = []
    for f in fixtures:
        original = moved.get(f["id"])
        event = f.get("event")
        if original is not None and event is not None and not f.get("finished") and gameweek < event:
            if gameweek >= event - double_notice:
                pass
            elif gameweek < original - blank_notice and original >= gameweek:
                event = original
            else:
                event = None
            f = {**f, "event": event}
        out.append(f)
    return out


@dataclass
class RiskModel:
    """Learnt from past seasons' final fixture lists (see ``fit``)."""

    blank_rate: Dict[int, float] = field(default_factory=dict)  # gameweek: share of clubs blank
    strength_ratio: float = 1.0  # odds multiplier for a club one strength point above average
    replay_weeks: Dict[int, float] = field(default_factory=dict)  # gameweek: share of replays
    seasons: List[str] = field(default_factory=list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"blank_rate": self.blank_rate, "strength_ratio": self.strength_ratio,
                                    "replay_weeks": self.replay_weeks, "seasons": self.seasons}, indent=1))

    @classmethod
    def load(cls, path: Path) -> Optional["RiskModel"]:
        try:
            raw = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return None
        return cls({int(k): v for k, v in raw["blank_rate"].items()}, raw["strength_ratio"],
                   {int(k): v for k, v in raw["replay_weeks"].items()}, raw.get("seasons", []))

    def blank_probability(self, week: int, strength: float, mean_strength: float) -> float:
        base = self.blank_rate.get(week, 0.0)
        if base <= 0:
            return 0.0
        odds = base / max(1e-6, 1 - base) * self.strength_ratio ** (strength - mean_strength)
        return min(0.95, odds / (1 + odds))

    def replay_distribution(self, after: int, last: int = 38) -> Dict[int, float]:
        """Where a match postponed now (or from ``after``) is likely replayed."""
        weights = {w: p for w, p in self.replay_weeks.items() if after < w <= last}
        if not weights:
            weights = {w: 1.0 for w in range(after + 1, last + 1)}
        total = sum(weights.values()) or 1.0
        return {w: p / total for w, p in weights.items()}


def fit(seasons: Mapping[str, Tuple[List[dict], Mapping[int, float]]], smooth: int = 1) -> RiskModel:
    """Fit on ``{season: (final fixtures, {club: strength})}``, skipping ``IRREGULAR`` seasons.

    Blank rates per gameweek are smoothed over +-``smooth`` weeks, because cup
    weekends move a week or two between seasons. The strength effect is the
    odds ratio of blanking per strength point, from blank weeks only.
    """
    used = [s for s in sorted(seasons) if s not in IRREGULAR]
    blank = Counter()
    clubs = Counter()
    replays = Counter()
    strong = weak = strong_n = weak_n = 0.0
    for season in used:
        fixtures, strength = seasons[season]
        moved = moved_matches(fixtures)
        teams = {f["team_h"] for f in fixtures} | {f["team_a"] for f in fixtures}
        by_id = {f["id"]: f for f in fixtures}
        originals = Counter()
        for fid, original in moved.items():
            originals[original] += 2
            replays[int(by_id[fid]["event"])] += 1
        mean = sum(strength.get(t, 3) for t in teams) / len(teams)
        counts = _counts(fixtures)
        for week in range(1, 39):
            clubs[week] += len(teams)
            blank[week] += originals[week]
            if originals[week]:
                for t in teams:
                    is_blank = counts[week][t] == 0
                    if strength.get(t, 3) > mean:
                        strong += is_blank
                        strong_n += 1
                    else:
                        weak += is_blank
                        weak_n += 1
    rate = {}
    for week in range(1, 39):
        window = range(week - smooth, week + smooth + 1)
        hits = sum(blank[w] for w in window)
        total = sum(clubs[w] for w in window if clubs[w])
        rate[week] = round(hits / total, 4) if total else 0.0
    ratio = 1.0
    if strong_n and weak_n and strong and weak:
        p_strong, p_weak = strong / strong_n, weak / weak_n
        ratio = (p_strong / (1 - p_strong)) / (p_weak / (1 - p_weak))
        # Strong and weak halves differ by about 1.2 strength points.
        ratio = round(ratio ** (1 / 1.2), 3)
    total = sum(replays.values()) or 1
    return RiskModel(rate, ratio, {w: round(n / total, 4) for w, n in sorted(replays.items())}, used)


def expected_counts(fixtures: Iterable[dict], gameweek: int, weeks: Iterable[int],
                    strengths: Mapping[int, float], model: Optional[RiskModel],
                    last: int = 38) -> Dict[int, Counter]:
    """Expected fixtures per club in each of ``weeks``, from the list a manager sees.

    Weeks inside FPL's notice windows are taken as listed. Beyond them, each
    listed match may still blank (``RiskModel.blank_probability``), and the
    matches expected to blank, together with any listed without a date, are
    expected back as doubles in the weeks where replays usually fall.
    """
    fixtures = [f for f in fixtures if not f.get("finished")]
    weeks = sorted(set(weeks))
    counts = _counts(fixtures)
    out = {week: Counter(counts.get(week, Counter())) for week in weeks}
    if model is None:
        return out
    clubs = {f["team_h"] for f in fixtures} | {f["team_a"] for f in fixtures}
    mean = sum(strengths.get(c, 3) for c in clubs) / max(1, len(clubs))
    unannounced = gameweek + DOUBLE_NOTICE  # first week whose replays are not yet listed
    owed = Counter()  # matches per club expected back as a replay
    for week in range(gameweek + BLANK_NOTICE, last + 1):
        for club, n in counts.get(week, Counter()).items():
            p = model.blank_probability(week, strengths.get(club, 3), mean)
            owed[club] += p * n
            if week in out:
                out[week][club] -= p * n
    for f in fixtures:
        if f.get("event") is None:
            owed[f["team_h"]] += 1
            owed[f["team_a"]] += 1
    replay = model.replay_distribution(unannounced - 1, last)
    for club, n in owed.items():
        for week, share in replay.items():
            if week in out:
                out[week][club] += n * share
    return out


def load_model(state_dir: Path) -> Optional[RiskModel]:
    return RiskModel.load(Path(state_dir) / "model_config" / "fixture_risk.json")


def fit_from_vaastav(root: Path, seasons: Iterable[str]) -> RiskModel:
    """Fit on vaastav's ``<season>/fixtures.csv`` (and ``teams.csv`` strengths where present)."""
    import pandas as pd

    data = {}
    for season in seasons:
        folder = Path(root) / season
        if not (folder / "fixtures.csv").exists():
            continue
        frame = pd.read_csv(folder / "fixtures.csv")
        if "finished" in frame and not frame["finished"].astype(bool).all():
            continue  # a season still being played: its blanks are not final
        frame = frame.dropna(subset=["event"])
        fixtures = [{"id": int(r.id), "event": int(r.event), "team_h": int(r.team_h),
                     "team_a": int(r.team_a), "finished": True} for r in frame.itertuples()]
        strength = {}
        if (folder / "teams.csv").exists():
            teams = pd.read_csv(folder / "teams.csv")
            strength = dict(zip(teams["id"].astype(int), teams["strength"].astype(float)))
        data[season] = (fixtures, strength)
    return fit(data)


def main() -> None:
    """Fit on every downloaded vaastav season and save to ``$STATE_DIR/model_config``."""
    import argparse
    import os

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--state-dir", type=Path, default=Path(os.getenv("STATE_DIR", "data")))
    args = parser.parse_args()
    root = args.state_dir / "vaastav"
    model = fit_from_vaastav(root, sorted(p.name for p in root.iterdir() if p.is_dir()))
    path = args.state_dir / "model_config" / "fixture_risk.json"
    model.save(path)
    print(f"Saved {path}: seasons {', '.join(model.seasons)}, strength odds ratio {model.strength_ratio}")


if __name__ == "__main__":
    main()
