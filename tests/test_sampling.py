"""Sampled projections re-score the shortlist across plausible forecast errors."""
import numpy as np
import pytest

from src.engine import sampling
from src.engine.optimizer import optimizer_choice_index
from tests.test_strategy import candidate, make_planner


def test_scenarios_average_back_to_the_forecast_and_share_club_errors():
    players = {pid: {"team_id": pid % 2, "discounted_xp": 4.0, "xp_by_gameweek": {10: 4.0, 11: 4.0}}
               for pid in range(1, 41)}
    runs = sampling.scenarios(players, [10, 11], 2000, 0.3, seed=1)
    first = np.array([[run[pid]["discounted_xp"] for pid in players] for run in runs])
    assert first.mean() == pytest.approx(4.0, rel=0.03)
    assert first.std() / 4.0 == pytest.approx(0.3, rel=0.15)
    same_club = np.corrcoef(first[:, 0], first[:, 2])[0, 1]  # players 1 and 3 share a club
    other_club = np.corrcoef(first[:, 0], first[:, 1])[0, 1]
    assert same_club > 0.15 and abs(other_club) < 0.08
    assert players[1]["discounted_xp"] == 4.0  # the forecast itself is untouched


def test_no_sampling_without_spread_changes_nothing():
    planner = make_planner()
    options = [candidate(), candidate(16)]
    sampling.rescore(planner, options, samples=3, sigma=0.0)
    for option in options:
        option.rolling_plan = None
    exact = [planner._rank(planner.plan(option)) for option in options]
    assert [o.robust_value for o in options] == pytest.approx(exact, abs=1e-3)


class _Result:
    def __init__(self, candidates):
        self.candidates = candidates


def test_the_pick_uses_the_sampled_score_when_every_candidate_has_one(monkeypatch):
    planner = make_planner()
    options = [candidate(), candidate(16)]
    for option in options:
        option.strategic_value_score, option.rolling_plan = 0.0, {}
    monkeypatch.setenv("SAMPLED_PROJECTIONS", "20")
    summary = sampling.apply(planner, _Result(options))
    assert summary["best"] == optimizer_choice_index(_Result(options))
    assert all(0 <= o.rolling_plan["sampled"]["best_share"] <= 1 for o in options)
    monkeypatch.setenv("SAMPLED_PROJECTIONS", "0")
    assert sampling.apply(planner, _Result(options)) is None
