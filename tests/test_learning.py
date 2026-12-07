"""Learned forecast model: no-leak features, both model shapes, promotion rules, rollback."""
import json
import os
import random
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.engine import points_model as pm
from src.learning import data
from src.learning.features import FEATURES, build_week, season_frame, training_roster
from src.learning.loop import decide, pooled_rmse
from src.learning.store import Store

OUTCOME_COLUMNS = ("matches", "minutes", "starts", "expected_goals_conceded", *pm.RATE_COLUMNS,
                   "total_points", "value")


def _season(weeks=12, players=40, seed=1):
    rng = random.Random(seed)
    rows, fixtures = [], []
    for gw in range(1, weeks + 1):
        for home in (1, 3):
            fixtures.append({"event": gw, "team_h": home + gw % 2, "team_a": home + 1 - gw % 2})
        for pid in range(1, players + 1):
            minutes = rng.choice([0, 25, 90, 90])
            rows.append({
                "element": pid, "gw": gw, "element_type": 1 + pid % 4, "team_id": 1 + pid % 4, "matches": 1,
                "minutes": minutes, "starts": int(minutes >= 60), "expected_goals_conceded": rng.random() * 2,
                "expected_goals": rng.random() * 0.5 * (minutes > 0), "expected_assists": rng.random() * 0.3,
                "saves": 0, "bonus": rng.choice([0, 0, 1]), "defensive_contribution": rng.randint(0, 12),
                "yellow_cards": 0, "red_cards": 0,
                "total_points": (2 if minutes >= 60 else int(minutes > 0)) + rng.choice([0, 0, 0, 3, 6]) * (minutes > 0),
                "value": 4.5 + pid % 7, "ep": rng.random() * 6,
                "price": np.nan, "chance_of_playing": np.nan, "penalties_order": np.nan,
                "corners_order": np.nan, "direct_freekicks_order": np.nan,
            })
    return {"name": "2025-26", "history": pd.DataFrame(rows, columns=list(data.COLUMNS)), "fixtures": fixtures}


def test_features_ignore_everything_from_the_target_week_on():
    season = _season()
    history, gw = season["history"], 7
    before = build_week(history, season["fixtures"], gw, training_roster(history, gw), pm.ModelConfig())

    scrambled = history.copy()
    later = scrambled["gw"] >= gw
    rng = np.random.default_rng(0)
    for column in OUTCOME_COLUMNS:
        scrambled.loc[later, column] = rng.permutation(scrambled.loc[later, column].to_numpy()) * 3 + 1
    after = build_week(scrambled, season["fixtures"], gw, training_roster(scrambled, gw), pm.ModelConfig())

    pd.testing.assert_frame_equal(before, after)
    # The target itself did change, so the test would notice a leak.
    assert not history.loc[later, "total_points"].equals(scrambled.loc[later, "total_points"])
    assert list(before.columns) == ["element", *FEATURES]
    assert before["price"].notna().all()  # last week's price, never this week's


def test_snapshot_values_override_archive_and_late_snapshots_are_ignored(tmp_path):
    folder = tmp_path / "replay" / "snapshots" / "2026-2027"
    folder.mkdir(parents=True)
    base = {"season": "2026-2027", "deadline": "2026-11-21T11:00:00Z",
            "forecasts": {"5": {"official_ep_next": 4.2, "known": {"price": 7.5, "penalties_order": 1}}}}
    (folder / "gw11.json").write_text(json.dumps({**base, "gameweek": 11, "captured_at": "2026-11-21T09:30:00Z"}))
    (folder / "gw12.json").write_text(json.dumps({**base, "gameweek": 12, "captured_at": "2026-11-21T11:05:00Z"}))
    facts = data.snapshot_facts(folder)
    assert facts[["element", "gw", "ep", "price", "penalties_order"]].to_dict("records") == [
        {"element": 5, "gw": 11, "ep": 4.2, "price": 7.5, "penalties_order": 1.0}]


def test_two_minutes_buckets_and_direct_models_round_trip(tmp_path):
    pytest.importorskip("lightgbm")
    from src.learning.model import LearnedModel

    frame = season_frame(_season(), pm.ModelConfig())
    for recipe in ("direct_small", "two_stage_small"):
        model = LearnedModel.fit(frame, recipe, pm.ModelConfig())
        predictions = model.predict(frame)
        assert predictions.shape == (len(frame),) and (predictions >= 0).all()
        model.save(tmp_path / recipe, {"scores": 1})
        loaded = LearnedModel.load(tmp_path / recipe)
        np.testing.assert_allclose(loaded.predict(frame), predictions)
        assert loaded.meta["features"] == list(FEATURES) and loaded.meta["scores"] == 1


def test_promotion_needs_a_clear_margin_and_most_weeks():
    weeks = lambda errors: {k: (e * e * 100, 100) for k, e in enumerate(errors)}
    champion = weeks([2.0] * 6)
    assert decide(weeks([1.9] * 6), None, False)[0] == "promote"
    assert decide(weeks([1.9] * 6), champion, True)[0] == "refresh"
    assert decide(weeks([1.9] * 6), champion, False)[0] == "promote"
    assert decide(weeks([1.995] * 6), champion, False)[0] == "keep"           # under 1% better
    assert decide(weeks([1.0, 1.0, 2.1, 2.1, 2.1, 2.1]), champion, False)[0] == "keep"  # wins 2/6
    assert pooled_rmse(weeks([3.0, 4.0])) == pytest.approx(3.5355, abs=1e-4)


def test_rollback_and_pruning_keep_champions(tmp_path):
    store = Store(tmp_path)
    for day in range(1, 15):
        folder = tmp_path / f"2026-12-{day:02}"
        folder.mkdir()
        (folder / "meta.json").write_text("{}")
        os.utime(folder, (day * 1000, day * 1000))
    store.set_champion("2026-12-01")
    store.set_champion("2026-12-02")
    removed = store.prune()
    assert sorted(removed) == ["2026-12-03", "2026-12-04"]  # champions and the newest 10 stay
    assert store.rollback() == "2026-12-01"
    assert store.rollback() is None and store.current() is None


def test_learned_source_is_opt_in(monkeypatch):
    from src.engine.metrics import calculate_player_metrics

    bootstrap = {"elements": [{"id": 1, "web_name": "A", "element_type": 3, "team": 1, "now_cost": 60,
                               "form": "3", "points_per_game": "3", "ep_next": "4.0", "status": "a",
                               "selected_by_percent": "1"}],
                 "teams": [{"id": 1, "name": "One", "short_name": "ONE"}, {"id": 2, "name": "Two", "short_name": "TWO"}],
                 "events": [{"id": 5, "is_next": True}]}
    fixtures = [{"id": 1, "event": 5, "team_h": 1, "team_a": 2, "finished": False,
                 "team_h_difficulty": 3, "team_a_difficulty": 3}]
    kwargs = dict(current_event=5, odds_data={}, schedule_complete=True, learned_forecasts={1: 6.5})
    monkeypatch.setenv("FORECAST_NEXT_GW_SOURCE", "ep_next")
    row = calculate_player_metrics(bootstrap, fixtures, **kwargs).iloc[0]
    assert (row["xp"], row["xp_source"], row["learned_xp"]) == (4.0, "fpl_ep_next", 6.5)
    monkeypatch.setenv("FORECAST_NEXT_GW_SOURCE", "learned")
    row = calculate_player_metrics(bootstrap, fixtures, **kwargs).iloc[0]
    assert (row["xp"], row["xp_source"]) == (6.5, "learned_model")


def test_replay_suggests_switch_only_after_six_clear_live_weeks():
    from src.replay import _learned_summary

    week = lambda gw, learned, official: {"gameweek": gw, "samples": 100,
                                          "learned_rmse": learned, "official_rmse": official}
    five = [week(gw, 2.0, 2.2) for gw in range(10, 15)]
    assert _learned_summary(five)["suggest_switch"] is False
    assert _learned_summary(five + [week(15, 2.0, 2.2)])["suggest_switch"] is True
    mixed = [week(gw, 2.0, 2.2) for gw in range(10, 13)] + [week(gw, 2.4, 2.2) for gw in range(13, 16)]
    assert _learned_summary(mixed)["suggest_switch"] is False
