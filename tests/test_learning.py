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
from src.learning.features import FEATURES, build_week, live_roster, season_frame, training_roster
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
    # Lower error but a weaker top of the ranking: kept.
    assert decide(weeks([1.9] * 6), champion, False, 4.5, 4.8)[0] == "keep"
    assert decide(weeks([1.9] * 6), champion, False, 4.8, 4.8)[0] == "promote"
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


def test_core_insights_rows_become_facts_for_the_next_gameweek(tmp_path):
    folder = tmp_path / "2025-2026"
    folder.mkdir()
    pd.DataFrame({
        "id": [7, 7, 8], "gw": [3, 4, 3], "status": ["a", "i", "d"],
        "chance_of_playing_next_round": [None, None, 75], "ep_next": [5.1, 0.0, 2.0], "now_cost": [8.0, 8.0, 4.5],
        "penalties_order": [1, 1, None], "corners_and_indirect_freekicks_order": [None] * 3,
        "direct_freekicks_order": [None] * 3, "selected_by_percent": [30.0, 25.0, 1.0],
        "transfers_in_event": [100, 0, 5], "transfers_out_event": [10, 900, 0],
    }).to_csv(folder / "playerstats.csv", index=False)
    facts = data.core_insights_facts(tmp_path, "2025-26").set_index(["element", "gw"])
    # The snapshot taken after gameweek 3 describes gameweek 4.
    assert facts.loc[(7, 4), "ep"] == 5.1 and facts.loc[(7, 4), "chance_of_playing"] == 100
    assert facts.loc[(7, 4), "price"] == 8.0  # £m, as the archive stores it
    assert facts.loc[(7, 5), "chance_of_playing"] == 0 and facts.loc[(7, 5), "status_code"] == 2
    assert facts.loc[(8, 4), "chance_of_playing"] == 75 and facts.loc[(7, 5), "net_transfers"] == -900
    assert data.core_insights_facts(tmp_path, "2024-25").empty
    # Available with a stored 0 is the archive's blank, not "ruled out".
    assert data.availability("a", 0) == 100 and data.availability("i", 0) == 0 and data.availability("d", 50) == 50


def test_fpl_review_archive_becomes_facts_for_its_own_gameweek(tmp_path):
    folder = tmp_path / "fplreview" / "archive" / "2026-2027"
    folder.mkdir(parents=True)
    (folder / "gw15.csv").write_text("Pos,ID,Name,BV,SV,Team,15_xMins,15_Pts,16_xMins,16_Pts\n"
                                     "FWD,7,A,8,8,X,88,5.5,80,4.0\n")
    facts = data.review_facts(tmp_path, "2026-2027")
    row = facts.iloc[0]
    assert (row["element"], row["gw"], row["review_xp"], row["review_xmins"]) == (7, 15, 5.5, 88)
    assert data.review_facts(tmp_path, "2025-2026").empty
    roster = live_roster({"elements": [{"id": 7, "element_type": 4, "team": 1, "status": "a"}]}, {7: (5.5, 88)})
    assert (roster.iloc[0]["review_xp"], roster.iloc[0]["review_xmins"]) == (5.5, 88)
