"""Calibration: gating, held-out acceptance, dated config files and rollback."""
import json
from dataclasses import asdict
from datetime import datetime, timezone

import pandas as pd
import pytest

from src import calibrate as cal
from src.engine import points_model as pm


def _season(name, weeks, striker_xg=0.6, home_boost=0.0):
    """Two teams; team 1's striker scores more at home when ``home_boost`` is set."""
    history, actuals, fixtures = [], [], []
    for gw in range(1, weeks + 1):
        home = 1 if gw % 2 else 2
        fixtures.append({"event": gw, "team_h": home, "team_a": 3 - home})
        for element, element_type, team, xg in ((10, 4, 1, striker_xg), (11, 1, 1, 0.0),
                                                (20, 4, 2, 0.3), (21, 1, 2, 0.0)):
            history.append({"element": element, "gw": gw, "element_type": element_type, "team_id": team,
                            "matches": 1, "minutes": 90, "starts": 1, "expected_goals_conceded": 1.2,
                            "expected_goals": xg, "expected_assists": 0.1, "saves": 2 if element_type == 1 else 0,
                            "bonus": 0, "defensive_contribution": 0, "yellow_cards": 0, "red_cards": 0})
            points = 2 + (6 * home_boost if (element == 10 and team == home) else 0) + (3 if xg > 0.5 else 0)
            actuals.append({"gw": gw, "element": element, "points": points})
    return cal.Season(name, pd.DataFrame(history), fixtures, pd.DataFrame(actuals))


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(cal, "GRID", {"home_advantage": [0.0, 0.10, 0.40], "rate_prior_minutes": [100.0, 600.0]})


def test_reports_only_until_enough_current_season_weeks():
    current = _season("2026-2027", 10)  # GW4-10 = 7 evaluated weeks
    report = cal.calibrate([current, _season("2025-2026", 38)], "2026-2027", pm.ModelConfig(), allow_change=True)
    assert report["decision"] == "report_only"
    assert report["evaluated_gameweeks"] == {"2026-2027": 7, "2025-2026": 35}
    assert report["active_metrics"]["players"] == 28
    assert "candidate_config" not in report


def test_applies_only_when_held_out_weeks_improve():
    seasons = [_season("2026-2027", 14, home_boost=1.0), _season("2025-2026", 20, home_boost=1.0)]
    report = cal.calibrate(seasons, "2026-2027", pm.ModelConfig(), allow_change=True)
    assert report["decision"] == "apply", report["reason"]
    assert report["candidate_config"]["home_advantage"] == 0.40
    assert report["evidence"]["holdout_gameweeks"] == [f"2026-2027 GW{gw}" for gw in range(11, 15)]
    assert report["evidence"]["holdout"]["candidate"]["rmse"] < report["evidence"]["holdout"]["active"]["rmse"]

    # Same data, but the change is not allowed: it is only recommended.
    assert cal.calibrate(seasons, "2026-2027", pm.ModelConfig(), allow_change=False)["decision"] == "recommend"


def test_keeps_settings_when_nothing_beats_them(monkeypatch):
    monkeypatch.setattr(cal, "GRID", {"home_advantage": [0.10]})
    report = cal.calibrate([_season("2026-2027", 14)], "2026-2027", pm.ModelConfig(), allow_change=True)
    assert report["decision"] == "keep"


def test_dated_configs_activate_and_roll_back(tmp_path):
    root = tmp_path / "model_config"
    now = datetime(2026, 12, 8, 4, 0, tzinfo=timezone.utc)
    first = pm.ModelConfig(home_advantage=0.15)
    second = pm.ModelConfig(home_advantage=0.2, rate_half_life=15.0)
    assert cal._write_config(root, first, pm.ModelConfig(), {"note": 1}, now) == "2026-12-08.json"
    assert cal._write_config(root, second, first, {"note": 2}, now) == "2026-12-08-2.json"
    assert pm.active_config(root) == second
    saved = json.loads((root / "2026-12-08-2.json").read_text())
    assert saved["replaces"] == {"file": "2026-12-08.json", "config": asdict(first)}

    assert cal.rollback(tmp_path) == "2026-12-08.json"
    assert pm.active_config(root) == first
    assert cal.rollback(tmp_path) is None
    assert pm.active_config(root) == pm.ModelConfig()
    assert pm.ModelConfig().home_advantage == 0.10  # defaults are never edited


def test_bad_config_file_falls_back_to_defaults(tmp_path):
    (tmp_path / "active.json").write_text(json.dumps({"file": "x.json"}))
    (tmp_path / "x.json").write_text(json.dumps({"config": {"home_advantage": "nan"}}))
    assert pm.active_config(tmp_path) == pm.ModelConfig()
    (tmp_path / "x.json").write_text(json.dumps({"config": {"unknown": 1}}))
    assert pm.active_config(tmp_path) == pm.ModelConfig()


def test_convert_vaastav_sums_double_gameweeks():
    teams = pd.DataFrame({"id": [1, 2], "name": ["Arsenal", "Brentford"]})
    base = {"element": 7, "position": "MID", "team": "Arsenal", "round": 5, "minutes": 90, "starts": 1,
            "expected_goals_conceded": 1.0, "expected_goals": 0.4, "expected_assists": 0.2, "saves": 0,
            "bonus": 1, "defensive_contribution": 3, "yellow_cards": 0, "red_cards": 0, "total_points": 6}
    merged = pd.DataFrame([base, dict(base, total_points=2, bonus=0),
                           dict(base, element=8, position="AM", team="Brentford")])
    history, actuals = cal.convert_vaastav(merged, teams)
    assert len(history) == 1
    row = history.iloc[0]
    assert (row["matches"], row["minutes"], row["element_type"], row["team_id"]) == (2, 180, 3, 1)
    assert actuals.to_dict("records") == [{"gw": 5, "element": 7, "points": 8.0}]


def test_apply_is_deferred_near_a_deadline():
    bootstrap = {"events": [{"deadline_time": "2026-12-12T13:30:00Z"}]}
    now = datetime(2026, 12, 12, 1, 0, tzinfo=timezone.utc)
    assert cal._next_deadline(bootstrap, now) == datetime(2026, 12, 12, 13, 30, tzinfo=timezone.utc)
