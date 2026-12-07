"""Replay scoring and time boundaries use synthetic or explicitly frozen inputs."""
from copy import deepcopy
from unittest.mock import patch

import pytest

from src.replay import fetch_outcomes, refresh_report, score_pick, score_replay


@pytest.fixture
def selection():
    return {
        "starters": [(1, 1), (3, 2), (4, 2), (5, 2), (8, 3), (9, 3), (10, 3), (11, 3),
                     (13, 4), (14, 4), (15, 4)],
        "bench": [(2, 1), (12, 3), (6, 2), (7, 2)],
        "captain": 8, "vice": 9, "chip": None, "hit": 4,
    }


@pytest.fixture
def actuals():
    return {pid: {"minutes": 90, "points": 2} for pid in range(1, 16)}


def test_scoring_enforces_formation_and_bench_order(selection, actuals):
    actuals[3] = {"minutes": 0, "points": 0}
    actuals[12]["points"] = 9
    actuals[6]["points"] = 4
    actuals[7]["points"] = 7
    assert score_pick(selection, actuals) == 22
    # A missing midfielder lets the first bench player enter alongside the defender.
    actuals[8] = {"minutes": 0, "points": 0}
    actuals[1] = {"minutes": 0, "points": 0}
    actuals[2]["points"] = 6
    assert score_pick(selection, actuals) == 33
    assert score_pick(dict(selection, chip="3xc"), actuals) == 35
    assert score_pick(dict(selection, chip="bboost"), actuals) == 40


def test_double_gameweek_totals_and_negative_captain_points(selection, actuals):
    actuals[8] = {"minutes": 180, "points": -1}
    actuals[9]["points"] = 10
    assert score_pick(selection, actuals) == 22
    assert score_pick(dict(selection, chip="3xc"), actuals) == 21
    del actuals[12]
    assert score_pick(selection, actuals) is None


@pytest.fixture
def snapshot(selection):
    return {
        "version": 1, "season": "2026-2027", "gameweek": 9, "captured_at": "2026-10-31T10:00:00Z",
        "deadline": "2026-10-31T11:00:00Z", "provenance": "gegenbot", "director_source": "LLM_DIRECTOR",
        "director_model": "example", "forecasts": {
            "8": {"gegenbot": 4, "official_ep_next": 3, "season_ppg": 2, "source": "fpl_core_insights",
                  "points_model": 2.5},
            "9": {"gegenbot": 5, "official_ep_next": None, "season_ppg": 4, "source": "fpl_heuristic"},
        },
        "policies": {"optimizer_only": dict(selection, projected_net_xp=60.0), "roll": selection,
                     "ai_director": dict(selection, captain=9, vice=8)},
    }


@pytest.fixture
def outcome(actuals):
    actuals[9]["points"] = 10
    return {"version": 1, "season": "2026-2027", "gameweek": 9, "finalized": True,
            "deadline": "2026-10-31T11:00:00Z", "collected_at": "2026-11-04T00:00:00Z",
            "players": {str(pid): row for pid, row in actuals.items()}}


def test_paired_effect_excludes_fallback_and_matches_forecast_samples(snapshot, outcome):
    outcomes = {("2026-2027", 9): outcome}
    report = score_replay([snapshot], outcomes)
    assert report["ai_director_vs_optimizer"]["mean_delta"] == 8
    assert report["director_models"]["example"]["wins"] == 1
    assert report["forecast_metrics_common_players"]["gegenbot"]["mae"] == 2
    assert report["forecast_metrics_common_players"]["season_ppg"]["mae"] == 0
    assert report["forecast_coverage"]["gegenbot"] == 2
    assert report["forecast_coverage"]["official_ep_next"] == 1
    snapshot["director_source"] = "MATHEMATICAL_FALLBACK"
    assert score_replay([snapshot], outcomes)["ai_director_vs_optimizer"]["gameweeks"] == 0


def test_replay_rejects_duplicate_and_late_snapshots_and_unfinalized_outcomes(snapshot, outcome):
    key = ("2026-2027", 9)
    with pytest.raises(ValueError, match="Duplicate"):
        score_replay([snapshot, deepcopy(snapshot)], {key: outcome})
    with pytest.raises(ValueError, match="pre-deadline"):
        score_replay([dict(snapshot, captured_at=snapshot["deadline"])], {})
    with pytest.raises(ValueError, match="finalized"):
        score_replay([snapshot], {key: dict(outcome, finalized=False)})
    with pytest.raises(ValueError, match="finalized"):
        score_replay([snapshot], {key: dict(outcome, deadline="2026-10-31T09:00:00Z")})


def test_outcome_fetch_is_current_season_public_and_finalized_only(tmp_path, snapshot):
    bootstrap = {"events": [
        {"id": 1, "deadline_time": "2026-08-20T10:00:00Z"},
        {"id": 9, "deadline_time": snapshot["deadline"], "finished": True, "data_checked": True},
        {"id": 10, "deadline_time": "2026-11-06T18:30:00Z", "finished": True, "data_checked": False},
    ]}
    unfinished = dict(snapshot, gameweek=10, deadline="2026-11-06T18:30:00Z")
    previous = dict(snapshot, season="2025-2026")
    with patch("src.replay._public_json", side_effect=[
        bootstrap, {"elements": [{"id": 1, "stats": {"minutes": 90, "total_points": 5}}]},
    ]) as public:
        assert fetch_outcomes([snapshot, unfinished, previous], tmp_path) == 1
    assert [call.args[0] for call in public.call_args_list] == ["bootstrap-static", "event/9/live"]
    assert (tmp_path / "2026-2027/gw09.json").exists()


def test_forecast_error_by_source_and_team_projection(snapshot, outcome):
    report = score_replay([snapshot], {("2026-2027", 9): outcome})
    # Player 8 scored 2 against 4; player 9 scored 10 against 5.
    assert report["gegenbot_forecast_by_source"]["fpl_core_insights"]["bias"] == 2
    assert report["gegenbot_forecast_by_source"]["fpl_heuristic"]["bias"] == -5
    optimizer = report["team_projection_by_policy"]["optimizer_only"]
    assert optimizer["samples"] == 1
    assert optimizer["bias"] == 60.0 - report["rounds"][0]["scores"]["optimizer_only"]
    assert "roll" not in report["team_projection_by_policy"]  # no projection frozen
    # Head-to-head only uses players with both forecasts (player 8).
    h2h = report["points_model_vs_official"]
    assert h2h["points_model"]["samples"] == h2h["official_ep_next"]["samples"] == 1
    assert h2h["points_model"]["bias"] == 0.5 and h2h["official_ep_next"]["bias"] == 1


def test_refresh_report_fetches_outcomes_and_writes_report(tmp_path, snapshot, outcome):
    import json
    (tmp_path / "snapshots" / "2026-2027").mkdir(parents=True)
    (tmp_path / "snapshots" / "2026-2027" / "gw09.json").write_text(json.dumps(snapshot))

    def fake_fetch(snapshots, destination):
        (destination / "2026-2027").mkdir(parents=True)
        (destination / "2026-2027" / "gw09.json").write_text(json.dumps(outcome))
        return 1

    with patch("src.replay.fetch_outcomes", side_effect=fake_fetch):
        report = refresh_report(tmp_path)
    assert report["rounds"][0]["status"] == "scored"
    assert json.loads((tmp_path / "report.json").read_text())["rounds"][0]["gameweek"] == 9
    assert refresh_report(tmp_path / "empty") is None


def test_daemon_alerts_when_deadline_passes_without_snapshot(tmp_path, monkeypatch):
    from src.main import _alert_if_snapshot_missing

    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    events = [{"id": 1, "deadline_time": "2026-08-21T17:30:00Z"}]
    with patch("src.main.TelegramNotifier") as notifier:
        assert _alert_if_snapshot_missing(events, 14) is True
        notifier.return_value.send_message.assert_called_once()
        assert "GW14" in notifier.return_value.send_message.call_args[0][0]

    path = tmp_path / "replay" / "snapshots" / "2026-2027" / "gw14.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    with patch("src.main.TelegramNotifier") as notifier:
        assert _alert_if_snapshot_missing(events, 14) is False
        notifier.return_value.send_message.assert_not_called()


def test_report_groups_scored_gameweeks_by_solver_settings():
    from src.replay import _solver_settings_summary

    settings = {"bench_weight": 0.1, "decay_factor": 0.85, "horizon_length": 3,
                "multi_gw_weight": 0.3, "variance_weight": 0.0}
    rounds = [
        {"gameweek": 11, "status": "scored", "solver_settings": None, "scores": {"optimizer_only": 50}},
        {"gameweek": 12, "status": "scored", "solver_settings": settings, "scores": {"optimizer_only": 60}},
        {"gameweek": 13, "status": "scored", "solver_settings": dict(settings), "scores": {"optimizer_only": 70}},
        {"gameweek": 14, "status": "missing_outcome"},
    ]
    assert _solver_settings_summary(rounds) == [
        {"settings": None, "gameweeks": [11], "mean_optimizer_score": 50},
        {"settings": settings, "gameweeks": [12, 13], "mean_optimizer_score": 65},
    ]


def test_decision_quality_scores_captaincy_and_transfers(snapshot, outcome, selection):
    # Roll keeps player 7; the executed pick (LLM in charge) swapped 7 for 16 with a hit.
    bought = dict(selection, bench=[(2, 1), (12, 3), (6, 2), (16, 2)], captain=9, vice=8)
    snapshot["policies"]["ai_director"] = bought
    for pid in range(1, 17):
        snapshot["forecasts"].setdefault(str(pid), {})
    snapshot["forecasts"]["8"]["learned"] = 9
    outcome["players"]["16"] = {"minutes": 90, "points": 8}
    later = deepcopy(outcome)
    later["gameweek"] = 10
    later["players"]["16"]["points"] = 1
    later["players"]["7"]["points"] = 5
    report = score_replay([snapshot], {("2026-2027", 9): outcome, ("2026-2027", 10): later})
    captaincy = report["decision_quality"]["captaincy"]
    assert captaincy["mean_captain_points"] == 10 and captaincy["picked_best"] == 1
    transfers = report["decision_quality"]["transfers"]["by_gameweek"][0]
    # (8 - 2) then (1 - 5), less the 4-point hit; only two of three weeks are scored.
    assert transfers["by_week"] == [6, -4] and transfers["net_points"] == -2 and transfers["weeks_scored"] == 2
    assert report["decision_quality"]["transfers"]["complete"] == 0
