"""The learned forecast drives next-gameweek picks by default and is benched by a live guard."""
import json
from unittest.mock import patch

from src.engine.metrics import calculate_player_metrics
from src.replay import _learned_summary, learned_guard, read_learned_guard, refresh_report


def _metrics(**kwargs):
    bootstrap = {"elements": [{"id": 1, "web_name": "A", "element_type": 3, "team": 1, "now_cost": 60,
                               "form": "3", "points_per_game": "3", "ep_next": "4.0", "status": "a",
                               "selected_by_percent": "1"}],
                 "teams": [{"id": 1, "name": "One", "short_name": "ONE"}, {"id": 2, "name": "Two", "short_name": "TWO"}],
                 "events": [{"id": 5, "is_next": True}]}
    fixtures = [{"id": 1, "event": 5, "team_h": 1, "team_a": 2, "finished": False,
                 "team_h_difficulty": 3, "team_a_difficulty": 3}]
    return calculate_player_metrics(bootstrap, fixtures, current_event=5, odds_data={},
                                    schedule_complete=True, **kwargs).iloc[0]


def test_learned_is_default_and_falls_back_to_ep_next(monkeypatch):
    monkeypatch.delenv("FORECAST_NEXT_GW_SOURCE", raising=False)
    row = _metrics(learned_forecasts={1: 6.5})
    assert (row["xp"], row["xp_source"], row["learned_xp"]) == (6.5, "learned_model", 6.5)
    # No champion yet: ep_next.
    row = _metrics(learned_forecasts=None)
    assert (row["xp"], row["xp_source"]) == (4.0, "fpl_ep_next")
    # Benched by the guard: ep_next, with the learned forecast still recorded.
    row = _metrics(learned_forecasts={1: 6.5}, next_gw_source="ep_next")
    assert (row["xp"], row["xp_source"], row["learned_xp"]) == (4.0, "fpl_ep_next", 6.5)
    monkeypatch.setenv("FORECAST_NEXT_GW_SOURCE", "ep_next")
    assert _metrics(learned_forecasts={1: 6.5})["xp_source"] == "fpl_ep_next"


def _week(gw, learned, official, learned_top=6.0, official_top=6.0):
    return {"season": "2026-2027", "gameweek": gw, "samples": 100, "learned_rmse": learned,
            "official_rmse": official, "learned_top": learned_top, "official_top": official_top}


def test_guard_trusts_backtest_until_three_live_weeks_then_judges_latest_three():
    assert learned_guard([_week(11, 3.0, 2.0)])["use_learned"] is True
    winning = [_week(gw, 2.0, 2.2) for gw in (11, 12, 13)]
    assert learned_guard(winning)["use_learned"] is True
    losing = winning + [_week(gw, 2.5, 2.2) for gw in (14, 15, 16)]
    guard = learned_guard(losing)
    assert guard["use_learned"] is False and "higher error" in guard["reason"]
    # Back in once the latest three favour it again.
    assert learned_guard(losing + [_week(gw, 1.9, 2.2) for gw in (17, 18, 19)])["use_learned"] is True


def test_guard_benches_a_model_that_ranks_top_players_worse():
    weeks = [_week(gw, 2.0, 2.2, learned_top=5.0, official_top=6.0) for gw in (11, 12, 13)]
    guard = learned_guard(weeks)
    assert guard["use_learned"] is False and "top players" in guard["reason"]
    small_gap = [_week(gw, 2.0, 2.2, learned_top=5.7, official_top=6.0) for gw in (11, 12, 13)]
    assert learned_guard(small_gap)["use_learned"] is True
    assert _learned_summary(weeks)["guard"]["use_learned"] is False


def _snapshot(gw, learned, official):
    pick = {"starters": [[1, 1], [3, 2], [4, 2], [5, 2], [8, 3], [9, 3], [10, 3], [11, 3], [13, 4], [14, 4], [15, 4]],
            "bench": [[2, 1], [12, 3], [6, 2], [7, 2]], "captain": 8, "vice": 9, "chip": None, "hit": 0}
    return {"version": 1, "season": "2026-2027", "gameweek": gw, "captured_at": f"2026-10-{gw:02}T10:00:00Z",
            "deadline": f"2026-10-{gw:02}T11:00:00Z", "provenance": "gegenbot",
            "forecasts": {str(pid): {"official_ep_next": official(pid), "learned": learned(pid)} for pid in range(1, 16)},
            "policies": {"optimizer_only": pick}}


def _outcome(gw):
    return {"version": 1, "season": "2026-2027", "gameweek": gw, "finalized": True,
            "deadline": f"2026-10-{gw:02}T11:00:00Z", "collected_at": f"2026-10-{gw + 3:02}T00:00:00Z",
            "players": {str(pid): {"minutes": 90, "points": pid % 5} for pid in range(1, 16)}}


def test_refresh_alerts_once_when_the_guard_flips(tmp_path):
    for gw in (11, 12, 13):
        folder = tmp_path / "snapshots" / "2026-2027"
        folder.mkdir(parents=True, exist_ok=True)
        # The learned model is far off; ep_next is exact.
        (folder / f"gw{gw}.json").write_text(json.dumps(_snapshot(gw, lambda pid: 9.0, lambda pid: pid % 5)))
        out = tmp_path / "outcomes" / "2026-2027"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"gw{gw}.json").write_text(json.dumps(_outcome(gw)))

    assert read_learned_guard(tmp_path)["use_learned"] is True  # no report yet
    with patch("src.replay.fetch_outcomes", return_value=0), \
            patch("src.notifier.telegram.TelegramNotifier.send_message") as send:
        refresh_report(tmp_path)
        refresh_report(tmp_path)
    assert read_learned_guard(tmp_path)["use_learned"] is False
    assert send.call_count == 1 and "benched" in send.call_args[0][0]
