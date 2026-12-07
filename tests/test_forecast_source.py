"""Live replay evidence picks the next-gameweek forecast: ep_next until another beats it."""
import json
from unittest.mock import patch

from src.engine.metrics import calculate_player_metrics
from src.replay import SELECT_GAMEWEEKS, choose_next_gw_source, read_next_gw_source, refresh_report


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


def test_next_gw_source_selects_the_forecast(monkeypatch):
    monkeypatch.delenv("FORECAST_NEXT_GW_SOURCE", raising=False)
    row = _metrics(learned_forecasts={1: 6.5})
    assert (row["xp"], row["xp_source"], row["learned_xp"]) == (4.0, "fpl_ep_next", 6.5)
    row = _metrics(learned_forecasts={1: 6.5}, next_gw_source="learned")
    assert (row["xp"], row["xp_source"]) == (6.5, "learned_model")
    # Chosen but missing: ep_next.
    assert _metrics(learned_forecasts=None, next_gw_source="learned")["xp_source"] == "fpl_ep_next"


def _week(gw, rmse, official, top=6.0, official_top=6.0):
    return {"season": "2026-2027", "gameweek": gw, "samples": 100, "rmse": rmse,
            "official_rmse": official, "top": top, "official_top": official_top}


def test_ep_next_until_a_forecast_wins_the_window_on_error_and_top_players():
    n = SELECT_GAMEWEEKS
    short = [_week(gw, 2.0, 2.2, top=7.0) for gw in range(10, 10 + n - 1)]
    choice = choose_next_gw_source({"learned": short})
    assert choice["source"] == "ep_next" and f"{n - 1} of {n}" in choice["verdicts"]["learned"]
    full = short + [_week(10 + n - 1, 2.0, 2.2, top=7.0)]
    assert choose_next_gw_source({"learned": full})["source"] == "learned"
    # Lower error but weaker top players: not enough.
    shrunk = [_week(gw, 2.0, 2.2, top=5.0) for gw in range(10, 10 + n)]
    assert choose_next_gw_source({"learned": shrunk})["source"] == "ep_next"
    # Only the latest window counts; both qualify, the larger top-player gain wins.
    model = [_week(gw, 2.1, 2.2, top=6.5) for gw in range(10, 10 + n)]
    old_losses = [_week(gw, 3.0, 2.2) for gw in range(10 - n, 10)]
    choice = choose_next_gw_source({"learned": old_losses + full, "points_model": model})
    assert choice["source"] == "learned" and "beats" in choice["verdicts"]["points_model"]
    # A forecast that starts losing is dropped again.
    slipping = model + [_week(gw, 2.4, 2.2) for gw in range(10 + n, 10 + 2 * n)]
    assert choose_next_gw_source({"points_model": slipping})["source"] == "ep_next"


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


def test_refresh_switches_to_a_winning_forecast_and_alerts_once(tmp_path):
    for gw in range(11, 17):
        folder = tmp_path / "snapshots" / "2026-2027"
        folder.mkdir(parents=True, exist_ok=True)
        # The learned model is exact; ep_next is flat.
        (folder / f"gw{gw}.json").write_text(json.dumps(_snapshot(gw, lambda pid: pid % 5, lambda pid: 2.0)))
        out = tmp_path / "outcomes" / "2026-2027"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"gw{gw}.json").write_text(json.dumps(_outcome(gw)))

    assert read_next_gw_source(tmp_path)["source"] == "ep_next"  # no report yet
    with patch("src.replay.fetch_outcomes", return_value=0), \
            patch("src.notifier.telegram.TelegramNotifier.send_message") as send:
        refresh_report(tmp_path)
        refresh_report(tmp_path)
    assert read_next_gw_source(tmp_path)["source"] == "learned"
    assert send.call_count == 1 and "learned" in send.call_args[0][0]


def test_blend_is_half_learned_half_points_model_and_selectable():
    from src.engine.metrics import blend_forecast

    assert blend_forecast(6.0, 4.0) == 5.0
    model = {1: {5: 4.0}}
    row = _metrics(learned_forecasts={1: 6.0}, model_forecasts=model, next_gw_source="blend")
    assert (row["xp"], row["xp_source"], row["blend_xp"]) == (5.0, "blend_model", 5.0)
    # Without a learned forecast there is no blend.
    assert _metrics(model_forecasts=model, next_gw_source="blend")["blend_xp"] is None
    weeks = lambda top: [_week(gw, 2.0, 2.2, top=top) for gw in range(10, 10 + SELECT_GAMEWEEKS)]
    assert choose_next_gw_source({"points_model": weeks(6.5), "blend": weeks(7.0)})["source"] == "blend"


def test_snapshots_freeze_the_blend_for_live_scoring():
    import pandas as pd
    from src.replay import freeze_forecasts

    players = pd.DataFrame([{"id": 1, "xp": 5.0, "points_per_game": 3.0, "fixtures_in_gw": 1, "model_xp": 4.0,
                             "learned_xp": 6.0, "blend_xp": 5.0, "xp_source": "blend_model"}])
    frozen = freeze_forecasts(players, {"elements": [{"id": 1, "ep_next": "4.5"}]})["1"]
    assert (frozen["points_model"], frozen["learned"], frozen["blend"]) == (4.0, 6.0, 5.0)
