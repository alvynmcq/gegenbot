"""FPL Review projections: loading the export, using it as a forecast, reminders."""
import os

from src.engine.fplreview import load_review_forecasts, reminder_due
from src.replay import choose_next_gw_source

HEADER = "Pos,ID,Name,BV,SV,Team,15_xMins,15_Pts,16_xMins,16_Pts,Elite%\n"
BOOTSTRAP = {"elements": [{"id": 1}, {"id": 2}]}


def _export(folder, header=HEADER, rows=("GKP,1,Raya,6.2,6.1,ARS,94,4.12,93,4.11,46.7%",
                                         "FWD,2,Haaland,15,15,MCI,93,6.99,90,,90.0%"), name="fplreview_1.csv"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(header + "\n".join(rows) + "\n")
    return path


def test_a_fresh_export_loads_every_week_and_is_archived(tmp_path):
    _export(tmp_path / "fplreview")
    forecasts, note = load_review_forecasts(tmp_path, BOOTSTRAP, 15, season="2026-2027")
    assert forecasts == {1: {15: 4.12, 16: 4.11}, 2: {15: 6.99, 16: 0.0}}
    assert "GW15-16" in note and (tmp_path / "fplreview" / "archive" / "2026-2027" / "gw15.csv").exists()


def test_stale_or_partial_exports_are_refused(tmp_path):
    _export(tmp_path / "fplreview")
    forecasts, note = load_review_forecasts(tmp_path, BOOTSTRAP, 16)
    assert forecasts is None and "starts at GW15" in note
    forecasts, note = load_review_forecasts(tmp_path, {"elements": [{"id": i} for i in range(1, 10)]}, 15)
    assert forecasts is None and "22%" in note
    assert load_review_forecasts(tmp_path / "none", BOOTSTRAP, 15)[0] is None


def test_the_newest_export_wins(tmp_path):
    old = _export(tmp_path / "fplreview", name="a.csv")
    os.utime(old, (1, 1))
    _export(tmp_path / "fplreview", header=HEADER.replace("15_", "17_").replace("16_", "18_"), name="b.csv")
    assert load_review_forecasts(tmp_path, BOOTSTRAP, 17)[0][1] == {17: 4.12, 18: 4.11}


def test_selected_review_forecasts_cover_the_whole_horizon(monkeypatch):
    from src.engine.metrics import calculate_player_metrics

    monkeypatch.setenv("HORIZON_LENGTH", "2")
    bootstrap = {"elements": [{"id": 1, "web_name": "A", "element_type": 3, "team": 1, "now_cost": 60,
                               "form": "3", "points_per_game": "3", "ep_next": "4.0", "status": "a",
                               "selected_by_percent": "1"}],
                 "teams": [{"id": 1, "name": "One", "short_name": "ONE"}, {"id": 2, "name": "Two", "short_name": "TWO"}],
                 "events": [{"id": 5, "is_next": True}]}
    fixtures = [{"id": n, "event": gw, "team_h": 1, "team_a": 2, "finished": False,
                 "team_h_difficulty": 3, "team_a_difficulty": 3} for n, gw in ((1, 5), (2, 6))]
    review = {1: {5: 6.5, 6: 5.5}}

    def row(source):
        return calculate_player_metrics(bootstrap, fixtures, current_event=5, odds_data={}, schedule_complete=True,
                                        review_forecasts=review, next_gw_source=source).iloc[0]

    chosen = row("fplreview")
    assert (chosen["xp"], chosen["xp_source"], chosen["xp_by_gameweek"]) == (6.5, "fplreview", {5: 6.5, 6: 5.5})
    # Frozen for scoring even when another forecast is in use.
    other = row("ep_next")
    assert (other["xp"], other["review_xp"]) == (4.0, 6.5)


def test_the_selector_can_choose_fplreview():
    week = lambda gw: {"season": "2026-2027", "gameweek": gw, "samples": 100, "rmse": 2.0,
                       "official_rmse": 2.2, "top": 7.0, "official_top": 6.0}
    assert choose_next_gw_source({"fplreview": [week(gw) for gw in range(10, 14)]})["source"] == "fplreview"


def test_reminders_once_per_stage_until_a_fresh_export_arrives(tmp_path):
    sent = set()
    assert reminder_due(tmp_path, 15, 20, sent) is None  # no folder: not subscribed
    _export(tmp_path / "fplreview")
    assert reminder_due(tmp_path, 15, 20, sent) is None  # fresh
    first = reminder_due(tmp_path, 16, 20, sent)
    assert "GW16" in first and reminder_due(tmp_path, 16, 19, sent) is None
    assert reminder_due(tmp_path, 16, 3, sent) is not None and reminder_due(tmp_path, 16, 30, sent) is None


def test_fplreview_is_used_on_trial_until_its_weeks_are_scored_then_must_qualify():
    def week(gw, rmse, top):
        return {"season": "2026-2027", "gameweek": gw, "samples": 100, "rmse": rmse,
                "official_rmse": 2.2, "top": top, "official_top": 6.0}

    model = [week(gw, 2.1, 6.5) for gw in range(11, 15)]
    choice = choose_next_gw_source({"points_model": model}, trial=("fplreview",))
    assert (choice["source"], choice["fallback"]) == ("fplreview", "model")
    assert "0 of 4" in choice["verdicts"]["fplreview"]
    # Without exports there is no trial.
    assert choose_next_gw_source({"points_model": model})["source"] == "model"
    # Four scored weeks, losing on top players: back to the evidence.
    losing = [week(gw, 2.0, 5.5) for gw in range(15, 19)]
    assert choose_next_gw_source({"points_model": model, "fplreview": losing}, trial=("fplreview",))["source"] == "model"
    winning = [week(gw, 2.0, 7.5) for gw in range(15, 19)]
    choice = choose_next_gw_source({"points_model": model, "fplreview": winning}, trial=("fplreview",))
    assert (choice["source"], choice["fallback"]) == ("fplreview", "model")


def test_minutes_hybrid_keeps_scoring_rates_and_takes_the_minutes():
    import pytest

    from src.engine import points_model as pm
    from tests.test_points_model import _row

    import pandas as pd
    history = pd.DataFrame([_row(10, gw, 4, 1, xg=0.7, xa=0.1) for gw in range(1, 9)]
                           + [_row(12, gw, 3, 1, minutes=0) for gw in range(1, 9)]
                           + [_row(20, gw, 1, 2, xgc=1.5, saves=3) for gw in range(1, 9)])
    bootstrap = {"elements": [{"id": 10, "element_type": 4, "team": 1}, {"id": 12, "element_type": 3, "team": 1},
                              {"id": 20, "element_type": 1, "team": 2}]}
    fixtures = [{"event": 9, "team_h": 1, "team_a": 2}, {"event": 10, "team_h": 1, "team_a": 2},
                {"event": 10, "team_h": 2, "team_a": 1}]
    plain = pm.forecast_players(bootstrap, history, fixtures, 9, 2)
    minutes = {10: {9: 90.0, 10: 180.0}, 12: {9: 90.0, 10: 0.0}}
    hybrid = pm.forecast_hybrid(bootstrap, history, fixtures, 9, 2, minutes)
    assert set(hybrid) == {10, 12}  # only players FPL Review lists
    # Our model shrinks minutes toward a squad-player prior; 90 from FPL Review lifts a starter a little.
    assert plain[10][9] < hybrid[10][9] < plain[10][9] * 1.3
    assert hybrid[10][10] == pytest.approx(2 * hybrid[10][9], rel=0.25)  # 180 minutes over a double
    assert hybrid[12][9] > plain[12][9] + 1 and hybrid[12][10] == 0.0  # the minutes decide
