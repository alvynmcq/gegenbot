"""Season-long chip scheduling."""
from collections import Counter

from src.engine import chipplan


def test_one_chip_per_week_for_the_best_total():
    gains = {"bboost": {20: 10.0, 21: 4.0}, "3xc": {20: 8.0, 22: 7.0}, "freehit": {20: -1.0}}
    assert chipplan.schedule(gains) == {"bboost": 20, "3xc": 22, "freehit": None}
    # Moving the bench boost is worth less than moving the triple captain.
    assert chipplan.schedule({"bboost": {20: 10.0, 21: 9.5}, "3xc": {20: 8.0}}) == {"bboost": 21, "3xc": 20}


def _squad():
    # Keepers 1-2, defenders 3-7, midfielders 8-12, forwards 13-15; club = id.
    positions = [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4]
    return {pid: {"element_type": pos, "team_id": pid, "xp_by_gameweek": {10: 2.0 + pid / 10}}
            for pid, pos in enumerate(positions, start=1)}


def test_doubles_raise_bench_boost_and_captain_and_blanks_raise_free_hit():
    players = _squad()
    normal = Counter({club: 1 for club in range(1, 21)})
    counts = {10: normal, 20: normal,
              21: Counter({club: 2 for club in range(1, 21)}),
              22: Counter({club: 1 for club in range(9, 21)})}
    rates = chipplan.per_fixture_rates(players, counts, [10])
    week = {w: chipplan.estimated_gains(players, players, counts, rates, w, 18.0) for w in (20, 21, 22)}
    assert week[21]["bboost"] == 2 * week[20]["bboost"] and week[21]["3xc"] == 2 * week[20]["3xc"]
    assert week[20]["freehit"] == 0.0 and week[22]["freehit"] > 8
    assert week[20]["wildcard"] == 18.0
    standing = chipplan.estimated_gains(players, players, counts, rates, 20, 18.0, free_hit_value=14.0)
    assert standing["freehit"] == 14.0


def test_later_estimates_stop_at_each_chips_expiry_and_are_discounted(monkeypatch):
    monkeypatch.setenv("CHIP_PLAN_DISCOUNT", "0.5")
    monkeypatch.setenv("CHIP_PLAN_SPREAD", "0")
    players = _squad()
    fixtures = [{"event": w, "team_h": h, "team_a": h + 1, "finished": False}
                for w in range(10, 16) for h in range(1, 21, 2)]
    later = chipplan.later_estimates(players, players, fixtures, [10, 11, 12], {"3xc": 14, "bboost": 15})
    assert sorted(later["3xc"]) == [13, 14] and sorted(later["bboost"]) == [13, 14, 15]
    assert later["3xc"][13] == round(0.5 * 3.5, 2)


def test_more_weeks_left_raise_the_value_of_waiting():
    assert chipplan.expected_best(1) == 0.0
    assert 0.5 < chipplan.expected_best(2) < chipplan.expected_best(5) < chipplan.expected_best(15) < 2.0


def test_standing_values_shrink_as_the_window_closes(monkeypatch):
    monkeypatch.setenv("CHIP_PLAN_DISCOUNT", "1")
    monkeypatch.setenv("FREE_HIT_MIN_XP_GAIN", "10")
    players = _squad()
    fixtures = [{"event": w, "team_h": h, "team_a": h + 1, "finished": False}
                for w in range(10, 39) for h in range(1, 21, 2)]
    long = chipplan.later_estimates(players, players, fixtures, [10, 11, 12], {"freehit": 38})
    short = chipplan.later_estimates(players, players, fixtures, [35, 36, 37], {"freehit": 38})
    assert long["freehit"][13] == round(10 * (1 - 0.9 ** 26), 2)
    assert short["freehit"][38] == round(10 * 0.1, 2)
