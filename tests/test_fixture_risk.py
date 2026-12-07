"""Blank and double gameweeks: rebuilding what was known, and predicting the rest."""
from src.engine import fixture_risk as fr


def _season(moves=()):
    """Four clubs, a round robin over weeks 1-6; ``moves`` = [(fixture id, new week)]."""
    pairs = [(1, 2), (3, 4), (1, 3), (2, 4), (1, 4), (2, 3)]
    fixtures, fid = [], 0
    for week in range(1, 7):
        for h, a in pairs[(week - 1) % 3 * 2:(week - 1) % 3 * 2 + 2]:
            fid += 1
            fixtures.append({"id": fid, "event": week, "team_h": h, "team_a": a, "finished": False})
    for fixture_id, week in moves:
        fixtures[fixture_id - 1]["event"] = week
    return fixtures


def test_a_blank_is_matched_to_its_replay_and_hidden_until_announced():
    fixtures = _season([(7, 6)])  # week 4's 1-2 replayed in week 6
    assert fr.moved_matches(fixtures) == {7: 4}
    moved = {7: 4}
    seen = lambda gw: next(f["event"] for f in fr.known_schedule(fixtures, gw, moved, 1, 1) if f["id"] == 7)
    assert seen(2) == 4      # before the blank is announced: in its original week
    assert seen(3) is None   # postponed, no date yet
    assert seen(5) == 6      # replay announced


def test_expected_counts_spread_blank_risk_and_undated_matches_into_replay_weeks():
    model = fr.RiskModel(blank_rate={30: 0.2}, strength_ratio=2.0, replay_weeks={34: 1.0})
    fixtures = [{"id": 1, "event": 30, "team_h": 1, "team_a": 2, "finished": False},
                {"id": 2, "event": 34, "team_h": 1, "team_a": 2, "finished": False},
                {"id": 3, "event": None, "team_h": 3, "team_a": 4, "finished": False},
                {"id": 4, "event": 34, "team_h": 3, "team_a": 4, "finished": False}]
    counts = fr.expected_counts(fixtures, 20, [30, 34], {1: 5, 2: 3, 3: 3, 4: 3}, model)
    strong, weak = counts[30][1], counts[30][2]
    assert strong < weak < 1          # the stronger club is likelier to blank
    assert counts[34][3] == 2.0       # the undated match comes back as a double
    assert counts[34][1] == 1 + (1 - strong)  # expected blanks are replayed
    assert fr.expected_counts(fixtures, 20, [30], {}, None)[30][1] == 1  # no model: as listed


def test_fit_learns_blank_weeks_and_replay_weeks():
    # Week 4: strong clubs 1 and 2 blank; week 5: strong 1 and weak 4.
    seasons = {"2022-23": (_season([(7, 6), (9, 6)]), {1: 5, 2: 5, 3: 2, 4: 2}),
               "2020-21": (_season([(1, 5)]), {})}  # irregular: ignored
    model = fr.fit(seasons, smooth=0)
    assert model.seasons == ["2022-23"]
    assert model.blank_rate[4] == 0.5 and model.blank_rate[1] == 0.0
    assert model.blank_rate[5] == 0.5 and model.replay_weeks == {6: 1.0}
    assert model.strength_ratio > 1
