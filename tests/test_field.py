"""Overall-rank objective: a composite rival made of managers near the target rank."""
from src.engine import field


def test_target_is_the_next_milestone_unless_configured(monkeypatch):
    monkeypatch.delenv("OVERALL_RANK_TARGET", raising=False)
    assert field.target_rank(983_747) == 100_000
    assert field.target_rank(60_000) == 10_000
    assert field.target_rank(500) == 1_000
    monkeypatch.setenv("OVERALL_RANK_TARGET", "50000")
    assert field.target_rank(983_747) == 50_000


class FakeClient:
    def __init__(self, unreadable=()):
        self.unreadable = set(unreadable)
        self.pages = []

    def _request(self, method, endpoint, params=None, authenticated=False):
        self.pages.append(params["page_standings"])
        return {"standings": {"results": [{"entry": e, "total": 890 + e % 11} for e in range(1, 51)]}}

    def get_entry_picks(self, entry, gameweek):
        if entry in self.unreadable:
            raise RuntimeError("private")
        captain = 1 if entry % 2 else 2
        return {"picks": [{"element": 1, "position": 1, "is_captain": captain == 1},
                          {"element": 2, "position": 2, "is_captain": captain == 2},
                          {"element": 3, "position": 12, "is_captain": False}]}


def test_field_rival_averages_lineups_and_measures_the_gap(monkeypatch):
    monkeypatch.delenv("OVERALL_RANK_TARGET", raising=False)
    client = FakeClient()
    rival = field.field_rival(client, my_total=832, current_rank=983_747, last_gameweek=14,
                              weeks_remaining=24, sample=50)
    assert client.pages == [2000]  # rank 100,000 is on page 2,000 of 50
    assert rival["rival"] == {1: 1.5, 2: 1.5}  # captaincy split evenly; bench ignored
    assert rival["gap"] == rival["target_total"] - 832 and 890 <= rival["target_total"] <= 900
    assert rival["entry"] == "rank-100000" and rival["sampled"] == 50


def test_too_few_readable_teams_means_no_target():
    client = FakeClient(unreadable=range(1, 46))
    assert field.field_rival(client, 832, 983_747, 14, 24, sample=50) is None
    assert field.field_rival(client, 832, None, 14, 24) is None
