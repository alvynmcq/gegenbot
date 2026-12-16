"""How the AI Director's captain overrides are reviewed and recorded."""
import json
from unittest.mock import MagicMock, patch

import pytest

from src.agent.director import AIDirector, limit_to_vetoes, relevant_eo, review_captain_override
from src.engine.optimizer import CandidateSquad, OptimizationResult, PlayerPick
from src.tracker.league_scanner import LeagueAnalysis, RivalManager
from src.tracker.news_tracker import PlayerNewsIntel

WIRTZ, HAALAND, BARNES, GABRIEL = 366, 411, 453, 5


def _player(pid, name, xp, element_type=3, captain=False, vice=False, injury=1.0):
    return PlayerPick(id=pid, web_name=name, position={1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}[element_type],
                      element_type=element_type, team_name="T", team_code="T", cost_m=8.0, xp=xp,
                      injury_multiplier=injury, is_starter=True, is_captain=captain, is_vice_captain=vice)


def _squad(wirtz_xp=11.0, haaland_xp=5.2, wirtz_injury=1.0):
    wirtz = _player(WIRTZ, "Wirtz", wirtz_xp, captain=True, injury=wirtz_injury)
    haaland = _player(HAALAND, "Haaland", haaland_xp, element_type=4)
    barnes = _player(BARNES, "Barnes", 8.2, vice=True)
    gabriel = _player(GABRIEL, "Gabriel", 9.0, element_type=2)
    return CandidateSquad(name="Option 1", transfers_count=0, transfers=[], starters=[wirtz, haaland, barnes, gabriel],
                          bench=[], captain=wirtz, vice_captain=barnes, formation="1-1-2", gross_xp=50.0,
                          hit_cost=0, net_xp=50.0, total_cost_m=80.0, bank_remaining_m=0.0)


def _review(squad, target_id, mode="NEUTRAL", eo=None, flagged=(), tolerance=1.5):
    target = next(p for p in squad.starters if p.id == target_id)
    return review_captain_override(squad, target, risk_mode=mode, eo=eo or {},
                                   flagged_ids=set(flagged), tolerance=tolerance)


# GW14 2026-27: league EO from the GW13 lineups, Haaland 140% and Wirtz 80%.
GW14_EO = {HAALAND: 140.0, WIRTZ: 80.0, BARNES: 40.0}


def test_gw14_switch_to_haaland_is_rejected_for_its_projected_cost_not_ownership():
    ok, note = _review(_squad(), HAALAND, mode="CHASE", eo=GW14_EO)
    assert not ok
    assert "costs 5.8 projected points" in note and "EO" in note


def test_higher_ownership_no_longer_blocks_a_switch_that_projects_better():
    # The old shield rule rejected any move away from a captain with >= 80% EO.
    ok, note = _review(_squad(wirtz_xp=6.0, haaland_xp=7.0), HAALAND, eo=GW14_EO)
    assert ok and "at least as well" in note


def test_a_fitness_flag_on_the_solver_captain_allows_a_costly_switch():
    assert _review(_squad(), HAALAND, flagged=[WIRTZ])[0]
    assert _review(_squad(wirtz_injury=0.75), HAALAND)[0]


def test_defenders_cannot_captain_even_when_they_project_higher():
    ok, note = _review(_squad(wirtz_xp=5.0), GABRIEL)
    assert not ok and "goalkeeper/defender" in note


@pytest.mark.parametrize("mode, haaland_eo, accepted", [
    ("NEUTRAL", 140.0, True), ("NEUTRAL", 10.0, True),
    ("DEFEND", 140.0, True), ("DEFEND", 10.0, False),   # DEFEND keeps the higher-EO captain
    ("CHASE", 140.0, False), ("CHASE", 10.0, True),     # CHASE keeps the one the rivals above own less
])
def test_close_calls_are_settled_by_risk_mode(mode, haaland_eo, accepted):
    eo = {WIRTZ: 80.0, HAALAND: haaland_eo}
    assert _review(_squad(wirtz_xp=7.0, haaland_xp=6.0), HAALAND, mode=mode, eo=eo)[0] is accepted


def test_triple_captain_doubles_the_cost_of_a_switch():
    squad = _squad(wirtz_xp=7.0, haaland_xp=6.2)
    assert _review(squad, HAALAND)[0]
    squad.active_chip = "3xc"
    assert not _review(squad, HAALAND)[0]


def test_tolerance_can_be_set_from_the_environment(monkeypatch):
    from src.agent.director import captain_switch_tolerance
    monkeypatch.setenv("CAPTAIN_OVERRIDE_MAX_XP_COST", "3")
    assert captain_switch_tolerance() == 3.0
    monkeypatch.setenv("CAPTAIN_OVERRIDE_MAX_XP_COST", "junk")
    assert captain_switch_tolerance() == 1.5


def _league():
    rivals = [RivalManager(entry_id=1, player_name="a", entry_name="A", rank=1, total_points=849),
              RivalManager(entry_id=2, player_name="b", entry_name="B", rank=2, total_points=848),
              RivalManager(entry_id=99, player_name="me", entry_name="Me", rank=3, total_points=783),
              RivalManager(entry_id=4, player_name="d", entry_name="D", rank=4, total_points=700)]
    picks = {1: {WIRTZ: 2.0, HAALAND: 1.0}, 2: {WIRTZ: 2.0, HAALAND: 0.0}, 4: {HAALAND: 2.0}}
    return LeagueAnalysis(league_id=1, league_name="L", gameweek=13, total_managers=4, rivals=rivals,
                          raw_eo={WIRTZ: 133.3, HAALAND: 100.0}, rival_picks=picks)


def test_chase_measures_ownership_among_the_rivals_above_only():
    eo = relevant_eo(_league(), "CHASE", my_league_rank=3)
    assert eo[WIRTZ] == 200.0 and eo[HAALAND] == 50.0


def test_other_modes_and_missing_data_fall_back_to_whole_league_ownership():
    league = _league()
    assert relevant_eo(league, "DEFEND", 3) == league.raw_eo
    assert relevant_eo(league, "CHASE", 1) == league.raw_eo        # nobody above the leader
    assert relevant_eo(league, "CHASE", None) == league.raw_eo
    assert relevant_eo(None, "CHASE", 3) == {}


def _decide(squad, reply, **kwargs):
    response = MagicMock(status_code=200)
    response.json.return_value = {"choices": [{"message": {"content": json.dumps(
        dict({"selected_candidate_index": 0, "rationale": "Two sentences. Here."}, **reply))}}]}
    result = OptimizationResult(candidates=[squad], current_team_value_m=100.0, bank_m=0.0, free_transfers=1)
    with patch("requests.post", return_value=response) as post:
        decision = AIDirector(api_key="key").evaluate_and_decide(result, **kwargs)
    return decision, json.loads(post.call_args.kwargs["json"]["messages"][1]["content"])


def test_rejected_override_keeps_the_solver_captain_and_records_why():
    decision, _ = _decide(_squad(), {"captain_override": "Haaland", "vice_captain_override": "Wirtz"})
    assert decision.captain_name == "Wirtz" and decision.vice_captain_name == "Barnes"
    assert decision.captain_override == "Haaland" and decision.captain_override_applied is False
    assert decision.captain_override_note.startswith("Rejected: costs 5.8")
    assert decision.vice_captain_override_applied is False
    assert decision.vice_captain_override_note == "Rejected: Wirtz is the captain."
    assert decision.projected_net_xp == 50.0


def test_accepted_override_moves_the_armband_and_projection():
    news = [PlayerNewsIntel(player_id=WIRTZ, web_name="Wirtz", team_name="T", risk_level="DOUBT_50")]
    decision, _ = _decide(_squad(), {"captain_override": "Haaland", "vice_captain_override": "Barnes"},
                          news_intel=news)
    assert decision.captain_name == "Haaland" and decision.captain_override_applied is True
    assert "fitness flag" in decision.captain_override_note
    assert decision.vice_captain_override_applied is True
    assert decision.projected_net_xp == pytest.approx(44.2)


def test_override_naming_a_non_starter_is_recorded():
    decision, _ = _decide(_squad(), {"captain_override": "Salah"})
    assert decision.captain_name == "Wirtz"
    assert decision.captain_override_note == "Rejected: Salah is not in the starting XI."


def test_no_override_leaves_the_record_empty():
    decision, _ = _decide(_squad(), {})
    assert decision.captain_override_applied is None and decision.captain_override_note is None


def test_prompt_shows_each_starters_projection_and_ownership_and_the_cost_rule():
    league = _league()
    _, prompt = _decide(_squad(), {}, league_analysis=league,
                        competitive_context={"risk_mode": "CHASE", "rank_in_mini_league": 3})
    starters = prompt["candidates"][0]["starters"]
    assert "Wirtz (11.0 xP, 200% EO)" in starters and "Haaland (5.2 xP, 50% EO)" in starters
    assert prompt["candidates"][0]["captain"] == "Wirtz (11.0 xP)"
    text = prompt["instruction"]
    assert "rivals ranked above you" in text and "more than 1.5 points below" in text
    assert "Do NOT override the armband to a low-EO differential" not in text


def test_veto_only_mode_records_the_override_as_not_applied():
    director, _ = _decide(_squad(), {"captain_override": "Haaland"})
    solver = AIDirector(api_key="")._build_fallback_decision(
        OptimizationResult(candidates=[_squad()], current_team_value_m=100.0, bank_m=0.0, free_transfers=1))
    final = limit_to_vetoes(director, solver)
    assert final.captain_name == "Wirtz" and final.captain_override == "Haaland"
    assert final.captain_override_applied is False
    assert final.captain_override_note.startswith("Not applied: Director limited to vetoes.")


def test_decision_history_stores_the_override_outcome(tmp_path):
    from src.main import _append_decision_history
    decision, _ = _decide(_squad(), {"captain_override": "Haaland"})
    path = tmp_path / "history.json"
    _append_decision_history(decision, 14, None, history_file_path=path)
    entry = json.loads(path.read_text())[0]
    assert entry["captain"] == "Wirtz" and entry["captain_override"] == "Haaland"
    assert entry["captain_override_applied"] is False
    assert entry["captain_override_note"].startswith("Rejected: costs 5.8")


FIELD = {"name": "managers near rank 100,000", "objective": "overall_rank",
         "eo": {WIRTZ: 60.0, HAALAND: 150.0, BARNES: 5.0}}


def test_overall_rank_objective_measures_ownership_against_the_rank_target():
    league = _league()   # mini-league EO would give Wirtz 200% and Haaland 50%
    _, prompt = _decide(_squad(), {}, league_analysis=league, target=FIELD,
                        competitive_context={"risk_mode": "CHASE", "rank_in_mini_league": 3})
    starters = prompt["candidates"][0]["starters"]
    assert "Wirtz (11.0 xP, 60% EO)" in starters and "Haaland (5.2 xP, 150% EO)" in starters
    text = prompt["instruction"]
    assert text.count("managers near rank 100,000") >= 2 and "OBJECTIVE: overall rank" in text
    assert "mini-league ownership is not used" in prompt["league_threats"]["note"]
    assert "rival_captains" not in prompt["league_threats"]


def test_close_call_under_overall_rank_uses_the_rank_targets_ownership():
    squad = _squad(wirtz_xp=7.0, haaland_xp=6.0)
    # CHASE keeps the lower-EO captain: against the field that is Wirtz (60%), not Haaland (150%).
    decision, _ = _decide(squad, {"captain_override": "Haaland"}, target=FIELD,
                          competitive_context={"risk_mode": "CHASE"})
    assert decision.captain_name == "Wirtz"
    assert "Haaland 6.0 xP / 150% EO vs Wirtz 7.0 xP / 60% EO" in decision.captain_override_note


def test_mini_league_target_also_replaces_league_wide_ownership():
    target = {"name": "A (league leader)", "objective": "mini_league", "eo": {WIRTZ: 200.0, HAALAND: 100.0}}
    _, prompt = _decide(_squad(), {}, league_analysis=_league(), target=target,
                        competitive_context={"risk_mode": "CHASE", "rank_in_mini_league": 3})
    assert "Wirtz (11.0 xP, 200% EO)" in prompt["candidates"][0]["starters"]
    assert "OBJECTIVE: overall rank" not in prompt["instruction"]
    assert "rival_captains" in prompt["league_threats"]


@pytest.mark.parametrize("gap, weeks, mode", [
    (120.0, 24, "CHASE"), (24.0, 24, "CHASE"), (23.0, 24, "NEUTRAL"),
    (0.0, 24, "NEUTRAL"), (-24.0, 24, "DEFEND"), (5.0, 1, "CHASE"),
])
def test_rank_target_mode_follows_the_gap_per_remaining_week(gap, weeks, mode):
    from src.main import _rank_target_mode
    got, note = _rank_target_mode({"name": "managers near rank 100,000", "gap": gap, "weeks_remaining": weeks})
    assert got == mode and "managers near rank 100,000" in note


def test_director_target_turns_the_composite_rival_into_ownership_percentages():
    from src.main import director_target
    h2h = {"name": "managers near rank 100,000", "rival": {"411": 1.5, 366: 0.6}}
    assert director_target(h2h, "overall_rank") == {
        "name": "managers near rank 100,000", "objective": "overall_rank", "eo": {411: 150.0, 366: 60.0}}
    assert director_target(None, "overall_rank") is None
    assert director_target({"name": "x", "rival": {}}, "overall_rank") is None


def _intel(pid, name, risk, status="a", chance=100):
    return PlayerNewsIntel(player_id=pid, web_name=name, team_name="T", status=status,
                           chance_of_playing_next_round=chance, risk_level=risk)


def test_llm_veto_needs_fpl_flag_or_named_out_news():
    """GW15 dry run: old groin-rehab chatter (MONITOR, FPL 100%) vetoed a fit Haaland."""
    news = {HAALAND: _intel(HAALAND, "Haaland", "MONITOR"),
            480: _intel(480, "Gibbs-White", "MONITOR"),
            368: _intel(368, "Szoboszlai", "RULED_OUT"),
            WIRTZ: _intel(WIRTZ, "Wirtz", "DOUBT_75", status="d", chance=75)}
    decision, _ = _decide(_squad(), {"veto_player_ids": [368, 480, HAALAND, WIRTZ, 999],
                                     "veto_reason": "groin rehab"}, news_intel=news)
    assert decision.veto_player_ids == [368, WIRTZ]
    assert decision.rejected_veto_ids == [480, HAALAND, 999]
    assert "Haaland (FPL 100%, news MONITOR)" in decision.veto_note
    assert "player 999 (no news on record)" in decision.veto_note


def test_all_vetoes_rejected_clears_the_reason():
    decision, _ = _decide(_squad(), {"veto_player_ids": [HAALAND], "veto_reason": "groin"},
                          news_intel={HAALAND: _intel(HAALAND, "Haaland", "MONITOR")})
    assert decision.veto_player_ids == [] and decision.veto_reason is None


def test_vetoes_pass_through_when_no_news_was_gathered():
    decision, _ = _decide(_squad(), {"veto_player_ids": [HAALAND], "veto_reason": "late test"})
    assert decision.veto_player_ids == [HAALAND] and decision.rejected_veto_ids == []


def test_veto_reason_states_fpls_figure_not_the_llms_wording():
    """GW16 dry run: the Director called Van Hecke 'ruled out' while FPL had him at 75%."""
    wirtz = PlayerNewsIntel(player_id=WIRTZ, web_name="Wirtz", team_name="T", status="d",
                            chance_of_playing_next_round=75, risk_level="DOUBT_75",
                            official_fpl_news="Illness - 75% chance of playing")
    decision, prompt = _decide(_squad(), {"veto_player_ids": [WIRTZ],
                                          "veto_reason": "Wirtz is ruled out in breaking news"},
                               news_intel={WIRTZ: wirtz})
    assert decision.veto_player_ids == [WIRTZ]
    assert decision.veto_reason == (
        "News veto: Wirtz: FPL 75% to play (Illness - 75% chance of playing), news DOUBT_75.")
    assert "a 75% doubt is a doubt, not out" in prompt["instruction"]
