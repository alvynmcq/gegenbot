"""Tests for NewsTracker and Live News Grounding in AI Decision Director."""

from unittest.mock import MagicMock, patch
import pytest

from src.agent.director import AIDirector, DecisionOutput
from src.engine.optimizer import CandidateSquad, OptimizationResult, PlayerPick, TransferMove
from src.notifier.telegram import TelegramNotifier
from src.tracker.news_tracker import NewsTracker, PlayerNewsIntel


def _create_mock_player(
    p_id: int,
    name: str,
    pos: str = "MID",
    cost: float = 8.0,
    xp: float = 6.0,
    is_starter: bool = True,
    is_captain: bool = False,
    is_vc: bool = False,
) -> PlayerPick:
    return PlayerPick(
        id=p_id,
        web_name=name,
        position=pos,
        element_type=3 if pos == "MID" else 4,
        team_name="Arsenal",
        team_code="ARS",
        cost_m=cost,
        xp=xp,
        is_starter=is_starter,
        is_captain=is_captain,
        is_vice_captain=is_vc,
    )


def test_news_tracker_risk_level_determination():
    tracker = NewsTracker(enable_web_search=False)

    # 1. Healthy player
    assert tracker._determine_risk_level("a", None, "") == "CLEARED"
    assert tracker._determine_risk_level("a", 100, "") == "CLEARED"

    # 2. Ruled out / suspended
    assert tracker._determine_risk_level("i", 0, "Hamstring injury") == "RULED_OUT"
    assert tracker._determine_risk_level("s", None, "Suspended") == "RULED_OUT"
    assert tracker._determine_risk_level("a", 25, "Knock") == "RULED_OUT"

    # 3. 50% doubt
    assert tracker._determine_risk_level("d", 50, "Illness") == "DOUBT_50"
    assert tracker._determine_risk_level("d", None, "Doubtful") == "DOUBT_50"

    # 4. 75% doubt
    assert tracker._determine_risk_level("a", 75, "Tight groin") == "DOUBT_75"

    # 5. Active news text but status 'a'
    assert tracker._determine_risk_level("a", 100, "Joined team in training") == "MONITOR"


def test_news_tracker_build_player_intel():
    tracker = NewsTracker(enable_web_search=False)
    intel = tracker.build_player_intel(
        player_id=1,
        web_name="Saka",
        team_name="Arsenal",
        status="d",
        chance_of_playing_next_round=75,
        official_fpl_news="Knock - 75% chance of playing",
        news_added="2026-08-23 14:00:00",
        fetch_live_web=False,
    )

    assert intel.player_id == 1
    assert intel.web_name == "Saka"
    assert intel.risk_level == "DOUBT_75"
    assert "Saka (Arsenal) - Risk: DOUBT_75 | [75% chance]" in intel.summary()


def test_news_tracker_extract_focal_players_from_bootstrap():
    tracker = NewsTracker(enable_web_search=False)
    mock_bootstrap = {
        "teams": [{"id": 1, "name": "Arsenal", "short_name": "ARS"}],
        "elements": [
            {
                "id": 10,
                "web_name": "Saka",
                "team": 1,
                "status": "d",
                "chance_of_playing_next_round": 75,
                "news": "Knock",
                "news_added": "2026-08-20",
            },
            {
                "id": 11,
                "web_name": "Saliba",
                "team": 1,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "news": "",
            },
            {
                "id": 12,
                "web_name": "Havertz",
                "team": 1,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "news": "",
            },
        ],
    }

    # Extract with focal ID 12 (Havertz) + Saka (flagged)
    intel_map = tracker.extract_focal_players_from_bootstrap(
        bootstrap_data=mock_bootstrap,
        focal_player_ids={12},
    )

    assert 10 in intel_map  # Saka because status != 'a'
    assert 12 in intel_map  # Havertz because focal player
    assert 11 not in intel_map  # Saliba is healthy and not in focal set


def test_ai_director_incorporates_news_intel():
    director = AIDirector(api_key="mock_key")

    saka = _create_mock_player(10, "Saka", is_captain=True)
    havertz = _create_mock_player(12, "Havertz", is_vc=True)
    bench_p = _create_mock_player(13, "Raya", pos="GKP", is_starter=False)

    cand = CandidateSquad(
        name="Candidate 1",
        transfers_count=0,
        transfers=[],
        starters=[saka, havertz],
        bench=[bench_p],
        captain=saka,
        vice_captain=havertz,
        formation="3-5-2",
        gross_xp=15.0,
        hit_cost=0,
        net_xp=15.0,
        total_cost_m=80.0,
        bank_remaining_m=1.0,
    )

    opt_result = OptimizationResult(
        candidates=[cand],
        current_team_value_m=100.0,
        bank_m=1.0,
        free_transfers=1,
    )

    news_intel = {
        10: PlayerNewsIntel(
            player_id=10,
            web_name="Saka",
            team_name="Arsenal",
            status="d",
            chance_of_playing_next_round=75,
            official_fpl_news="Muscle fatigue",
            risk_level="DOUBT_75",
        )
    }

    mock_llm_response = {
        "choices": [
            {
                "message": {
                    "content": '{"selected_candidate_index": 0, "rationale": "Selected Candidate 1 due to high floor. Armband retained on Saka despite minor fatigue alert."}'
                }
            }
        ]
    }

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_llm_response
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        decision = director.evaluate_and_decide(
            optimization_result=opt_result,
            news_intel=news_intel,
        )

        assert decision.source == "LLM_DIRECTOR"
        assert decision.selected_candidate_index == 0
        assert len(decision.news_alerts) == 1
        assert "Saka (Arsenal) - Risk: DOUBT_75" in decision.news_alerts[0]

        # Verify prompt payload sent to LLM included breaking news
        call_payload = mock_post.call_args[1]["json"]
        user_content = json_str = call_payload["messages"][1]["content"]
        assert "breaking_news_and_injuries" in user_content
        assert "Saka (Arsenal)" in user_content


def test_telegram_notifier_renders_news_alerts():
    saka = _create_mock_player(10, "Saka", is_captain=True)
    havertz = _create_mock_player(12, "Havertz", is_vc=True)
    bench_p = _create_mock_player(13, "Raya", pos="GKP", is_starter=False)

    cand = CandidateSquad(
        name="Roll Transfer",
        transfers_count=0,
        transfers=[],
        starters=[saka, havertz],
        bench=[bench_p],
        captain=saka,
        vice_captain=havertz,
        formation="3-5-2",
        gross_xp=15.0,
        hit_cost=0,
        net_xp=15.0,
        total_cost_m=80.0,
        bank_remaining_m=1.0,
    )

    decision = DecisionOutput(
        selected_candidate_index=0,
        selected_candidate=cand,
        chosen_move_name="Roll Transfer",
        transfers_description="No transfers (Roll/Bank transfer).",
        captain_name="Saka",
        vice_captain_name="Havertz",
        projected_net_xp=15.0,
        rationale="Rolled transfer to preserve flexibility.",
        source="LLM_DIRECTOR",
        news_alerts=["Saka (Arsenal) - Risk: DOUBT_75 | [75% chance] | FPL: Muscle fatigue"],
    )

    notifier = TelegramNotifier()
    alert_msg = notifier.build_pre_deadline_alert(decision=decision, gameweek=3, is_live_execution=False)

    assert "PRESS CONFERENCE & NEWS ALERTS:" in alert_msg
    assert "Saka (Arsenal) - Risk: DOUBT_75" in alert_msg
    assert "AI DIRECTOR RATIONALE:" in alert_msg


def test_telegram_sanitize_markdown():
    """Verify sanitize_markdown escapes intra-word underscores and unclosed formatting characters."""
    sanitized = TelegramNotifier.sanitize_markdown("Risk: DOUBT_75 | [75% chance]")
    assert "DOUBT\\_75" in sanitized

    # Unmatched underscores, asterisks, backticks
    assert TelegramNotifier.sanitize_markdown("• *Bold* and _Italic_") == "• *Bold* and _Italic_"
    assert TelegramNotifier.sanitize_markdown("• *Bold* and _Unmatched") == "• *Bold* and \\_Unmatched"
    assert TelegramNotifier.sanitize_markdown("• `code` and `unmatched") == "• `code` and \\`unmatched"
    assert TelegramNotifier.sanitize_markdown("• *Bold* and *unmatched") == "• *Bold* and \\*unmatched"


def test_ai_director_captain_override_and_veto_output():
    director = AIDirector(api_key="mock_key")

    saka = _create_mock_player(10, "Saka", is_captain=True)
    havertz = _create_mock_player(12, "Havertz", is_vc=True)
    bench_p = _create_mock_player(13, "Raya", pos="GKP", is_starter=False)

    cand = CandidateSquad(
        name="Candidate 1",
        transfers_count=0,
        transfers=[],
        starters=[saka, havertz],
        bench=[bench_p],
        captain=saka,
        vice_captain=havertz,
        formation="3-5-2",
        gross_xp=15.0,
        hit_cost=0,
        net_xp=15.0,
        total_cost_m=80.0,
        bank_remaining_m=1.0,
    )

    opt_result = OptimizationResult(
        candidates=[cand],
        current_team_value_m=100.0,
        bank_m=1.0,
        free_transfers=1,
    )

    mock_llm_response = {
        "choices": [
            {
                "message": {
                    "content": '{"selected_candidate_index": 0, "captain_override": "Havertz", "vice_captain_override": "Saka", "veto_player_ids": [99], "veto_reason": "Late presser confirmed out", "rationale": "Switched captaincy to Havertz due to late presser."}'
                }
            }
        ]
    }

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.json.return_value = mock_llm_response
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        decision = director.evaluate_and_decide(
            optimization_result=opt_result,
        )

        assert decision.source == "LLM_DIRECTOR"
        assert decision.captain_name == "Havertz"
        assert decision.vice_captain_name == "Saka"
        assert decision.selected_candidate.captain.web_name == "Havertz"
        assert decision.selected_candidate.vice_captain.web_name == "Saka"
        assert decision.veto_player_ids == [99]
        assert decision.veto_reason == "Late presser confirmed out"


def test_news_tracker_firecrawl_search_success():
    tracker = NewsTracker(enable_web_search=True, firecrawl_api_key="fc-mock-test-key", enable_reddit_news=True, reddit_subreddits="r/FantasyPL")

    mock_firecrawl_resp = {
        "success": True,
        "data": {
            "web": [
                {
                    "url": "https://example.com/saka-news",
                    "title": "Saka Training Update",
                    "description": "Bukayo Saka completed full first-team training on Friday and Mikel Arteta confirmed he is ready to start.",
                }
            ]
        },
    }

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_firecrawl_resp
        mock_post.return_value = mock_resp

        snippets = tracker._search_web_snippets("Saka", "Arsenal")

        assert len(snippets) == 2
        assert "Bukayo Saka completed full first-team training" in snippets[0]
        assert "[r/FantasyPL]" in snippets[1]

        # Verify Firecrawl endpoint and headers for both calls
        assert mock_post.call_count == 2
        call1_kwargs = mock_post.call_args_list[0][1]
        call2_kwargs = mock_post.call_args_list[1][1]
        assert call1_kwargs["json"]["query"] == "Saka Arsenal press conference team news injury update"
        assert "site:reddit.com/r/FantasyPL Saka" in call2_kwargs["json"]["query"]
        for call in mock_post.call_args_list:
            assert call[0][0] == "https://api.firecrawl.dev/v2/search"


def test_news_tracker_reddit_disabled():
    tracker = NewsTracker(enable_web_search=True, firecrawl_api_key="fc-mock-test-key", enable_reddit_news=False)

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"success": True, "data": {"web": [{"title": "News", "description": "Fit"}]}}
        mock_post.return_value = mock_resp

        snippets = tracker._search_web_snippets("Saka", "Arsenal")
        assert mock_post.call_count == 1
        assert "[r/" not in snippets[0]


def test_news_tracker_firecrawl_fallback_on_error():
    tracker = NewsTracker(enable_web_search=True, firecrawl_api_key="fc-mock-test-key")

    mock_ddg_html = '<html><body><a class="result__snippet">Arteta stated Saka is fully fit after light knock.</a></body></html>'

    with patch("requests.post") as mock_post, patch("requests.get") as mock_get:
        # Firecrawl post fails with an exception
        mock_post.side_effect = Exception("Firecrawl rate limited")

        # DuckDuckGo fallback succeeds
        mock_ddg_resp = MagicMock()
        mock_ddg_resp.status_code = 200
        mock_ddg_resp.text = mock_ddg_html
        mock_get.return_value = mock_ddg_resp

        snippets = tracker._search_web_snippets("Saka", "Arsenal")

        assert len(snippets) == 1
        assert "Arteta stated Saka is fully fit" in snippets[0]
        mock_post.assert_called_once()
        mock_get.assert_called_once()


def test_news_tracker_backwards_compatibility_for_tavily_key(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    # 1. Backwards compatible keyword arg
    tracker1 = NewsTracker(tavily_api_key="legacy-key-1")
    assert tracker1.firecrawl_api_key == "legacy-key-1"
    assert tracker1.tavily_api_key == "legacy-key-1"

    # 2. Backwards compatible env var
    monkeypatch.setenv("TAVILY_API_KEY", "legacy-env-key")
    tracker2 = NewsTracker()
    assert tracker2.firecrawl_api_key == "legacy-env-key"

    # 3. Firecrawl key takes priority over legacy Tavily key
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-priority-key")
    tracker3 = NewsTracker()
    assert tracker3.firecrawl_api_key == "fc-priority-key"


def test_news_tracker_escalates_to_ruled_out_on_severe_snippets():
    tracker = NewsTracker(enable_web_search=False)
    # Even if official FPL status is 'd' (75% chance), severe snippet escalates to RULED_OUT
    with patch.object(tracker, "_search_web_snippets", return_value=["Manager confirms João Pedro ruled out with sprained knee ligaments"]):
        intel = tracker.build_player_intel(
            player_id=165,
            web_name="João Pedro",
            team_name="Chelsea",
            status="d",
            chance_of_playing_next_round=75,
            official_fpl_news="Unspecified injury - 75% chance of playing",
            fetch_live_web=True,
            is_focal=True,
        )
        assert intel.risk_level == "RULED_OUT"
        assert intel.sentiment_score < 0


def test_ai_director_vetos_doubtful_starter_in_fallback():
    director = AIDirector(api_key="")  # No key -> fallback

    pedro = _create_mock_player(165, "João Pedro", pos="FWD", is_starter=True)
    haaland = _create_mock_player(100, "Haaland", pos="FWD", is_starter=True, is_captain=True)
    bench_p = _create_mock_player(13, "Raya", pos="GKP", is_starter=False)

    cand = CandidateSquad(
        name="Candidate 1",
        transfers_count=0,
        transfers=[],
        starters=[pedro, haaland],
        bench=[bench_p],
        captain=haaland,
        formation="3-5-2",
        gross_xp=15.0,
        hit_cost=0,
        net_xp=15.0,
        total_cost_m=80.0,
        bank_remaining_m=1.0,
    )
    opt_result = OptimizationResult(
        candidates=[cand],
        current_team_value_m=100.0,
        bank_m=1.0,
        free_transfers=1,
    )

    news_intel = {
        165: PlayerNewsIntel(
            player_id=165,
            web_name="João Pedro",
            team_name="Chelsea",
            status="d",
            chance_of_playing_next_round=75,
            official_fpl_news="Unspecified injury - 75% chance of playing",
            risk_level="DOUBT_75",
            sentiment_score=-0.5,
        )
    }

    decision = director.evaluate_and_decide(
        optimization_result=opt_result,
        news_intel=news_intel,
    )

    assert decision.source == "MATHEMATICAL_FALLBACK"
    assert decision.veto_player_ids == [165]
    assert "doubtful/injured starter(s) João Pedro" in decision.veto_reason


def test_ai_director_squad_news_prioritization():
    director = AIDirector(api_key="mock-key")

    pedro = _create_mock_player(165, "João Pedro", pos="FWD", is_starter=True)
    cand = CandidateSquad(
        name="Candidate 1",
        transfers_count=0,
        transfers=[],
        starters=[pedro],
        bench=[],
        captain=pedro,
        formation="3-5-2",
        gross_xp=10.0,
        hit_cost=0,
        net_xp=10.0,
        total_cost_m=80.0,
        bank_remaining_m=1.0,
    )
    opt_result = OptimizationResult(candidates=[cand], current_team_value_m=100.0, bank_m=1.0, free_transfers=1)

    # Put 20 other players ahead of Pedro
    news_intel = {}
    for i in range(1, 25):
        news_intel[i] = PlayerNewsIntel(
            player_id=i, web_name=f"Player_{i}", team_name="Other", status="d", risk_level="DOUBT_50"
        )
    news_intel[165] = PlayerNewsIntel(
        player_id=165, web_name="João Pedro", team_name="Chelsea", status="d", risk_level="DOUBT_75", official_fpl_news="Knee injury"
    )

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": '{"selected_candidate_index": 0, "rationale": "ok"}'}}]
        }
        mock_resp.raise_for_status.return_value = None
        mock_post.return_value = mock_resp

        director.evaluate_and_decide(opt_result, news_intel=news_intel)

        call_payload = mock_post.call_args[1]["json"]
        prompt_content = json_str = call_payload["messages"][1]["content"]
        import json
        parsed = json.loads(prompt_content)
        breaking = parsed["breaking_news_and_injuries"]
        # João Pedro must be the FIRST entry because he is in the candidate squad
        assert "João Pedro" in breaking[0]




def test_news_tracker_ignores_snippets_about_other_players():
    """Severe words in search results about other players must not rule out an available player."""
    tracker = NewsTracker()
    unrelated = [
        "Chelsea goalkeeper Emiliano Martinez is hoping to return after suffering a broken jaw.",
        "[r/FantasyPL] Rate My Team: ... N.Jackson attack. No damn clue who",
    ]
    with patch.object(tracker, "_search_web_snippets", return_value=unrelated):
        intel = tracker.build_player_intel(166, "N.Jackson", "Aston Villa", status="a", is_focal=True)
    assert intel.risk_level == "CLEARED"

    relevant = ["Emery confirms Nicolas Jackson has been ruled out for three weeks."]
    with patch.object(tracker, "_search_web_snippets", return_value=relevant):
        intel = tracker.build_player_intel(166, "N.Jackson", "Aston Villa", status="a", is_focal=True)
    assert intel.risk_level == "RULED_OUT"


def test_unrelated_snippets_cannot_escalate_an_already_flagged_player():
    """GW9 2026-27: Chelsea search results about Lacroix, James and Joao Pedro ruled out Henderson."""
    tracker = NewsTracker()
    gw9 = [
        "19 hours ago \u00b7 Xabi Alonso does not expect Maxence Lacroix to return to action before the international break due to a hamstring issue",
        "1 day ago \u00b7 Chelsea FC captain Reece James is out for three months following a significant knee surgery.",
        "[r/FantasyPL] Xabi Alonso with bad news on Joao Pedro's injury: thigh injury, out a few weeks.",
    ]
    with patch.object(tracker, "_search_web_snippets", return_value=gw9):
        available = tracker.build_player_intel(101, "Henderson", "Chelsea", status="a",
                                               chance_of_playing_next_round=100, is_focal=True)
        doubtful = tracker.build_player_intel(101, "Henderson", "Chelsea", status="d",
                                              chance_of_playing_next_round=75,
                                              official_fpl_news="Illness - 75% chance of playing", is_focal=True)
    assert available.risk_level == "CLEARED" and available.live_search_snippets == []
    assert doubtful.risk_level == "DOUBT_75" and doubtful.live_search_snippets == []


def test_stale_absence_snippet_is_dropped_for_a_player_who_just_played():
    """GW15 2026-27: an old 'without Haaland for an indefinite period' headline reached the alerts
    while FPL had him fully fit after 90 minutes in GW14."""
    tracker = NewsTracker()
    stale = [
        "Manchester City will be without Erling Haaland for an indefinite period and faces a fight to play again",
        "[r/FantasyPL] GW14 deadline thread: I'm captaining Haaland again.",
        "Haaland ruled out with a torn hamstring.",
    ]
    with patch.object(tracker, "_search_web_snippets", return_value=stale):
        played = tracker.build_player_intel(411, "Haaland", "Man City", status="a",
                                            chance_of_playing_next_round=100, is_focal=True,
                                            played_last_gw=True)
        did_not_play = tracker.build_player_intel(411, "Haaland", "Man City", status="a",
                                                  chance_of_playing_next_round=100, is_focal=True)
    assert played.risk_level == "CLEARED"
    assert played.live_search_snippets == ["[r/FantasyPL] GW14 deadline thread: I'm captaining Haaland again."]
    # Without last-gameweek minutes the snippets still count, as before.
    assert did_not_play.risk_level == "RULED_OUT"


def test_absence_snippets_still_count_when_fpl_has_flagged_the_player():
    """A player who played last week but now carries an FPL flag keeps his snippets."""
    tracker = NewsTracker()
    snippets = ["Slot confirms Salah will miss the weekend with a knock."]
    with patch.object(tracker, "_search_web_snippets", return_value=snippets):
        intel = tracker.build_player_intel(328, "M.Salah", "Liverpool", status="d",
                                           chance_of_playing_next_round=75,
                                           official_fpl_news="Knock - 75% chance of playing",
                                           is_focal=True, played_last_gw=True)
    assert intel.risk_level == "RULED_OUT"
    assert intel.live_search_snippets == snippets


def test_extract_focal_players_passes_last_gameweek_minutes():
    tracker = NewsTracker()
    bootstrap = {
        "teams": [{"id": 13, "name": "Man City"}],
        "elements": [{"id": 411, "web_name": "Haaland", "team": 13, "status": "a",
                      "news": "", "chance_of_playing_next_round": 100}],
    }
    with patch.object(tracker, "_search_web_snippets",
                      return_value=["City will be without Haaland for an indefinite period."]):
        intel = tracker.extract_focal_players_from_bootstrap(bootstrap, {411}, played_last_gw={411})
    assert intel[411].risk_level == "CLEARED" and intel[411].live_search_snippets == []


def test_news_alerts_skip_cleared_players_with_only_search_snippets():
    """GW15 2026-27: a junk 'Leicester City's manager, Harvey Barnes' snippet put a 🚨 on a fit Barnes."""
    director = AIDirector(api_key="")
    barnes = _create_mock_player(20, "Barnes", is_captain=True)
    saka = _create_mock_player(10, "Saka", is_vc=True)
    cand = CandidateSquad(
        name="Candidate 1", transfers_count=0, transfers=[], starters=[barnes, saka], bench=[],
        captain=barnes, vice_captain=saka, formation="3-5-2", gross_xp=15.0, hit_cost=0,
        net_xp=15.0, total_cost_m=80.0, bank_remaining_m=1.0,
    )
    news_intel = {
        20: PlayerNewsIntel(player_id=20, web_name="Barnes", team_name="Newcastle", risk_level="CLEARED",
                            live_search_snippets=["Leicester City's manager, Harvey Barnes, at a press conference"]),
        10: PlayerNewsIntel(player_id=10, web_name="Saka", team_name="Arsenal", status="d",
                            chance_of_playing_next_round=75, official_fpl_news="Muscle fatigue",
                            risk_level="DOUBT_75"),
    }
    alerts = director._extract_candidate_news_alerts(cand, news_intel)
    assert len(alerts) == 1 and alerts[0].startswith("Saka (Arsenal) - Risk: DOUBT_75")


GW15_VAN_HECKE = [
    "# Roberto De Zerbi issues double Spurs injury update as stars miss Hull clash Jan Paul van Hecke "
    "and Sandro Tonali both miss out on the matchday squad for trip to Humberside",
    "[r/FantasyPL] [BBC] De Zerbi: Van Hecke out with illness, Tonali misses after feeling pain.",
]


def _van_hecke(tracker, snippets, played_last_gw, hours_since_fpl=39):
    import datetime
    added = (datetime.datetime.now(datetime.timezone.utc)
             - datetime.timedelta(hours=hours_since_fpl)).isoformat()
    with patch.object(tracker, "_search_web_snippets", return_value=snippets):
        return tracker.build_player_intel(112, "Van Hecke", "Spurs", status="d",
                                          chance_of_playing_next_round=75,
                                          official_fpl_news="Illness - 75% chance of playing",
                                          news_added=added, is_focal=True,
                                          played_last_gw=played_last_gw)


def test_reports_of_the_missed_gameweek_cannot_overrule_fpls_later_figure():
    """GW16 2026-27: Van Hecke missed GW15 ill and FPL then rated him 75%, but reports of
    the GW15 absence ruled him out and the Director vetoed him as 'ruled out'."""
    intel = _van_hecke(NewsTracker(), GW15_VAN_HECKE, played_last_gw=False)
    assert intel.risk_level == "DOUBT_75"
    assert intel.live_search_snippets == []


def test_a_report_dated_after_fpls_update_still_rules_him_out():
    fresh = ["5 hours ago · De Zerbi confirms Van Hecke is ruled out of Saturday's game."]
    intel = _van_hecke(NewsTracker(), GW15_VAN_HECKE + fresh, played_last_gw=False)
    assert intel.risk_level == "RULED_OUT"
    assert intel.live_search_snippets == fresh
    # Older than FPL's update: it is the same old news.
    stale = ["3 days ago · De Zerbi confirms Van Hecke is ruled out."]
    assert _van_hecke(NewsTracker(), stale, played_last_gw=False).risk_level == "DOUBT_75"


def test_absence_reports_still_count_when_last_gameweek_minutes_are_unknown():
    assert _van_hecke(NewsTracker(), GW15_VAN_HECKE, played_last_gw=None).risk_level == "RULED_OUT"


def test_extract_focal_players_treats_missing_minutes_as_unknown():
    tracker = NewsTracker()
    bootstrap = {
        "teams": [{"id": 18, "name": "Spurs"}],
        "elements": [{"id": 112, "web_name": "Van Hecke", "team": 18, "status": "d",
                      "news": "Illness - 75% chance of playing", "chance_of_playing_next_round": 75}],
    }
    with patch.object(tracker, "_search_web_snippets", return_value=GW15_VAN_HECKE):
        unknown = tracker.extract_focal_players_from_bootstrap(bootstrap, {112}, played_last_gw=None)
        missed = tracker.extract_focal_players_from_bootstrap(bootstrap, {112}, played_last_gw=set())
    assert unknown[112].risk_level == "RULED_OUT"
    assert missed[112].risk_level == "DOUBT_75"


@pytest.mark.parametrize("snippet, hours", [
    ("19 hours ago · Xabi Alonso does not expect Lacroix back", 19),
    ("1 day ago · Chelsea captain Reece James is out", 24),
    ("an hour ago - Slot press conference", 1),
    ("30 minutes ago: team news", 0.5),
    ("2 weeks ago · surgery", 336),
    ("Van Hecke out with illness", None),
    ("He was out 3 days ago", None),
])
def test_snippet_age_reads_a_leading_age_only(snippet, hours):
    from src.tracker.news_tracker import snippet_age_hours
    assert snippet_age_hours(snippet) == hours
