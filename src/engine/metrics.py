"""Expected Points (xP), form, and Fixture Difficulty Rating (FDR) metrics calculation."""

import logging
import math
import os
from typing import Any, Dict, List, Optional
import pandas as pd

logger = logging.getLogger(__name__)

# Position mapping and Moneyball positional baselines
POSITION_MAP = {
    1: "GKP",
    2: "DEF",
    3: "MID",
    4: "FWD"
}

POSITION_FLOOR_COST = {
    "GKP": 4.0,
    "DEF": 4.0,
    "MID": 4.5,
    "FWD": 4.5,
}

POSITION_FLOOR_XP = {
    "GKP": 3.0,
    "DEF": 2.8,
    "MID": 2.0,
    "FWD": 1.5,
}


def verified_fixture_schedule(fixtures, team_ids, gameweek):
    """A full FPL schedule has one home fixture per ordered pair of clubs."""
    if not isinstance(fixtures, list) or len(team_ids) < 2:
        return False
    expected_pairs = {(home, away) for home in team_ids for away in team_ids if home != away}
    if len(fixtures) != len(expected_pairs):
        return False
    if not all(isinstance(f, dict) and type(f.get("team_h")) is int and type(f.get("team_a")) is int
               and (f.get("event") is None or type(f["event"]) is int) for f in fixtures):
        return False
    pairs = {(f["team_h"], f["team_a"]) for f in fixtures}
    return pairs == expected_pairs and any(f.get("event") == gameweek for f in fixtures)


def calculate_team_fdr_next_n_fixtures(
    fixtures: List[Dict[str, Any]],
    current_event: int,
    n_gameweeks: int = 3
) -> Dict[int, Dict[str, float]]:
    """
    Calculate average FDR and next fixture home/away status for each team over the next N gameweeks.
    Returns: {team_id: {"avg_fdr": float, "next_is_home": bool, "next_fdr": float}}
    """
    team_fdr: Dict[int, List[float]] = {team_id: [] for team_id in range(1, 21)}
    team_next_home: Dict[int, bool] = {}
    team_next_fdr: Dict[int, float] = {}

    target_events = set(range(current_event, current_event + n_gameweeks))

    for fix in fixtures:
        event = fix.get("event")
        if event in target_events and not fix.get("finished", False):
            team_h = fix.get("team_h")
            team_a = fix.get("team_a")
            diff_h = _number(fix.get("team_h_difficulty"), 3)
            diff_a = _number(fix.get("team_a_difficulty"), 3)

            if team_h in team_fdr:
                team_fdr[team_h].append(diff_h)
                if event == current_event and team_h not in team_next_home:
                    team_next_home[team_h] = True
                    team_next_fdr[team_h] = diff_h

            if team_a in team_fdr:
                team_fdr[team_a].append(diff_a)
                if event == current_event and team_a not in team_next_home:
                    team_next_home[team_a] = False
                    team_next_fdr[team_a] = diff_a

    result: Dict[int, Dict[str, float]] = {}
    for team_id in range(1, 21):
        diffs = team_fdr.get(team_id, [])
        avg_fdr = sum(diffs) / len(diffs) if diffs else 3.0
        result[team_id] = {
            "avg_fdr": round(avg_fdr, 2),
            "next_is_home": team_next_home.get(team_id, False),
            "next_fdr": team_next_fdr.get(team_id, avg_fdr),
        }

    return result


BLEND_LEARNED_WEIGHT = 0.5


def blend_forecast(learned_xp: float, model_xp: float) -> float:
    """Learned model and points model, half each.

    A 2024-27 backtest over six 10-week periods (with FPL-Core-Insights availability
    history) gave RMSE 1.929 vs 1.981 for the points model alone and top-5 points 5.80
    vs 5.68, an equal top 20 (4.90), but a weaker best player per position (5.47 vs
    5.55). The live selector decides whether it is used.
    """
    return round(BLEND_LEARNED_WEIGHT * learned_xp + (1 - BLEND_LEARNED_WEIGHT) * model_xp, 2)


def _number(value, default=0.0):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def _availability(status, chance):
    if status in ("i", "s", "u", "n"):
        return 0.0
    default = {"a": 1.0, "d": 0.5}.get(status, 0.75)
    return min(1.0, max(0.0, _number(chance, default * 100) / 100))


def _expected_minutes(element, recent, completed_matches, availability):
    # Prefer recent match logs. Season minutes per club fixture give a fallback for
    # regular first-team players when an archive isn't available.
    if recent.get("recent_matches_count", 0) >= 2:
        key = "rolling_minutes_avg" if availability == 1 else "rolling_minutes_when_playing"
        if recent.get(key) is not None:
            return min(90.0, max(0.0, _number(recent[key])))
    if completed_matches >= 3 and element.get("minutes") is not None:
        # Shrink sparse or mid-season arrival samples towards a 60-minute prior.
        total = max(0.0, _number(element["minutes"]))
        return min(90.0, (total + 2 * 60) / (completed_matches + 2))
    return None


def calculate_player_metrics(
    bootstrap_data: Dict[str, Any],
    fixtures: Optional[List[Dict[str, Any]]] = None,
    current_event: Optional[int] = None,
    fplreview_df: Optional[pd.DataFrame] = None,
    fplreview_xp_map: Optional[Dict[int, Any]] = None,
    vaastav_stats: Optional[Dict[int, Dict[str, Any]]] = None,
    odds_data: Optional[Dict[int, Dict[str, Any]]] = None,
    *, schedule_complete: bool = False,
    model_forecasts: Optional[Dict[int, Dict[int, float]]] = None,
    learned_forecasts: Optional[Dict[int, float]] = None,
    next_gw_source: Optional[str] = None,
    review_forecasts: Optional[Dict[int, Dict[int, float]]] = None,
    hybrid_forecasts: Optional[Dict[int, Dict[int, float]]] = None,
) -> pd.DataFrame:
    """
    Process raw FPL bootstrap data, fixtures, optional external FPL Review projections,
    vaastav/Fantasy-Premier-League match logs, and bookmaker implied odds into an enriched DataFrame.

    ``model_forecasts`` (from ``src.engine.points_model``) are full-availability expected
    points per player per gameweek. When present they replace the form/PPG heuristic,
    and with ``FORECAST_NEXT_GW_SOURCE=model`` they also replace FPL's ep_next.
    ``learned_forecasts`` (from ``src.learning``) are next-gameweek points from the
    champion model; they replace ep_next with ``next_gw_source="learned"``, and
    ``"blend"`` uses the mean of the learned and points model forecasts.
    ``review_forecasts`` are FPL Review's projections per player per gameweek
    (``src.engine.fplreview``); with ``"fplreview"`` they are used for every
    gameweek they cover, not just the next. ``"review_blend"`` is the mean of FPL
    Review and the points model; ``hybrid_forecasts`` (source ``"hybrid"``) are the
    points model's scoring rates with FPL Review's expected minutes.
    ``next_gw_source`` defaults to ``FORECAST_NEXT_GW_SOURCE``; the pipeline resolves
    ``auto`` from the replay report (``src.replay.choose_next_gw_source``).
    """
    next_gw_source = (next_gw_source or os.getenv("FORECAST_NEXT_GW_SOURCE", "ep_next")).strip().lower()
    from src.data_fetcher import map_fplreview_to_elements
    from src.price_tracker import calculate_price_change_targets
    from src.odds_tracker import BookmakerOddsFetcher

    elements = bootstrap_data.get("elements", [])
    teams_raw = bootstrap_data.get("teams", [])
    events_raw = bootstrap_data.get("events", [])

    # Calculate price change prediction targets across player pool
    price_targets = calculate_price_change_targets(bootstrap_data)

    # Identify current/next active gameweek event
    if current_event is None:
        for ev in events_raw:
            if ev.get("is_next") or ev.get("is_current"):
                current_event = ev.get("id")
                break
        if current_event is None:
            current_event = 1

    # Team mapping
    team_names = {t["id"]: t["name"] for t in teams_raw}
    team_short = {t["id"]: t["short_name"] for t in teams_raw}

    # Keep individual fixtures for scoring, including multiple fixtures in one gameweek.
    fdr_lookup = calculate_team_fdr_next_n_fixtures(fixtures or [], current_event)
    horizon = max(1, int(os.getenv("HORIZON_LENGTH", "3")))
    decay = float(os.getenv("DECAY_FACTOR", "0.85"))
    weights = [round(decay ** offset, 4) for offset in range(horizon)]
    by_team_event = {}
    completed_matches = {}
    seen = set()
    for fixture in fixtures or []:
        event = fixture.get("event")
        home, away = fixture.get("team_h"), fixture.get("team_a")
        identity = fixture.get("id") or (event, home, away)
        if type(event) is not int or not home or not away or identity in seen:
            continue
        seen.add(identity)
        for team, opponent, is_home in ((home, away, True), (away, home, False)):
            if fixture.get("finished") and event < current_event:
                completed_matches[team] = completed_matches.get(team, 0) + 1
            elif current_event <= event < current_event + horizon and not fixture.get("finished"):
                difficulty = _number(fixture.get("team_h_difficulty" if is_home else "team_a_difficulty"), 3)
                by_team_event.setdefault((team, event), []).append((difficulty, is_home, opponent))

    # Resolve FPL Review mapped projections
    fplreview_map: Dict[int, Any] = {}
    if fplreview_xp_map is not None:
        fplreview_map = fplreview_xp_map
    elif fplreview_df is not None and not fplreview_df.empty:
        fplreview_map = map_fplreview_to_elements(fplreview_df, bootstrap_data, current_event=current_event)

    # Resolve Bookmaker Implied Market Odds Profiles
    if odds_data is None:
        odds_fetcher = BookmakerOddsFetcher()
        odds_data = odds_fetcher.compute_player_odds_profiles(
            bootstrap_data=bootstrap_data,
            fixtures=fixtures,
            current_event=current_event,
            vaastav_stats=vaastav_stats,
        )

    records = []
    for el in elements:
        player_id = el["id"]
        web_name = el.get("web_name", "Unknown")
        element_type = el.get("element_type", 1)
        position = POSITION_MAP.get(element_type, "MID")
        team_id = el.get("team", 1)
        team_name = team_names.get(team_id, "Unknown")
        team_code = team_short.get(team_id, "UNK")
        now_cost = el.get("now_cost", 50)  # in tenths of millions (e.g. 100 = 10.0m)
        cost_m = now_cost / 10.0

        form = _number(el.get("form"))
        ppg = _number(el.get("points_per_game"))

        # Official FPL ep_next
        try:
            ep_next_raw = el.get("ep_next")
            ep_next_val = float(ep_next_raw) if ep_next_raw is not None else None
        except (ValueError, TypeError):
            ep_next_val = None

        total_points = el.get("total_points", 0)
        selected_by_percent = float(el.get("selected_by_percent", 0.0) or 0.0)
        status = el.get("status", "a")
        chance_next = el.get("chance_of_playing_next_round")

        availability = _availability(status, chance_next)
        team_fdr_info = fdr_lookup.get(team_id, {})
        avg_fdr = team_fdr_info.get("avg_fdr", 3.0)
        next_fdr = team_fdr_info.get("next_fdr", 3.0)
        current_fixtures = by_team_event.get((team_id, current_event), [])
        expected_minutes = _expected_minutes(el, (vaastav_stats or {}).get(player_id, {}),
                                             completed_matches.get(team_id, 0), availability)

        # Vaastav underlying statistics & Moneyball metrics
        v_data = (vaastav_stats or {}).get(player_id, {})
        rolling_xgi_90 = float(v_data.get("rolling_xgi_90", 0.0) or 0.0)
        rolling_xgc_90 = float(v_data.get("rolling_xgc_90", 0.0) or 0.0)
        rolling_minutes_avg = _number(v_data.get("rolling_minutes_avg"), 90.0)
        starts_ratio = _number(v_data.get("starts_ratio"), 1.0)
        recent_matches_count = int(v_data.get("recent_matches_count", 0) or 0)
        xgi_delta = float(v_data.get("xgi_delta", 0.0) or 0.0)
        xgc_delta = float(v_data.get("xgc_delta", 0.0) or 0.0)
        rolling_bps_avg = float(v_data.get("rolling_bps_avg", 0.0) or 0.0)
        def_contrib_90 = float(v_data.get("def_contrib_90", 0.0) or 0.0)

        # Minutes reliability assessment
        if recent_matches_count >= 2:
            if starts_ratio < 0.50 or rolling_minutes_avg < 45:
                minutes_reliability = "LOW"
            elif starts_ratio < 0.75 or rolling_minutes_avg < 65:
                minutes_reliability = "MEDIUM"
            else:
                minutes_reliability = "HIGH"
        else:
            minutes_reliability = "HIGH"

        # Set-Piece & Penalty Hierarchy Extraction
        penalties_order = el.get("penalties_order")
        direct_fk_order = el.get("direct_freekicks_order")
        corners_order = el.get("corners_and_indirect_freekicks_order")

        is_pen_taker = bool(penalties_order == 1)
        is_corner_taker = bool(corners_order in [1, 2])
        is_fk_taker = bool(direct_fk_order in [1, 2])

        if is_pen_taker and (is_corner_taker or is_fk_taker):
            set_piece_role = "PENALTIES + CORNERS/FK"
        elif is_pen_taker:
            set_piece_role = "PENALTIES"
        elif is_corner_taker and is_fk_taker:
            set_piece_role = "CORNERS + DIRECT_FK"
        elif is_corner_taker:
            set_piece_role = "CORNERS"
        elif is_fk_taker:
            set_piece_role = "DIRECT_FK"
        else:
            set_piece_role = None

        # Price Change Predictor Target
        p_target_info = price_targets.get(player_id, {})
        price_target_pct = float(p_target_info.get("target_pct", 0.0) or 0.0)
        imminent_price_change = p_target_info.get("status", "STABLE")

        # Baseline expected points: 60% Form + 40% Season PPG
        # If underlying stats are available and valid, blend in expected underlying production
        if form > 0 and ppg > 0:
            base_xp = 0.60 * form + 0.40 * ppg
        elif form > 0:
            base_xp = form
        elif ppg > 0:
            base_xp = ppg
        else:
            # Fallback baseline by position
            pos_fallback = {"GKP": 2.5, "DEF": 2.5, "MID": 3.0, "FWD": 3.0}
            base_xp = pos_fallback.get(position, 2.5)

        # Baseline set-piece bonus for primary takers when relying on fallback
        if is_pen_taker:
            base_xp += 0.5
        if is_corner_taker:
            base_xp += 0.3

        # Published xP is already a gameweek total. Apply the minutes model to the
        # heuristic, and use it as a ceiling when availability or minutes are low.
        minutes_factor = expected_minutes / 90.0 if expected_minutes is not None else 1.0
        entry = fplreview_map.get(player_id, {})
        external_by_event = entry.get("xp_by_gameweek", {}) if isinstance(entry, dict) else {}
        fplreview_val = entry.get("fplreview_xp") if isinstance(entry, dict) else entry
        source_tag = entry.get("source", "fpl_core_insights") if isinstance(entry, dict) else "fplreview"

        forecasts = {}
        xp_source = "fpl_heuristic"
        model_by_event = (model_forecasts or {}).get(player_id)
        learned_xp = _number((learned_forecasts or {}).get(player_id), None)
        review_by_event = (review_forecasts or {}).get(player_id)
        review_xp = review_by_event.get(current_event) if review_by_event else None
        hybrid_by_event = (hybrid_forecasts or {}).get(player_id)
        hybrid_xp = hybrid_by_event.get(current_event) if hybrid_by_event else None
        review_blend_xp = None
        model_xp = None
        for offset in range(horizon):
            event = current_event + offset
            matches = by_team_event.get((team_id, event), [])
            if schedule_complete and not matches:
                forecasts[event] = 0.0
                if offset == 0:
                    xp_source = "blank_gameweek"
                    model_xp = 0.0 if model_by_event is not None else None
                continue
            # A next-round flag is not a prognosis for the full horizon.
            chance = 0.0 if status in ("u", "n") else min(1.0, availability + 0.25 * offset)
            fixture_weight = sum(max(0.6, 1 + (3 - difficulty) * 0.08) * (1.05 if home else 1)
                                 for difficulty, home, _ in matches) if matches else 1.0
            if model_by_event is not None:
                heuristic = _number(model_by_event.get(event)) * chance
                fallback_source = "points_model"
                if offset == 0:
                    model_xp = round(heuristic, 2)
            else:
                heuristic = base_xp * minutes_factor * chance * fixture_weight
                fallback_source = "fpl_heuristic"
            published = external_by_event.get(event)
            source = source_tag
            if offset == 0 and next_gw_source == "learned" and learned_xp is not None:
                published, source = learned_xp, "learned_model"
            if offset == 0 and next_gw_source == "blend" and learned_xp is not None and model_xp is not None:
                published, source = blend_forecast(learned_xp, model_xp), "blend_model"
            if next_gw_source == "fplreview" and review_by_event and event in review_by_event:
                published, source = review_by_event[event], "fplreview"
            review_blend = (blend_forecast(review_by_event[event], heuristic)
                            if review_by_event and event in review_by_event and model_by_event is not None else None)
            if offset == 0:
                review_blend_xp = review_blend
            if next_gw_source == "review_blend" and review_blend is not None:
                published, source = review_blend, "review_blend"
            if next_gw_source == "hybrid" and hybrid_by_event and event in hybrid_by_event:
                published, source = hybrid_by_event[event], "hybrid"
            prefer_model = model_by_event is not None and next_gw_source == "model"
            if offset == 0 and published is None and not prefer_model:
                published = fplreview_val
                if published is None and ep_next_val is not None and math.isfinite(ep_next_val) and ep_next_val > 0:
                    published, source = ep_next_val, "fpl_ep_next"
            forecast = _number(published, heuristic)
            if published is None:
                source = fallback_source
            elif chance < 1.0 or (expected_minutes is not None and expected_minutes < 60):
                forecast = min(forecast, heuristic)
            forecasts[event] = round(max(0.0, forecast), 2)
            if offset == 0:
                xp_source = source
        xp = forecasts[current_event]
        xp_3gw = round(sum(forecasts[current_event + i] * weight for i, weight in enumerate(weights)), 2)

        # Market Implied Probabilities
        o_info = (odds_data or {}).get(player_id, {})
        implied_cs_pct = _number(o_info.get("implied_cs_pct"))
        implied_goal_pct = _number(o_info.get("implied_goal_pct"))
        odds_xp_val = _number(o_info.get("odds_xp"))

        try:
            transfers_in_event = int(el.get("transfers_in_event", 0) or 0)
            transfers_out_event = int(el.get("transfers_out_event", 0) or 0)
            # Normalise to a -1..+1 momentum score; capped at ±100k transfers
            net_transfers = transfers_in_event - transfers_out_event
            price_momentum = round(max(-1.0, min(1.0, net_transfers / 100_000.0)), 3)
        except (ValueError, TypeError):
            price_momentum = 0.0

        # --- Moneyball VORP & Valuation Metrics ---
        pos_floor_cost = POSITION_FLOOR_COST.get(position, 4.5)
        pos_floor_xp = POSITION_FLOOR_XP.get(position, 2.0)
        marginal_cost = max(0.1, round(cost_m - pos_floor_cost, 2))
        vorp = max(0.0, round(xp - pos_floor_xp, 2))
        vorp_per_m = round(vorp / marginal_cost, 2)

        # Moneyball Tag Categorization
        if cost_m >= 9.5 and xp >= 5.5:
            moneyball_tag = "ELITE_ANCHOR"
        elif xgi_delta <= -1.20 and form >= 5.0:
            moneyball_tag = "OVERVALUED_HAULER"
        elif xgi_delta >= 0.60 and cost_m <= 8.5 and minutes_reliability != "LOW":
            moneyball_tag = "UNDERVALUED_REGRESSION"
        elif vorp_per_m >= 1.50 and cost_m <= 6.5 and minutes_reliability != "LOW" and xgi_delta > -0.80:
            moneyball_tag = "HIGH_EFFICIENCY_ENABLER"
        else:
            moneyball_tag = "NEUTRAL"

        # Composite Moneyball valuation score
        moneyball_score = round(
            (vorp_per_m * 1.5)
            + (xgi_delta * 0.8)
            + (rolling_xgi_90 * 2.0)
            + (1.0 if price_momentum > 0.25 or imminent_price_change == "RISE_IMMINENT" else 0.0)
            + (0.5 if moneyball_tag == "UNDERVALUED_REGRESSION" else 0.0)
            + (0.4 if is_pen_taker else 0.0)
            + (0.5 if implied_goal_pct >= 40.0 or (implied_cs_pct >= 40.0 and position in ["GKP", "DEF"]) else 0.0),
            2,
        )

        opp_list = list(dict.fromkeys(opponent for _, _, opponent in current_fixtures))
        primary_opp = opp_list[0] if opp_list else None

        records.append({
            "id": player_id,
            "web_name": web_name,
            "element_type": element_type,
            "position": position,
            "team_id": team_id,
            "team_name": team_name,
            "team_code": team_code,
            "opponent_team_id": primary_opp,
            "opponent_team_ids": opp_list,
            "now_cost": now_cost,
            "cost_m": cost_m,
            "form": form,
            "points_per_game": ppg,
            "total_points": total_points,
            "selected_by_percent": selected_by_percent,
            "status": status,
            "chance_of_playing_next_round": chance_next,
            "availability": availability,
            "fixtures_in_gw": len(current_fixtures) if schedule_complete or current_fixtures else 1,
            "expected_minutes_per_fixture": (
                round(expected_minutes * availability, 1) if expected_minutes is not None else None
            ),
            "xp_by_gameweek": forecasts,
            "xp_availability_adjusted": True,
            "ep_next": ep_next_val,
            "fdr_next": next_fdr,
            "fdr_avg_3gw": avg_fdr,
            "fplreview_xp": fplreview_val,
            "xp": xp,
            "xp_3gw": xp_3gw,
            "xp_source": xp_source,
            "model_xp": model_xp,
            "learned_xp": round(learned_xp, 2) if learned_xp is not None else None,
            "blend_xp": (blend_forecast(learned_xp, model_xp)
                         if learned_xp is not None and model_xp is not None else None),
            "review_xp": round(review_xp, 2) if review_xp is not None else None,
            "review_blend_xp": review_blend_xp,
            "hybrid_xp": round(hybrid_xp, 2) if hybrid_xp is not None else None,
            "price_momentum": price_momentum,
            "rolling_xgi_90": rolling_xgi_90,
            "rolling_xgc_90": rolling_xgc_90,
            "rolling_minutes_avg": rolling_minutes_avg,
            "starts_ratio": starts_ratio,
            "minutes_reliability": minutes_reliability,
            "xgi_delta": xgi_delta,
            "xgc_delta": xgc_delta,
            "rolling_bps_avg": rolling_bps_avg,
            "def_contrib_90": def_contrib_90,
            "vorp": vorp,
            "vorp_per_m": vorp_per_m,
            "moneyball_tag": moneyball_tag,
            "moneyball_score": moneyball_score,
            "penalties_order": penalties_order,
            "direct_freekicks_order": direct_fk_order,
            "corners_order": corners_order,
            "set_piece_role": set_piece_role,
            "is_penalty_taker": is_pen_taker,
            "is_set_piece_taker": bool(is_pen_taker or is_corner_taker or is_fk_taker),
            "price_target_pct": price_target_pct,
            "imminent_price_change": imminent_price_change,
            "implied_cs_pct": implied_cs_pct,
            "implied_goal_pct": implied_goal_pct,
            "odds_xp": odds_xp_val,
        })

    df = pd.DataFrame(records)
    return df
