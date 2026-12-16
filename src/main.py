"""Main CLI Orchestrator and Background Daemon for Autonomous FPL Engine."""

import argparse
import datetime
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.agent.director import AIDirector, DecisionOutput, describe_news, director_mode, limit_to_vetoes
from src.engine import sampling
from src.engine.horizon import add_horizon_candidate
from src.api.auth import FPLAuth
from src.api.client import FPLClient
from src.state import atomic_write_json
from src.replay import REVIEW_SOURCES, capture_snapshot, read_next_gw_source, refresh_report
from src.execution import build_plan, execute_plan, execution_path, planning_snapshot
from src.chips import CHIP_NAMES, available_chips
from src.data_fetcher import (
    FPLCoreInsightsFetcher, VaastavDataFetcher, forecast_season,
)
from src.engine.metrics import calculate_player_metrics, verified_fixture_schedule
from src.engine.optimizer import FPLOptimizer, OptimizationResult
from src.engine.rivalry import choose_target
from src.engine.strategy import RollingPlanner
from src.notifier.telegram import TelegramNotifier
from src.tracker.league_scanner import LeagueAnalysis, LeagueScanner
from src.tracker.news_tracker import NewsTracker

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("fpl-orchestrator")


def load_environment():
    """Load environment variables from .env file."""
    load_dotenv(override=False)


load_environment()


def get_active_gameweek(events: List[Dict[str, Any]]) -> tuple[int, str, bool]:
    """Identify the next actionable gameweek and its deadline."""
    now_utc = datetime.datetime.now(datetime.timezone.utc)

    # 1. Look for event marked is_next (the upcoming editable gameweek)
    for ev in events:
        if ev.get("is_next"):
            return ev.get("id", 1), ev.get("deadline_time", ""), True

    # 2. Check if is_current is still before its deadline
    for ev in events:
        if ev.get("is_current") and not ev.get("finished"):
            deadline_str = ev.get("deadline_time", "")
            if deadline_str:
                try:
                    deadline_dt = datetime.datetime.fromisoformat(deadline_str.replace("Z", "+00:00"))
                    if deadline_dt > now_utc:
                        return ev.get("id", 1), deadline_str, False
                except Exception:
                    pass

    # 3. Fallback to first unfinished event with a future deadline
    for ev in events:
        if not ev.get("finished", False):
            return ev.get("id", 1), ev.get("deadline_time", ""), True

    return 1, "", True


def get_latest_live_gameweek(events: List[Dict[str, Any]]) -> Optional[int]:
    """
    Identify the most recent gameweek whose deadline has passed (picks are publicly available).
    Returns None if no gameweek deadline has passed yet in the season (pre-season).
    """
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    latest_gw: Optional[int] = None

    for ev in events:
        deadline_str = ev.get("deadline_time", "")
        if deadline_str:
            try:
                deadline_dt = datetime.datetime.fromisoformat(deadline_str.replace("Z", "+00:00"))
                if deadline_dt <= now_utc:
                    latest_gw = ev.get("id")
            except Exception:
                pass

    if latest_gw is None:
        for ev in events:
            if ev.get("is_previous") or (ev.get("is_current") and ev.get("finished")):
                latest_gw = ev.get("id")

    return latest_gw


def _build_competitive_context(
    entry_history: Dict[str, Any],
    rivals: Optional[List[Dict[str, Any]]] = None,
    my_entry_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Derive DEFEND / NEUTRAL / CHASE risk mode from entry history and league standings.
    Returns a dict ready to inject into the LLM prompt.
    """
    current_season = entry_history.get("current", [])
    if not current_season:
        return {}

    # Most recent GW entry is last in the list
    latest = current_season[-1]
    my_total_points = latest.get("total_points", 0)
    overall_rank = latest.get("overall_rank")
    rank_in_mini_league: Optional[int] = None
    points_behind_leader: Optional[int] = None
    points_ahead_last: Optional[int] = None

    if rivals:
        sorted_rivals = sorted(rivals, key=lambda r: -r.get("total", 0))
        leader_points = sorted_rivals[0].get("total", 0) if sorted_rivals else my_total_points

        # 1. Direct match by entry ID if present in standings
        my_rival_match = next((r for r in sorted_rivals if my_entry_id and r.get("entry") == my_entry_id), None)
        if my_rival_match:
            rank_in_mini_league = my_rival_match.get("rank")
            my_league_points = my_rival_match.get("total", my_total_points)
            points_behind_leader = max(0, leader_points - my_league_points)
            curr_rank = my_rival_match.get("rank", 1)
            next_below = next((r for r in sorted_rivals if r.get("rank", 0) > curr_rank), None)
            points_ahead_last = (my_league_points - next_below.get("total", 0)) if next_below else 0
        else:
            # 2. Derive relative rank by points comparison
            matched = False
            for idx, r in enumerate(sorted_rivals):
                if r.get("total", 0) <= my_total_points:
                    rank_in_mini_league = idx + 1
                    matched = True
                    if idx + 1 < len(sorted_rivals):
                        points_ahead_last = my_total_points - sorted_rivals[idx + 1].get("total", 0)
                    else:
                        points_ahead_last = 0
                    break
            if not matched:
                rank_in_mini_league = len(sorted_rivals) + 1
                points_ahead_last = 0
            points_behind_leader = max(0, leader_points - my_total_points)

    # Determine risk mode
    gws_remaining = max(1, 38 - len(current_season))
    if points_behind_leader is not None:
        if points_behind_leader <= 5:
            risk_mode = "DEFEND"
        elif points_behind_leader >= 35 or (points_behind_leader >= 20 and gws_remaining <= 15) or (points_behind_leader >= 10 and gws_remaining <= 6):
            risk_mode = "CHASE"
        else:
            risk_mode = "NEUTRAL"
    else:
        risk_mode = "NEUTRAL"

    return {
        "overall_rank": overall_rank,
        "my_total_points": my_total_points,
        "rank_in_mini_league": rank_in_mini_league,
        "points_behind_leader": points_behind_leader,
        "points_ahead_next_rival_below": points_ahead_last,
        "gameweeks_remaining": gws_remaining,
        "risk_mode": risk_mode,
        "risk_mode_note": {
            "DEFEND": "Within 5 pts of league leader — protect rank, avoid hits and differentials.",
            "CHASE": "Significant deficit to leader — be aggressive, take calculated hits, play high-EV differentials.",
            "NEUTRAL": "Mid-table — balance risk vs reward, take free hits, avoid unnecessary -4s.",
        }.get(risk_mode, ""),
    }


def _remaining_chips(
    chips_played: List[Dict[str, Any]],
    chip_windows: Optional[List[Dict[str, Any]]],
    current_gw: int,
) -> List[str]:
    """Chips not yet played whose window has not closed, as "wildcard (GW20-38)".

    FPL gives each half of the season its own set of chips and names both wildcards
    "wildcard", so a chip counts as played only if it was played inside its window.
    Without FPL's windows, falls back to chip names never played.
    """
    if not chip_windows:
        return sorted(CHIP_NAMES - {c.get("name") for c in chips_played})
    remaining = []
    for window in sorted(chip_windows, key=lambda w: (w.get("start_event", 1), w.get("name", ""))):
        name, start, stop = window.get("name"), window.get("start_event", 1), window.get("stop_event", 38)
        if name not in CHIP_NAMES or stop < current_gw:
            continue
        if not any(c.get("name") == name and start <= (c.get("event") or 0) <= stop for c in chips_played):
            remaining.append(f"{name} (GW{start}-{stop})")
    return remaining


def _build_chip_season_plan(
    entry_history: Dict[str, Any],
    events: List[Dict[str, Any]],
    current_gw: int,
    chip_windows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Build a season-long chip plan from available chips and upcoming DGW/BGW events.
    Returned as a dict injected into the director prompt. ``chip_windows`` is FPL's
    bootstrap ``chips`` list (each chip's start and stop gameweek).
    """
    chips_raw = entry_history.get("chips", [])
    used_chip_names = {c.get("name") for c in chips_raw}
    chips_remaining = _remaining_chips(chips_raw, chip_windows, current_gw)
    remaining_names = {label.split(" ")[0] for label in chips_remaining}

    # Detect DGW/BGW from events (events with more/fewer fixtures than usual)
    upcoming_dgw: List[int] = []
    upcoming_bgw: List[int] = []
    for ev in events:
        ev_id = ev.get("id", 0)
        if ev_id <= current_gw:
            continue
        # chip_plays is available in some FPL seasons as a heuristic; use average as proxy
        # FPL API marks BGW events with very low average_entry_score sometimes, but the most
        # reliable approach is checking the event fixture count from the fixtures endpoint.
        # Here we use the 'most_selected' field absence as a BGW hint (unavailable in BGWs)
        chip_plays = ev.get("chip_plays", [])
        if not chip_plays and ev.get("id"):
            upcoming_bgw.append(ev_id)

    # Build plain-English guidance for each chip still available
    recommendations: Dict[str, str] = {}
    if "wildcard" in remaining_names:
        recommendations["Wildcard"] = (
            "Best played before a DGW to maximise double-fixture players. "
            "Can also rescue a badly-structured squad mid-season."
        )
    if "freehit" in remaining_names:
        recommendations["Free Hit"] = (
            "Optimal for a BGW with many blanking key assets — temp full squad rebuild, reverts next GW."
        )
    if "bboost" in remaining_names:
        recommendations["Bench Boost"] = (
            "Save for a high-fixture DGW where your bench has strong double-gameweek coverage."
        )
    if "3xc" in remaining_names:
        recommendations["Triple Captain"] = (
            "Best in a DGW where a top premium asset plays twice — typically a striker vs weak opposition."
        )

    return {
        "chips_remaining": chips_remaining,
        "chips_used": list(used_chip_names),
        "upcoming_dgw_gameweeks": upcoming_dgw,
        "upcoming_bgw_gameweeks": upcoming_bgw,
        "chip_guidance": recommendations,
    }


def _rank_target_mode(head_to_head: Dict[str, Any]) -> Tuple[str, str]:
    """Risk mode and note against the overall-rank target, from the points gap per remaining week."""
    weeks = max(1, int(head_to_head.get("weeks_remaining") or 1))
    gap = float(head_to_head.get("gap") or 0.0)
    per_week = gap / weeks
    name = head_to_head.get("name", "the rank target")
    if per_week >= 1.0:
        return "CHASE", (f"{gap:.0f} pts behind {name} with {weeks} GWs left ({per_week:.1f}/GW) — "
                         "seek upside: captains and differentials the managers at that rank do not own.")
    if per_week <= -1.0:
        return "DEFEND", (f"{-gap:.0f} pts ahead of {name} with {weeks} GWs left — "
                          "protect it: match the template those managers own.")
    return "NEUTRAL", (f"Level with {name} ({gap:+.0f} pts, {weeks} GWs left) — "
                       "maximise expected points.")


def director_target(head_to_head: Optional[Dict[str, Any]], objective: str) -> Optional[Dict[str, Any]]:
    """The optimiser's head-to-head target, in the form the AI Director measures ownership against."""
    if not head_to_head or not head_to_head.get("rival"):
        return None
    return {"name": head_to_head["name"], "objective": objective,
            "eo": {int(pid): round(100.0 * m, 1) for pid, m in head_to_head["rival"].items()}}


def _append_decision_history(
    decision: "DecisionOutput",
    gameweek: int,
    opt_result: "OptimizationResult",
    history_file_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Append this GW's decision to data/decisions_history.json for autonomous performance tracking.
    Only writes predicted xP — actual score should be patched post-deadline by a scheduled job.
    """
    history_file = Path(history_file_path or os.getenv("DECISION_HISTORY_PATH") or Path(os.getenv("STATE_DIR", "data")) / "decisions_history.json")
    history_file.parent.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, Any]] = []
    if history_file.exists():
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []

    # Avoid duplicate entries for the same GW
    history = [h for h in history if h.get("gameweek") != gameweek]

    chosen = decision.selected_candidate
    history.append({
        "gameweek": gameweek,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "decision_source": decision.source,
        "chosen_move": decision.chosen_move_name,
        "captain": decision.captain_name,
        "vice_captain": decision.vice_captain_name,
        "transfers_count": chosen.transfers_count,
        "hit_cost": chosen.hit_cost,
        "predicted_net_xp": decision.projected_net_xp,
        "strategic_value_score": chosen.strategic_value_score,
        "rationale": decision.rationale,
        "captain_override": decision.captain_override,
        "captain_override_applied": decision.captain_override_applied,
        "captain_override_note": decision.captain_override_note,
        "vice_captain_override": decision.vice_captain_override,
        "vice_captain_override_applied": decision.vice_captain_override_applied,
        "vice_captain_override_note": decision.vice_captain_override_note,
        "veto_player_ids": decision.veto_player_ids,
        "rejected_veto_ids": decision.rejected_veto_ids,
        "veto_note": decision.veto_note,
        "actual_gw_score": None,  # Patched by post-deadline job
        "actual_overall_rank_change": None,
    })

    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Decision appended to {history_file} (GW{gameweek})")


def sync_decision_history_actuals(
    entry_history: Dict[str, Any],
    history_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Synchronize actual gameweek scores and overall rank changes from entry history
    into data/decisions_history.json.
    """
    history_file = Path(history_path or os.getenv("DECISION_HISTORY_PATH") or Path(os.getenv("STATE_DIR", "data")) / "decisions_history.json")
    if not history_file.exists():
        return

    current_events = entry_history.get("current", [])
    if not current_events:
        return

    try:
        with open(history_file, "r", encoding="utf-8") as f:
            history = json.load(f)
    except Exception:
        return

    events_by_gw = {ev.get("event"): ev for ev in current_events if isinstance(ev, dict)}
    prev_overall_rank = None
    rank_deltas: Dict[int, int] = {}
    for ev in current_events:
        gw = ev.get("event")
        overall = ev.get("overall_rank")
        if gw is not None and overall is not None:
            if prev_overall_rank is not None:
                rank_deltas[gw] = prev_overall_rank - overall  # positive means rank climbed
            else:
                rank_deltas[gw] = 0
            prev_overall_rank = overall

    modified = False
    for entry in history:
        gw = entry.get("gameweek")
        if gw in events_by_gw:
            ev_data = events_by_gw[gw]
            actual_pts = ev_data.get("points")
            if actual_pts is not None and entry.get("actual_gw_score") != actual_pts:
                entry["actual_gw_score"] = actual_pts
                modified = True
            transfer_cost = ev_data.get("event_transfers_cost")
            if transfer_cost is not None and entry.get("actual_transfers_cost") != transfer_cost:
                entry["actual_transfers_cost"] = transfer_cost
                modified = True
            if gw in rank_deltas and entry.get("actual_overall_rank_change") != rank_deltas[gw]:
                entry["actual_overall_rank_change"] = rank_deltas[gw]
                modified = True

    if modified:
        try:
            with open(history_file, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
            logger.info(f"Synchronized actual scores in {history_file} from FPL entry history.")
        except Exception as e:
            logger.warning(f"Could not persist synchronized decision history: {e}")


ROLLING_ERROR_WINDOW = 8
ROLLING_ERROR_MIN_WEEKS = 6


def _rolling_projection_error(
    window: int = ROLLING_ERROR_WINDOW,
    min_weeks: int = ROLLING_ERROR_MIN_WEEKS,
    history_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Summarise projected vs actual team score over several gameweeks.

    Single gameweeks are dominated by noise, so the Director only sees the average
    bias and absolute error over the last ``window`` completed weeks, and nothing
    until ``min_weeks`` are available. Both sides are net of transfer hits.
    """
    history_file = Path(history_path or os.getenv("DECISION_HISTORY_PATH") or Path(os.getenv("STATE_DIR", "data")) / "decisions_history.json")
    try:
        history = json.loads(history_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        history = []
    completed = []
    for entry in sorted((h for h in history if isinstance(h, dict)), key=lambda h: h.get("gameweek") or 0):
        predicted, actual = entry.get("predicted_net_xp"), entry.get("actual_gw_score")
        if predicted is None or actual is None:
            continue
        completed.append((entry.get("gameweek"), float(predicted),
                          float(actual) - float(entry.get("actual_transfers_cost") or 0)))
    recent = completed[-window:]
    summary: Dict[str, Any] = {"window_gameweeks": len(recent), "min_gameweeks": min_weeks}
    if len(recent) < min_weeks:
        summary["status"] = "INSUFFICIENT_HISTORY"
        return summary
    errors = [predicted - actual for _, predicted, actual in recent]
    bias = sum(errors) / len(errors)
    spread = (sum((e - bias) ** 2 for e in errors) / (len(errors) - 1)) ** 0.5
    standard_error = spread / len(errors) ** 0.5
    if bias > 2 * standard_error:
        status = "PROJECTIONS_RUN_HIGH"
    elif bias < -2 * standard_error:
        status = "PROJECTIONS_RUN_LOW"
    else:
        status = "NO_CLEAR_BIAS"
    summary.update(
        status=status,
        gameweeks=f"GW{recent[0][0]}-GW{recent[-1][0]}",
        mean_bias=round(bias, 1),  # positive: projections above actual scores
        mean_absolute_error=round(sum(abs(e) for e in errors) / len(errors), 1),
        bias_standard_error=round(standard_error, 1),
    )
    return summary


def _played_last_gameweek(client: FPLClient, events: List[Dict[str, Any]], gw_id: int,
                          season: Optional[str]) -> Optional[Set[int]]:
    """IDs of players with minutes in the latest finished gameweek before ``gw_id``.

    Read from the points model's event_live cache when it is there. None when unknown
    (no finished gameweek or any failure), which leaves the news tracker trusting search
    snippets as before.
    """
    finished = [e["id"] for e in events
                if type(e.get("id")) is int and e["id"] < gw_id and e.get("finished")]
    if not finished:
        return None
    last = max(finished)
    try:
        path = Path(os.getenv("STATE_DIR", "data")) / "event_live" / str(season) / f"gw{last:02}.json"
        feed = json.loads(path.read_text(encoding="utf-8")) if season and path.exists() else client.get_event_live(last)
        return {el["id"] for el in feed.get("elements", [])
                if float((el.get("stats") or {}).get("minutes") or 0) > 0}
    except Exception as exc:
        logger.warning("Could not load GW%s minutes for news checks (%s)", last, type(exc).__name__)
        return None


def run_pipeline(
    client: FPLClient,
    dry_run: bool = True,
    execute: bool = False,
    custom_squad_ids: Optional[List[int]] = None,
    custom_bank_m: float = 0.0,
    custom_ft: int = 1,
    force_mode: Optional[str] = None,
    force_chip: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute full optimization, decision, and dispatch pipeline.
    """
    load_dotenv(override=False)
    logger.info("=" * 60)
    logger.info(f"Starting FPL Tactical Pipeline (Mode: {'DRY-RUN' if not execute else 'LIVE EXECUTION'})")
    logger.info("=" * 60)

    # 1. Fetch bootstrap and fixtures
    bootstrap = client.get_bootstrap_static(force_refresh=execute)
    events = bootstrap.get("events", [])
    gw_id, deadline_time, is_next = get_active_gameweek(events)
    logger.info(f"Target Gameweek: GW{gw_id} | Deadline: {deadline_time}")

    # Resume the original persisted decision, never optimize a second transfer plan after a restart.
    resume_team = (os.getenv("FPL_TEAM_ID") or os.getenv("TEAM_ID") or "").strip()
    if execute and resume_team:
        saved_path = execution_path(int(resume_team), gw_id, deadline_time)
        if saved_path.exists():
            result = execute_plan(client, saved_path)
            atomic_write_json(Path(os.getenv("STATE_DIR", "data")) / "latest_decision.json", result)
            if result["status"] != "success":
                logger.error("Saved execution remains unresolved for GW%s; check the live team", gw_id)
            return result

    # Retrieve the squad and finances before using external projections.
    team_id_str = resume_team
    current_squad_ids: List[int] = []
    live_chip_inventory = None
    live_baseline = None
    selling_prices: Optional[Dict[int, float]] = None
    bank_m: float = custom_bank_m
    free_transfers: int = custom_ft

    if custom_squad_ids:
        current_squad_ids = custom_squad_ids
    elif team_id_str:
        team_id = int(team_id_str)
        if client.ensure_authenticated():
            try:
                logger.info(f"Fetching live squad for Team ID {team_id}...")
                my_team_data = client.get_my_team(team_id)
                if execute:
                    live_baseline = planning_snapshot(my_team_data)
                live_chip_inventory = my_team_data.get("chips")
                picks = my_team_data.get("picks", [])
                current_squad_ids = [p["element"] for p in picks]
                selling_prices = {
                    p["element"]: float(p.get("selling_price", p.get("now_cost", 50))) / 10.0
                    for p in picks
                }
                transfers_info = my_team_data.get("transfers", {})
                bank_m = round(transfers_info.get("bank", 0) / 10.0, 1)
                # "limit" is the gameweek's total; subtract transfers already made this gameweek.
                free_transfers = transfers_info.get("limit", 1)
                free_transfers = (max(0, free_transfers - int(transfers_info.get("made") or 0))
                                  if isinstance(free_transfers, int) else 0)
                logger.info(
                    f"Live squad retrieved: 15 players | Bank: £{bank_m}m | Free Transfers: {free_transfers}"
                )
            except Exception as exc:
                logger.warning("Authenticated squad retrieval failed (%s)", type(exc).__name__)

        # Fallback to public entry picks if authenticated retrieval failed or unauthenticated
        if not execute and not current_squad_ids:
            try:
                latest_gw = get_latest_live_gameweek(events) or max(1, gw_id - 1)
                logger.info(f"Fetching public squad picks for Team ID {team_id} (GW{latest_gw})...")
                entry_picks = client.get_entry_picks(team_id, latest_gw)
                picks = entry_picks.get("picks", [])
                current_squad_ids = [p["element"] for p in picks]
                history = entry_picks.get("entry_history", {})
                bank_m = round(history.get("bank", 0) / 10.0, 1)
                logger.info(
                    f"Public squad retrieved: {len(current_squad_ids)} players | Bank: £{bank_m}m | Free Transfers: {free_transfers}"
                )
            except Exception as e:
                logger.warning(f"Failed to fetch public picks for Team ID {team_id}: {e}. Initializing default squad from top performers.")

    if execute and live_baseline is None:
        result = {"status": "execution_failed", "mode": "execution_failed", "gameweek": gw_id,
                  "execution_error": "A complete authenticated squad is required for live execution."}
        atomic_write_json(Path(os.getenv("STATE_DIR", "data")) / "latest_decision.json", result)
        return result

    fixtures = []
    try:
        fixtures = client.get_fixtures()
    except Exception as exc:
        logger.warning("Could not fetch FPL fixtures (%s)", type(exc).__name__)

    team_ids = {team["id"] for team in bootstrap.get("teams", [])}
    schedule_complete = verified_fixture_schedule(fixtures, team_ids, gw_id)
    season = forecast_season(events)
    if execute and (not schedule_complete or season is None):
        result = {"status": "execution_failed", "mode": "execution_failed", "gameweek": gw_id,
                  "execution_error": "The current FPL season and fixture schedule could not be verified."}
        atomic_write_json(Path(os.getenv("STATE_DIR", "data")) / "latest_decision.json", result)
        return result
    if not isinstance(fixtures, list) or any(not isinstance(f, dict) for f in fixtures):
        fixtures = []

    core_insights_df = None
    vaastav_stats = None
    archive_verified = False
    if season:
        core_insights_df = FPLCoreInsightsFetcher().fetch_projections(season=season, gameweek=gw_id)
        if core_insights_df is None:
            logger.info("No fresh projections for season %s GW%s. Using official FPL data.", season, gw_id)

    enable_vaastav = os.getenv("VAASTAV_DATA_ENABLED", "true").lower() in ("true", "1", "yes")
    if enable_vaastav and season and schedule_complete:
        try:
            from pandas import DataFrame

            start, end = season.split("-")
            fetcher = VaastavDataFetcher(season=f"{start}-{end[-2:]}")
            history = fetcher.fetch_merged_gw(fixtures=fixtures, gameweek=gw_id)
            vaastav_stats = fetcher.calculate_player_underlying_metrics(
                merged_gw_df=history if history is not None else DataFrame(),
                players_raw_df=DataFrame(bootstrap["elements"]),
            )
            archive_verified = history is not None
            if not archive_verified:
                logger.info("No verified current-season match logs. Using official season minutes.")
        except Exception as exc:
            logger.warning("Could not load rolling match stats (%s)", type(exc).__name__)

    # Gegenbot's own fixture-level points model, built from finalized gameweek feeds.
    model_forecasts = None
    hybrid_forecasts = None
    if season and schedule_complete and os.getenv("POINTS_MODEL_ENABLED", "true").lower() in ("true", "1", "yes"):
        try:
            from src.engine import points_model

            history = points_model.load_event_history(
                client.get_event_live, bootstrap, gw_id,
                Path(os.getenv("STATE_DIR", "data")) / "event_live", season,
            )
            if not history.empty:
                model_forecasts = points_model.forecast_players(
                    bootstrap, history, fixtures, gw_id, max(1, int(os.getenv("HORIZON_LENGTH", "3"))),
                    config=points_model.active_config(Path(os.getenv("STATE_DIR", "data")) / "model_config"),
                )
                logger.info("Points model built from %d finalized gameweeks.", history["gw"].nunique())
                from src.engine.fplreview import load_review_minutes

                review_minutes = load_review_minutes(Path(os.getenv("STATE_DIR", "data")), gw_id)
                if review_minutes:
                    # The points model's scoring rates with FPL Review's expected minutes.
                    hybrid_forecasts = points_model.forecast_hybrid(
                        bootstrap, history, fixtures, gw_id, max(1, int(os.getenv("HORIZON_LENGTH", "3"))),
                        review_minutes,
                        config=points_model.active_config(Path(os.getenv("STATE_DIR", "data")) / "model_config"),
                    )
                    logger.info("Minutes hybrid forecast %d players.", len(hybrid_forecasts))
        except Exception as exc:
            logger.warning("Points model unavailable (%s: %s). Using form/PPG heuristic.",
                           type(exc).__name__, exc)

    # The learned champion's next-gameweek forecasts. Always computed when a champion
    # exists, so replay snapshots can score it. FORECAST_NEXT_GW_SOURCE=auto (the
    # default) lets live replay evidence pick the next-gameweek forecast: ep_next until
    # the points model or learned model beats it on error and top-player points.
    # Any failure falls back to ep_next.
    learned_forecasts = None
    next_gw_source = os.getenv("FORECAST_NEXT_GW_SOURCE", "auto").strip().lower()
    source_fallback = "model"
    if next_gw_source == "auto":
        choice = read_next_gw_source(Path(os.getenv("STATE_DIR", "data")) / "replay")
        source_fallback = choice.get("fallback", "ep_next")
        next_gw_source = choice["source"]
        logger.info("Next-gameweek forecast: %s (%s)", next_gw_source,
                    "; ".join(f"{k}: {v}" for k, v in choice["verdicts"].items()))
    if season and schedule_complete:
        try:
            from src.learning.store import predict_next

            learned_forecasts = predict_next(
                bootstrap, fixtures, gw_id, Path(os.getenv("STATE_DIR", "data")),
                Path(os.getenv("MODELS_DIR", "models")),
            )
            if learned_forecasts:
                logger.info("Learned model forecast %d players.", len(learned_forecasts))
        except Exception as exc:
            logger.warning("Learned model unavailable (%s: %s). Using ep_next.", type(exc).__name__, exc)

    # FPL Review's projections, from the export downloaded by hand each gameweek. Always
    # loaded when fresh, so replay snapshots can score them; used for picks only when
    # the replay evidence selects them. Without a fresh export, the points model stands in.
    review_forecasts, review_note = None, "not loaded"
    try:
        from src.engine.fplreview import load_review_forecasts

        review_forecasts, review_note = load_review_forecasts(
            Path(os.getenv("STATE_DIR", "data")), bootstrap, gw_id, season=season)
    except Exception as exc:
        review_note = f"{type(exc).__name__}: {exc}"
    logger.info("FPL Review projections: %s", review_note if review_forecasts is None else f"loaded ({review_note})")
    if next_gw_source in REVIEW_SOURCES and (review_forecasts is None
                                             or (next_gw_source == "hybrid" and hybrid_forecasts is None)):
        logger.warning("%s is the selected forecast but has no fresh FPL Review input; using %s.",
                       next_gw_source, source_fallback)
        next_gw_source = source_fallback

    # 3. Enrich player metrics with xP, underlying stats, and market odds
    logger.info("Computing expected points (xP), underlying form, FDR weighting, and market implied odds...")
    players_df = calculate_player_metrics(
        bootstrap,
        fixtures,
        current_event=gw_id,
        fplreview_df=core_insights_df,
        vaastav_stats=vaastav_stats,
        schedule_complete=schedule_complete,
        model_forecasts=model_forecasts,
        learned_forecasts=learned_forecasts,
        review_forecasts=review_forecasts,
        hybrid_forecasts=hybrid_forecasts,
        next_gw_source=next_gw_source,
    )

    optimizer = FPLOptimizer(players_df)

    if not current_squad_ids:
        logger.info("Selecting valid optimal starting squad from player pool...")
        current_squad_ids = optimizer.select_initial_squad(budget_m=100.0)
        bank_m = 0.5
        free_transfers = 1

    # 3b. Fetch entry history for competitive context + chip season plan
    entry_history_data: Dict[str, Any] = {}
    competitive_context: Dict[str, Any] = {}
    chip_season_plan: Dict[str, Any] = {}
    if team_id_str:
        try:
            raw_history = client.get_entry_history(int(team_id_str))
            # Guard: only use if the API returned a proper dict
            if isinstance(raw_history, dict):
                entry_history_data = raw_history
                sync_decision_history_actuals(entry_history_data)
                competitive_context = _build_competitive_context(
                    entry_history_data,
                    rivals=None,  # Populated after league scan below
                )
                chip_season_plan = _build_chip_season_plan(
                    entry_history_data,
                    events=events,
                    current_gw=gw_id,
                    chip_windows=bootstrap.get("chips"),
                )
                logger.info(
                    f"Competitive context: Rank #{competitive_context.get('overall_rank', 'N/A')} | "
                    f"Risk mode: {competitive_context.get('risk_mode', 'NEUTRAL')} | "
                    f"Chips remaining: {chip_season_plan.get('chips_remaining', [])}"
                )
        except Exception as e:
            logger.warning(f"Could not fetch entry history for context: {e}")


    # 4. Mini-League Threat Matrix Scanning (Pre-Optimization for EO-Aware Solving)
    league_analysis: Optional[LeagueAnalysis] = None
    eo_weights: Optional[Dict[int, float]] = None
    league_id_str = (
        os.getenv("LEAGUE_ID")
        or os.getenv("FPL_LEAGUE_ID")
        or os.getenv("MINI_LEAGUE_ID")
        or ""
    ).strip()

    league_id: Optional[int] = None
    if league_id_str:
        try:
            league_id = int(league_id_str)
        except (ValueError, TypeError):
            logger.warning(f"Invalid LEAGUE_ID string '{league_id_str}' in environment.")

    # Auto-discovery fallback if league_id is not explicitly configured
    if league_id is None and team_id_str:
        try:
            res = client.session.get(f"{client.base_url}entry/{team_id_str}/", timeout=8)
            if res.status_code == 200:
                e_data = res.json()
                for l_item in e_data.get("leagues", {}).get("classic", []):
                    if l_item.get("league_type") == "x":
                        league_id = int(l_item["id"])
                        logger.info(f"Auto-discovered private mini-league '{l_item.get('name')}' (ID: {league_id}) from user profile.")
                        break
        except Exception as e:
            logger.debug(f"Mini-league auto-discovery fallback skipped: {e}")

    if league_id:
        try:
            # Before target GW deadline, target GW picks are unpublished (return 404).
            # Scan the latest completed/live gameweek to assess rival squads.
            scan_gw = get_latest_live_gameweek(events)
            if scan_gw is not None:
                logger.info(f"Scanning Mini-League {league_id} using GW{scan_gw} picks for Effective Ownership...")
            else:
                logger.info(f"Scanning Mini-League {league_id} standings (Pre-GW1, no picks available yet)...")

            scanner = LeagueScanner(client)
            league_analysis = scanner.scan_league(
                league_id=league_id,
                gameweek=scan_gw,
                my_team_ids=set(current_squad_ids),
                bootstrap_data=bootstrap,
                my_entry_id=int(team_id_str) if team_id_str and team_id_str.isdigit() else None,
            )
            eo_weights = league_analysis.raw_eo
            logger.info(
                f"Mini-league '{league_analysis.league_name}' (ID: {league_id}) scanned: {league_analysis.total_managers} managers | "
                f"Shields: {len(league_analysis.threat_matrix.shields)} | "
                f"Vulnerabilities: {len(league_analysis.threat_matrix.vulnerabilities)} | "
                f"Daggers: {len(league_analysis.threat_matrix.daggers)}"
            )
        except Exception as e:
            logger.warning(f"Mini-league scan failed: {e}")

    # Enrich competitive context with mini-league rank once rivals are available
    if league_analysis and league_analysis.rivals and entry_history_data:
        try:
            rival_standings = [
                {"entry": r.entry_id, "rank": r.rank, "total": r.total_points}
                for r in league_analysis.rivals
            ]
            my_entry_id = int(team_id_str) if team_id_str else None
            competitive_context = _build_competitive_context(
                entry_history_data,
                rivals=rival_standings,
                my_entry_id=my_entry_id,
            )
            logger.info(
                f"Mini-league rank: #{competitive_context.get('rank_in_mini_league', 'N/A')} | "
                f"Behind leader: {competitive_context.get('points_behind_leader', 'N/A')} pts | "
                f"Risk mode: {competitive_context.get('risk_mode', 'NEUTRAL')}"
            )
        except Exception as e:
            logger.warning(f"Could not enrich competitive context with league standings: {e}")

    # Head-to-head target. OBJECTIVE=overall_rank (default): the managers around the next
    # overall-rank milestone (src.engine.field). OBJECTIVE=mini_league: the league leader
    # when behind, the nearest chaser when leading.
    head_to_head: Optional[Dict[str, Any]] = None
    objective = os.getenv("OBJECTIVE", "overall_rank").strip().lower()
    head_to_head_on = os.getenv("HEAD_TO_HEAD_RISK", "true").lower() in ("true", "1", "yes")
    latest_history = ((entry_history_data or {}).get("current") or [{}])[-1]
    if objective == "overall_rank" and head_to_head_on and latest_history.get("overall_rank"):
        from src.engine.field import field_rival

        head_to_head = field_rival(client, float(latest_history.get("total_points", 0)),
                                   int(latest_history["overall_rank"]), gw_id - 1, max(1, 39 - gw_id))
        if head_to_head:
            competitive_context["rank_target"] = {
                "target_rank": head_to_head["target_rank"], "points_gap": head_to_head["gap"],
                "managers_sampled": head_to_head["sampled"],
                "weeks_remaining": head_to_head["weeks_remaining"],
                "note": ("The objective is overall rank. Risk is measured on your score minus the "
                         "average team near the target rank; differentials are sought when behind "
                         "it and avoided when ahead."),
            }
            logger.info("Rank target: %s (%+.0f pts, %d managers sampled, %d GWs left)",
                        head_to_head["name"], head_to_head["gap"], head_to_head["sampled"],
                        head_to_head["weeks_remaining"])
            # The objective is overall rank, so the risk mode follows the rank target, not the
            # mini-league (kept for reference as mini_league_risk_mode).
            if competitive_context.get("risk_mode"):
                competitive_context["mini_league_risk_mode"] = competitive_context["risk_mode"]
            competitive_context["risk_mode"], competitive_context["risk_mode_note"] = \
                _rank_target_mode(head_to_head)
    if (objective != "overall_rank" and league_analysis and league_analysis.rival_picks
            and team_id_str and team_id_str.isdigit() and head_to_head_on):
        standings = [{"entry": r.entry_id, "rank": r.rank, "total": r.total_points} for r in league_analysis.rivals]
        target = choose_target(standings, int(team_id_str))
        if target and target[0] in league_analysis.rival_picks:
            entry, gap = target
            name = next((r.player_name for r in league_analysis.rivals if r.entry_id == entry), str(entry))
            head_to_head = {"entry": entry, "name": name, "gap": gap,
                            "weeks_remaining": max(1, 39 - gw_id),
                            "rival": league_analysis.rival_picks[entry]}
            competitive_context["head_to_head_target"] = {
                "rival": name, "points_gap": gap, "weeks_remaining": head_to_head["weeks_remaining"],
                "note": ("Risk is measured on your score minus this rival's; spread is sought when "
                         "behind and avoided when ahead, more strongly as the season runs out."),
            }
            logger.info("Head-to-head target: %s (%+.0f pts, %d GWs left)", name, gap,
                        head_to_head["weeks_remaining"])

    # Tactical Mode Override (CLI --mode or FORCE_RISK_MODE env var)
    forced_mode = (force_mode or os.getenv("FORCE_RISK_MODE", "")).strip().upper() or None
    if forced_mode:
        valid_modes = {
            "DEFEND": "Within 5 pts of league leader — protect rank, avoid hits and differentials.",
            "CHASE": "Significant deficit to leader — be aggressive, take calculated hits, play high-EV differentials.",
            "NEUTRAL": "Mid-table — balance risk vs reward, take free hits, avoid unnecessary -4s.",
        }
        if forced_mode in valid_modes:
            competitive_context["risk_mode"] = forced_mode
            competitive_context["risk_mode_note"] = valid_modes[forced_mode]
            logger.info(f"⚡ Tactical risk mode overridden by user: {forced_mode}")
        else:
            logger.warning(
                f"Invalid forced risk mode '{forced_mode}'. Valid choices: DEFEND, NEUTRAL, CHASE. Using auto-derived mode."
            )

    # Automated Chip Strategy Evaluation & Forced Chip Handling
    enable_auto_chips = os.getenv("ENABLE_AUTO_CHIPS", "false").lower() in ("true", "1", "yes")
    forced_chip = (force_chip or os.getenv("FORCE_CHIP", "")).strip().lower() or None
    if forced_chip and forced_chip not in ("wildcard", "freehit", "bboost", "3xc"):
        logger.warning(
            f"Invalid forced chip '{forced_chip}'. Valid choices: wildcard, freehit, bboost, 3xc. Ignoring."
        )
        forced_chip = None

    eligible_chips = available_chips(gw_id, live_chip_inventory, None if execute else entry_history_data)
    if eligible_chips is None:
        eligible_chips = []
        logger.warning("Chip availability could not be verified; chip activation disabled.")
    chip_season_plan["chips_remaining"] = eligible_chips
    logger.info("Eligible new chip activations for GW%s: %s", gw_id, eligible_chips)

    # Enforce live availability for forced and automatic chips alike.
    if forced_chip:
        used_chips = set(chip_season_plan.get("chips_used", []))
        if not used_chips and entry_history_data:
            used_chips = {c.get("name") for c in entry_history_data.get("chips", []) if isinstance(c, dict)}
        if forced_chip not in eligible_chips:
            logger.warning(
                f"⚠️ Cannot force chip '{forced_chip}': It is unavailable for this gameweek "
                f"(used chips: {list(used_chips)}). Aborting forced chip activation."
            )
            if execute:
                raise RuntimeError("Forced chip is unavailable in the live inventory")
            forced_chip = None
            enable_auto_chips = False
        else:
            chip_season_plan["forced_chip"] = forced_chip


    # Build legal first moves with MILP, then price their possible continuations.
    scheduled = {f.get("event") for f in fixtures if not f.get("finished")}
    planning_weeks = [gw_id]
    if schedule_complete:
        for week in range(gw_id + 1, gw_id + min(4, optimizer.horizon_length)):
            if week not in scheduled:
                break
            planning_weeks.append(week)

    def restrict_forced_rebuild(result):
        if forced_chip in ("wildcard", "freehit"):
            evaluation = result.chip_evaluation
            rebuild = evaluation.evaluations.get(forced_chip) if evaluation else None
            if rebuild is None or rebuild.squad_candidate is None:
                raise RuntimeError("Forced chip has no valid squad rebuild")
            candidate = rebuild.squad_candidate.model_copy(deep=True)
            candidate.active_chip = forced_chip
            result.candidates = [candidate]

    # Predicted blanks and doubles for the chip plan, when a fitted model exists.
    fixture_risk = None
    if os.getenv("FIXTURE_RISK", "true").lower() in ("true", "1", "yes"):
        from src.engine.fixture_risk import load_model

        risk_model = load_model(Path(os.getenv("STATE_DIR", "data")))
        if risk_model is not None:
            fixture_risk = {"model": risk_model,
                            "strengths": {t["id"]: t.get("strength", 3) for t in bootstrap.get("teams", [])}}

    def optimize_strategy(veto=()):
        planner = None
        if len(planning_weeks) > 1 or (schedule_complete and gw_id >= 38):  # GW38: chips expire
            planner = RollingPlanner(
                optimizer, gw_id, planning_weeks, current_squad_ids, bank_m, free_transfers,
                selling_prices=selling_prices,
                max_hit_points=max(0, int(os.getenv("FPL_MAX_HIT_POINTS", "0"))),
                risk_mode=competitive_context.get("risk_mode", "NEUTRAL"),
                transfers_made=live_baseline["made"] if live_baseline else 0,
                transfer_limit=live_baseline["limit"] if live_baseline else None,
                rival=head_to_head["rival"] if head_to_head else None,
                rival_gap=head_to_head["gap"] if head_to_head else None,
                weeks_remaining=head_to_head["weeks_remaining"] if head_to_head else None,
                fixtures=fixtures if schedule_complete else None,
                fixture_risk=fixture_risk,
            )
        rival_eo = eo_weights
        optimizer.variance_weight = 0.0
        if planner is not None and planner.rival is not None:
            optimizer.variance_weight = planner.variance_weight
            rival_eo = {pid: 100.0 * m for pid, m in planner.rival.items()}
            logger.info("Head-to-head risk price %+.3f pts per point of weekly spread (spread %.1f).",
                        planner.risk_price, planner.base_sd)
        result = optimizer.optimize(
            current_squad_ids=current_squad_ids,
            bank_m=bank_m,
            free_transfers=free_transfers,
            selling_prices=selling_prices,
            eo_weights=rival_eo,
            current_gw=gw_id,
            evaluate_chips=True,
            available_chips=eligible_chips,
            include_chip_candidates=planner is None and enable_auto_chips and not forced_chip,
            rolling_strategy=planner is not None,
        )
        if planner is not None and os.getenv("MULTI_PERIOD_PLAN", "true").lower() in ("true", "1", "yes"):
            try:
                carrier = add_horizon_candidate(
                    optimizer, planner, result, current_squad_ids=current_squad_ids, bank_m=bank_m,
                    free_transfers=free_transfers, selling_prices=selling_prices, eo_weights=rival_eo,
                    already_paid=4 * max(0, planner.transfers_made - planner.chip_free), veto=veto)
                if carrier is not None:
                    plan = carrier.horizon_plan
                    logger.info("Multi-week plan (%s, objective %.2f): %s", carrier.name, plan["objective"],
                                " | ".join(f"GW{r['gameweek']}: {len(r['in'])} in" + (f", -{r['hits']}" if r["hits"] else "")
                                           for r in plan["rounds"]))
            except Exception as exc:
                logger.warning("Multi-week plan failed (%s); continuing with single-week candidates.", exc)
        if planner is not None:
            planner.annotate(result, live_chip_inventory, enable_auto_chips and not forced_chip,
                             forced_chip=forced_chip, veto=veto)
        restrict_forced_rebuild(result)
        if not forced_chip:
            sampling.apply(planner, result)
        return result, planner

    opt_result, planner = optimize_strategy()

    logger.info(f"Generated {len(opt_result.candidates)} candidate options:")
    for idx, cand in enumerate(opt_result.candidates, start=1):
        logger.info(
            f"  [{idx}] {cand.name} ➔ Net xP: {cand.net_xp:.2f} | 3-GW xP: {cand.multi_gw_xp:.2f} | Formation: {cand.formation} | Captain: {cand.captain.web_name if cand.captain else 'N/A'}"
        )

    recommended_chip: Optional[str] = None
    triggered_chip_eval: Optional[Dict[str, Any]] = None

    if opt_result.chip_evaluation:
        logger.info("=" * 60)
        logger.info("CHIP STRATEGY EVALUATION:")
        for c_name, c_eval in opt_result.chip_evaluation.evaluations.items():
            status_text = "THRESHOLD MET" if c_eval.threshold_met else "BELOW THRESHOLD"
            logger.info(
                f"  • {c_eval.display_name}: Projected {c_eval.projected_xp:.2f} xP "
                f"(Gain: +{c_eval.xp_gain:.2f} pts vs +{c_eval.threshold:.1f} pts threshold) -> {status_text}"
            )

        if forced_chip:
            f_eval = opt_result.chip_evaluation.evaluations.get(forced_chip)
            if f_eval:
                recommended_chip = forced_chip
                triggered_chip_eval = f_eval.model_dump()
                triggered_chip_eval["threshold_met"] = True
                triggered_chip_eval["forced"] = True
                logger.info(
                    f"⚡ USER-FORCED CHIP PROPOSED: {f_eval.display_name} "
                    f"(Projected: {f_eval.projected_xp:.2f} pts | Gain: +{f_eval.xp_gain:.2f} xP)"
                )
        elif enable_auto_chips and opt_result.chip_evaluation.recommended_chip:
            recommended_chip = opt_result.chip_evaluation.recommended_chip
            c_eval = opt_result.chip_evaluation.evaluations[recommended_chip]
            triggered_chip_eval = c_eval.model_dump()
            logger.info(
                f"⚡ AUTOMATIC CHIP PROPOSED: {c_eval.display_name} "
                f"(Gain: +{c_eval.xp_gain:.2f} xP | Total: {c_eval.projected_xp:.2f} pts)"
            )
            logger.info(f"   Rationale: {c_eval.reason}")
        elif not enable_auto_chips and opt_result.chip_evaluation.recommended_chip:
            rec = opt_result.chip_evaluation.recommended_chip
            logger.info(f"💡 Chip recommendation available ({rec}), but ENABLE_AUTO_CHIPS is false.")

    # 6. Gather News Intelligence & AI Decision Director Evaluation
    logger.info("Gathering live press conference & news intelligence...")
    news_tracker = NewsTracker(search_timeout=3)
    focal_player_ids: Set[int] = set()
    # Prioritize captains, vice-captains, transfer targets, and starters from top options
    for cand in opt_result.candidates:
        if cand.captain:
            focal_player_ids.add(cand.captain.id)
        if cand.vice_captain:
            focal_player_ids.add(cand.vice_captain.id)
        for t in cand.transfers:
            focal_player_ids.add(t.player_in.id)
        for s in cand.starters:
            if (s.status and s.status != "a") or (s.chance_of_playing_next_round is not None and s.chance_of_playing_next_round < 100):
                focal_player_ids.add(s.id)

    # Also track any flagged/doubtful players currently in the squad
    elements_map = {el["id"]: el for el in bootstrap.get("elements", [])}
    for pid in current_squad_ids:
        el = elements_map.get(pid, {})
        stat = el.get("status", "a")
        chance = el.get("chance_of_playing_next_round")
        news_txt = el.get("news", "")
        if stat != "a" or (chance is not None and chance < 100) or news_txt:
            focal_player_ids.add(pid)

    news_intel = news_tracker.extract_focal_players_from_bootstrap(
        bootstrap_data=bootstrap,
        focal_player_ids=focal_player_ids,
        played_last_gw=_played_last_gameweek(client, events, gw_id, season),
    )

    recent_performance = _rolling_projection_error()

    mode = director_mode(Path(os.getenv("STATE_DIR", "data")) / "replay" / "report.json")
    logger.info("Consulting AI Decision Director (mode: %s)...", mode)
    director = AIDirector(api_key="" if mode == "off" else None)

    def decide():
        """Final decision, plus the LLM's own pick (None when it did not answer)."""
        raw = director.evaluate_and_decide(
            opt_result,
            league_analysis,
            news_intel,
            competitive_context=competitive_context or None,
            chip_season_plan=chip_season_plan or None,
            recent_performance=recent_performance,
            target=director_target(head_to_head, objective),
        )
        if raw.source != "LLM_DIRECTOR":
            return raw, None
        if mode == "veto_only":
            solver = director._build_fallback_decision(opt_result, "Director limited to vetoes", news_intel)
            return limit_to_vetoes(raw, solver), raw
        return raw, raw

    decision, director_pick = decide()
    pre_veto_options = None

    # Check for AI Director Late Breaking News Veto & Instant Re-Solve
    # Enforce safety veto if a starter in the chosen lineup has an active injury doubt/flag
    auto_veto_ids = set(decision.veto_player_ids or [])
    chosen_cand = decision.selected_candidate or (opt_result.candidates[0] if opt_result.candidates else None)
    if chosen_cand:
        for s in chosen_cand.starters:
            s_intel = news_intel.get(s.id)
            if s_intel and (s_intel.risk_level in ("RULED_OUT", "DOUBT_50") or (s_intel.risk_level == "DOUBT_75" and s_intel.sentiment_score < 0)):
                if s.id not in auto_veto_ids:
                    logger.warning(
                        f"🛡️ Automated Safety Veto triggered for starter {s.web_name} (ID: {s.id}) - "
                        f"Risk Level: {s_intel.risk_level} | Sentiment: {s_intel.sentiment_score} | News: {s_intel.official_fpl_news}"
                    )
                    auto_veto_ids.add(s.id)
                    if not decision.veto_reason:
                        decision.veto_reason = f"Automated safety veto: {describe_news(s_intel)}."

    if auto_veto_ids:
        decision.veto_player_ids = list(auto_veto_ids)
        logger.warning(
            f"⚠️ Late news emergency veto on player IDs: {decision.veto_player_ids}. "
            f"Reason: {decision.veto_reason or 'Late injury/rotation doubt'}. Re-running MILP solver..."
        )
        for pid in decision.veto_player_ids:
            if pid in optimizer.player_map:
                optimizer.player_map[pid]["injury_multiplier"] = 0.0
                optimizer.player_map[pid]["discounted_xp"] = 0.0
                optimizer.player_map[pid]["xp"] = 0.0
            optimizer.df.loc[optimizer.df["id"] == pid, "injury_multiplier"] = 0.0
            optimizer.df.loc[optimizer.df["id"] == pid, "discounted_xp"] = 0.0
            optimizer.df.loc[optimizer.df["id"] == pid, "xp"] = 0.0

        pre_veto_options = opt_result.model_copy(deep=True)
        opt_result, planner = optimize_strategy(decision.veto_player_ids)
        logger.info(f"Re-solved! Generated {len(opt_result.candidates)} clean candidate options without vetoed players.")
        recommended_chip = forced_chip or (
            opt_result.chip_evaluation.recommended_chip
            if enable_auto_chips and opt_result.chip_evaluation else None
        )
        triggered_chip_eval = (
            opt_result.chip_evaluation.evaluations[recommended_chip].model_dump()
            if recommended_chip and opt_result.chip_evaluation else None
        )

        decision, director_pick = decide()

    # Keep the shared candidate set as it was before final captain/chip adjustments.
    replay_options = opt_result.model_copy(deep=True) if execute and schedule_complete else None
    # Recheck lineup-chip value against the final XI and captain chosen by the Director.
    chosen = decision.selected_candidate
    active_chip = chosen.active_chip
    # A rolling chip comparison is specific to the candidate the Director selected.
    lineup_chip = active_chip or (recommended_chip if planner is None or forced_chip else None)
    if (enable_auto_chips or forced_chip) and lineup_chip in ("bboost", "3xc"):
        baseline = chosen.model_copy(deep=True)
        if active_chip == "bboost":
            baseline.net_xp -= sum(p.xp for p in baseline.bench)
        elif active_chip == "3xc":
            baseline.net_xp -= baseline.captain.xp
        if lineup_chip == "bboost":
            threshold = float(os.getenv("BENCH_BOOST_MIN_BENCH_XP", "16.0"))
            evaluation = optimizer.evaluate_bench_boost(baseline, min_bench_xp=threshold, current_gw=gw_id)
        else:
            threshold = float(os.getenv("TRIPLE_CAPTAIN_MIN_XP", "11.5"))
            evaluation = optimizer.evaluate_triple_captain(baseline, min_captain_xp=threshold, current_gw=gw_id)
        opportunity = (opt_result.chip_evaluation.evaluations[lineup_chip].opportunity
                       if planner is not None and opt_result.chip_evaluation else None)
        if opportunity is not None:
            evaluation.opportunity = opportunity
        # The season chip plan replaces the fixed threshold when it placed this chip now.
        planned = bool((opportunity or {}).get("planned"))
        active_chip = lineup_chip if evaluation.threshold_met or planned or forced_chip == lineup_chip else None
        if active_chip and planner is not None and not forced_chip:
            ordinary = max(c.strategic_value_score for c in opt_result.candidates if not c.active_chip)
            chosen.net_xp = evaluation.projected_xp
            later = (opportunity or {}).get("best_later_gain") or 0.0
            planner.record(chosen, opportunity_cost=later)
            edge = round(chosen.strategic_value_score - ordinary, 2)
            if evaluation.opportunity is not None:
                evaluation.opportunity = {**opportunity, "play_now_gain": round(edge + later, 2),
                                          "play_now_edge": edge}
            if edge <= 0:
                active_chip = None
        chosen.active_chip = active_chip
        chosen.net_xp = evaluation.projected_xp if active_chip else round(baseline.net_xp, 2)
        decision.projected_net_xp = chosen.net_xp
        triggered_chip_eval = evaluation.model_dump() if active_chip else None
        if active_chip and forced_chip == lineup_chip:
            triggered_chip_eval.update(threshold_met=True, forced=True)
        if active_chip and evaluation.display_name not in decision.chosen_move_name:
            decision.chosen_move_name += f" + {evaluation.display_name}"
        elif not active_chip and baseline.active_chip:
            name = f"Option {decision.selected_candidate_index + 1}: {chosen.transfers_count} transfers"
            decision.chosen_move_name = chosen.name = name
    if planner is not None and chosen.rolling_plan is not None:
        opportunity_cost = chosen.rolling_plan["chip_opportunity_cost"] if active_chip else 0.0
        planner.record(chosen, opportunity_cost=opportunity_cost)
    if triggered_chip_eval and triggered_chip_eval.get("chip_name") != active_chip:
        triggered_chip_eval = None

    if active_chip and (active_chip not in eligible_chips or not (enable_auto_chips or forced_chip)):
        # Do not clear just the flag: a chip squad may be unaffordable without that chip.
        raise RuntimeError(f"Refusing candidate with unavailable or disabled chip: {active_chip}")

    logger.info("=" * 60)
    logger.info(f"FINAL DECISION: {decision.chosen_move_name} (Source: {decision.source})")
    if active_chip:
        logger.info(f"Active Chip: {active_chip.upper()}")
    logger.info(f"Tactical Moves: {decision.transfers_description}")
    logger.info(f"Armband: {decision.captain_name} (C) | Vice: {decision.vice_captain_name} (VC)")
    logger.info(f"Projected Net xP: {decision.projected_net_xp:.2f}")
    logger.info(f"Director Rationale: \"{decision.rationale}\"")
    if decision.news_alerts:
        logger.info("Press Conference / News Alerts:")
        for alert in decision.news_alerts:
            logger.info(f"  🚨 {alert}")
    logger.info("=" * 60)

    # Build the decision snapshot before journaling live execution.
    state_dir = Path(os.getenv("STATE_DIR", "data"))
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / "latest_decision.json"

    output_payload = {
        "status": "success",
        "mode": "dry_run",
        "gameweek": gw_id,
        "deadline_time": deadline_time,
        "forecast_data": {
            "season": season,
            "schedule_verified": schedule_complete,
            "match_archive_verified": archive_verified,
            "sources": players_df["xp_source"].value_counts().to_dict(),
        },
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "decision": decision.model_dump(),
        "optimization": opt_result.model_dump(),
        "active_chip": active_chip,
        "chip_triggered": triggered_chip_eval,
        "league_analysis": league_analysis.model_dump() if league_analysis else None,
        "news_intelligence": [v.model_dump() for v in news_intel.values()] if news_intel else [],
    }

    if replay_options is not None and season:
        try:
            limit = live_baseline["limit"]
            previous_hit = 4 * max(0, live_baseline["made"] - limit) if limit is not None else 0
            capture_snapshot(
                state_dir / "replay" / "snapshots", season=season, gameweek=gw_id,
                deadline=deadline_time, players=players_df, bootstrap=bootstrap,
                optimization=replay_options, decision=decision, model=director.model,
                previous_hit=previous_hit, forced_chip=forced_chip, veto_count=len(auto_veto_ids),
                director=director_pick, pre_veto=pre_veto_options, director_mode=mode,
                solver_settings=optimizer.solver_settings(),
            )
        except Exception as exc:
            logger.warning("Could not freeze replay snapshot (%s)", type(exc).__name__)

    live_execution_success = False
    if execute:
        if not team_id_str:
            output_payload.update(status="execution_failed", mode="execution_failed",
                                  execution_error="FPL_TEAM_ID is not configured")
        else:
            plan = build_plan(decision.selected_candidate, int(team_id_str), gw_id, output_payload, live_baseline)
            output_payload = execute_plan(client, execution_path(int(team_id_str), gw_id, deadline_time), plan)
        decision = DecisionOutput.model_validate(output_payload["decision"])
        active_chip = output_payload["active_chip"]
        live_execution_success = output_payload["status"] == "success"
        if not live_execution_success:
            TelegramNotifier().send_message(
                f"🚨 Live execution incomplete for GW{gw_id}. Check your live team before making further changes."
            )

    atomic_write_json(state_file, output_payload)
    logger.info(f"State persisted to {state_file}")

    # 8b. Append to decision history log for autonomous performance tracking
    _append_decision_history(decision, gw_id, opt_result)

    # 9. Send Telegram Alerts
    notifier = TelegramNotifier()
    if active_chip and triggered_chip_eval and triggered_chip_eval.get("chip_name") == active_chip:
        notifier.notify_chip_triggered(
            chip_name=active_chip,
            display_name=triggered_chip_eval["display_name"],
            projected_xp=triggered_chip_eval["projected_xp"],
            xp_gain=triggered_chip_eval["xp_gain"],
            reason=triggered_chip_eval["reason"],
            gameweek=gw_id,
            is_live_execution=live_execution_success,
        )

    notifier.notify_pre_deadline(
        decision=decision,
        gameweek=gw_id,
        is_live_execution=live_execution_success,
    )

    return output_payload


def run_post_deadline_intel(client: FPLClient, target_gw: Optional[int] = None):
    """Run post-deadline mini-league scanner and send intelligence briefing to Telegram."""
    logger.info("Running post-deadline mini-league intelligence scan...")
    bootstrap = client.get_bootstrap_static()
    events = bootstrap.get("events", [])
    gw_id = target_gw or get_latest_live_gameweek(events)
    if not gw_id:
        gw_id, _, _ = get_active_gameweek(events)

    league_id_str = os.getenv("LEAGUE_ID", "").strip()
    if not league_id_str:
        logger.warning("LEAGUE_ID not configured in .env. Skipping post-deadline scan.")
        return

    league_id = int(league_id_str)
    scanner = LeagueScanner(client)

    # Load my squad if available in latest_decision.json
    state_file = Path(os.getenv("STATE_DIR", "data")) / "latest_decision.json"
    my_team_set: Set[int] = set()
    if state_file.exists():
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                starters = data.get("decision", {}).get("selected_candidate", {}).get("starters", [])
                bench = data.get("decision", {}).get("selected_candidate", {}).get("bench", [])
                my_team_set = {p["id"] for p in starters + bench}
        except Exception:
            pass

    analysis = scanner.scan_league(
        league_id=league_id,
        gameweek=gw_id,
        my_team_ids=my_team_set,
        bootstrap_data=bootstrap,
        my_entry_id=int(os.getenv("FPL_TEAM_ID", "0").strip() or 0) or None,
    )

    # Update state file with new league analysis
    if state_file.exists():
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["league_analysis"] = analysis.model_dump()
            atomic_write_json(state_file, data)
        except Exception as e:
            logger.warning(f"Could not update state file: {e}")

    # Dispatch to Telegram
    notifier = TelegramNotifier()
    notifier.notify_post_deadline(analysis)
    logger.info("Post-deadline intelligence briefing completed.")


def _alert_if_snapshot_missing(events: List[Dict[str, Any]], gw_id: int) -> bool:
    """Warn on Telegram when a deadline passed without a frozen replay snapshot."""
    season = forecast_season(events)
    if not season:
        return False
    path = Path(os.getenv("STATE_DIR", "data")) / "replay" / "snapshots" / season / f"gw{gw_id:02}.json"
    if path.exists():
        return False
    logger.warning("No replay snapshot was saved for GW%s before its deadline.", gw_id)
    try:
        TelegramNotifier().send_message(
            f"⚠️ *No replay snapshot for GW{gw_id}*\n\n"
            "The deadline passed without Gegenbot freezing its forecasts and picks, so this "
            "gameweek cannot be scored. Check the worker log around T-90m."
        )
    except Exception as e:
        logger.warning(f"Failed to send missing-snapshot alert: {e}")
    return True


EXECUTION_FINAL_WARNING_MINUTES = 30


def _execution_failure_alert(gw_id: int, result: Dict[str, Any], minutes_left: float,
                             sent: Set[tuple]) -> Optional[str]:
    """Telegram text for a failed pre-deadline run, or None if this alert was already sent.

    One alert on the first failure, and one last warning inside the final half hour, so
    a run that keeps failing is noticed while there is still time to set the team by hand.
    """
    stage = "final" if minutes_left <= EXECUTION_FINAL_WARNING_MINUTES else "first"
    if (gw_id, stage) in sent or (stage == "final" and minutes_left <= 0):
        return None
    sent.add((gw_id, stage))
    sent.add((gw_id, "first"))
    reason = result.get("execution_error") or result.get("error") or result.get("status") or "unknown"
    if stage == "final":
        return (f"🚨 GW{gw_id} has still not been submitted, {minutes_left:.0f} minutes before the deadline "
                f"({reason}). Set your team by hand, or FPL keeps last week's.")
    return (f"⚠️ GW{gw_id} pre-deadline run failed ({reason}). Retrying until the deadline; "
            f"{minutes_left:.0f} minutes left.")


def run_daemon(client: FPLClient):
    """
    Continuous background daemon scheduler.
    Triggers --execute at T-90m before deadline and --post-deadline at T+5m after deadline.
    """
    logger.info("Starting Autonomous FPL Daemon Scheduler...")
    executed_gameweeks: Set[int] = set()
    post_scanned_gameweeks: Set[int] = set()
    last_auth_keepalive: float = 0.0
    auth_alert_sent = False
    review_reminders: Set[tuple] = set()
    failure_alerts: Set[tuple] = set()

    while True:
        try:
            # Periodic background OAuth session keep-alive (every 6 hours)
            now_ts = time.time()
            if now_ts - last_auth_keepalive >= 21600:
                logger.info("[DAEMON] Performing scheduled background OAuth session keep-alive...")
                if client.refresh_access_token():
                    auth_alert_sent = False
                elif not auth_alert_sent:
                    # Alert once per failure streak so an expired login doesn't go unnoticed
                    try:
                        TelegramNotifier().send_message(
                            "🚨 *FPL login expired*\n\n"
                            "Gegenbot could not refresh its FPL token, so it cannot read or "
                            "update your team. Log in at fantasy.premierleague.com and re-sync "
                            "via the dashboard bookmarklet."
                        )
                    except Exception as e:
                        logger.warning(f"Failed to send auth expiry alert: {e}")
                    auth_alert_sent = True
                last_auth_keepalive = now_ts

            bootstrap = client.get_bootstrap_static(force_refresh=True)
            events = bootstrap.get("events", [])
            gw_id, deadline_str, is_next = get_active_gameweek(events)

            if not deadline_str:
                logger.info(f"No active deadline found. Sleeping for 15 minutes...")
                time.sleep(900)
                continue

            # Parse deadline UTC datetime
            # Format usually: "2026-08-25T17:30:00Z"
            deadline_dt = datetime.datetime.fromisoformat(deadline_str.replace("Z", "+00:00"))
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            delta = deadline_dt - now_utc
            delta_minutes = delta.total_seconds() / 60.0

            logger.info(
                f"[DAEMON] GW{gw_id} Deadline: {deadline_str} | Time Remaining: {delta_minutes:.1f} mins "
                f"| Pre-Executed: {gw_id in executed_gameweeks} | Post-Scanned: {gw_id in post_scanned_gameweeks}"
            )

            # Ask for a fresh FPL Review export a day and a few hours before the deadline.
            try:
                from src.engine.fplreview import reminder_due

                reminder = reminder_due(Path(os.getenv("STATE_DIR", "data")), gw_id,
                                        delta_minutes / 60, review_reminders)
                if reminder:
                    TelegramNotifier().send_message(reminder)
            except Exception as exc:
                logger.warning("FPL Review reminder failed (%s: %s)", type(exc).__name__, exc)

            # Trigger T-90m Pre-Deadline Execution
            if 0 < delta_minutes <= 90 and gw_id not in executed_gameweeks:
                logger.info(f"⚡ T-90m threshold reached for GW{gw_id}! Triggering squad optimization & execution...")
                try:
                    result = run_pipeline(client, dry_run=False, execute=True)
                except Exception as exc:
                    logger.exception("GW%s pre-deadline run crashed", gw_id)
                    result = {"status": "crashed", "error": f"{type(exc).__name__}: {exc}"[:300]}
                if result.get("status") == "success":
                    executed_gameweeks.add(gw_id)
                    if (gw_id, "first") in failure_alerts:
                        TelegramNotifier().send_message(f"✅ GW{gw_id} submitted after an earlier failure.")
                else:
                    alert = _execution_failure_alert(gw_id, result, delta_minutes, failure_alerts)
                    if alert:
                        TelegramNotifier().send_message(alert)

            # Trigger T+5m Post-Deadline Scan
            if -180 <= delta_minutes <= -5 and gw_id not in post_scanned_gameweeks:
                logger.info(f"📡 Gameweek {gw_id} underway (+5m passed deadline). Triggering post-deadline scanner...")
                run_post_deadline_intel(client, target_gw=gw_id)
                post_scanned_gameweeks.add(gw_id)
                _alert_if_snapshot_missing(events, gw_id)
                # The previous gameweek is normally finalized by now, so score its frozen decision.
                try:
                    report = refresh_report(Path(os.getenv("STATE_DIR", "data")) / "replay")
                    if report:
                        logger.info("Replay report refreshed (%d scored gameweeks).",
                                    sum(r["status"] == "scored" for r in report["rounds"]))
                except Exception as exc:
                    logger.warning("Replay report refresh failed (%s: %s)", type(exc).__name__, exc)

            # Adaptive sleep: sleep faster near deadline, slower when days away
            if 0 < delta_minutes <= 120:
                sleep_sec = 60  # 1 minute near deadline
            elif 0 < delta_minutes <= 1440:
                sleep_sec = 300  # 5 minutes within 24 hours
            else:
                sleep_sec = 1800  # 30 minutes when far away

            time.sleep(sleep_sec)

        except KeyboardInterrupt:
            logger.info("Daemon interrupted by user. Exiting.")
            break
        except Exception as e:
            logger.error(f"Daemon loop encountered error: {e}. Retrying in 60s...")
            time.sleep(60)


def run_check_auth(client: FPLClient) -> int:
    """Check that the FPL login works. Returns a shell exit code (0 = valid)."""
    team_id_str = os.getenv("FPL_TEAM_ID", "").strip()
    if not team_id_str.isdigit():
        print("FAILED - FPL_TEAM_ID is not configured.")
        return 1
    ok, msg = client.validate_auth(int(team_id_str))
    print(f"{'OK' if ok else 'FAILED'} - {msg}")
    return 0 if ok else 1


def main():
    load_environment()

    parser = argparse.ArgumentParser(description="Autonomous Fantasy Premier League Engine")
    parser.add_argument("--dry-run", action="store_true", help="Run full optimization simulation without live API submission")
    parser.add_argument("--execute", action="store_true", help="Execute live transfers & lineup on FPL API and alert Telegram")
    parser.add_argument("--post-deadline", action="store_true", help="Scan mini-league rivals and send post-deadline intelligence briefing")
    parser.add_argument("--check-auth", action="store_true", help="Check that the FPL login works, then exit (exit code 1 if not)")
    parser.add_argument("--daemon", action="store_true", help="Run autonomous background scheduler loop (T-90m execution, T+5m scanner)")
    parser.add_argument(
        "--mode",
        choices=["DEFEND", "NEUTRAL", "CHASE", "defend", "neutral", "chase"],
        default=None,
        help="Force tactical risk mode (DEFEND, NEUTRAL, CHASE)",
    )
    parser.add_argument(
        "--chip",
        choices=["wildcard", "freehit", "bboost", "3xc", "WILDCARD", "FREEHIT", "BBOOST", "3XC"],
        default=None,
        help="Force chip activation for this gameweek (wildcard, freehit, bboost, 3xc)",
    )

    args = parser.parse_args()

    client = FPLClient()

    force_mode = args.mode.upper() if args.mode else None
    force_chip = args.chip.lower() if args.chip else None

    if args.check_auth:
        sys.exit(run_check_auth(client))
    elif args.daemon:
        run_daemon(client)
    elif args.post_deadline:
        run_post_deadline_intel(client)
    elif args.execute:
        run_pipeline(client, dry_run=False, execute=True, force_mode=force_mode, force_chip=force_chip)
    else:
        # Default to dry-run
        run_pipeline(client, dry_run=True, execute=False, force_mode=force_mode, force_chip=force_chip)


if __name__ == "__main__":
    main()
