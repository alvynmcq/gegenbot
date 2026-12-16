"""AI Decision Director for evaluating MILP candidates with Game Theory, Threat Matrix & Live News Intelligence."""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import requests
from pydantic import BaseModel, Field

from src.engine.optimizer import CandidateSquad, OptimizationResult, optimizer_choice_index
from src.tracker.league_scanner import LeagueAnalysis
from src.tracker.news_tracker import PlayerNewsIntel

logger = logging.getLogger(__name__)


DIRECTOR_MODES = ("full", "veto_only", "off")


def director_mode(report_path: Optional[Path] = None) -> str:
    """How much authority the LLM Director gets this gameweek.

    full:      it picks among the solver's options and may override the captain.
    veto_only: the solver's pick stands; the Director may only veto players on news,
               and its own pick is recorded so replay keeps measuring it.
    off:       no LLM call.
    auto (default): full, until replay shows the Director losing points to the solver
               with 95% confidence over at least 8 gameweeks, then veto_only.
    """
    mode = os.getenv("DIRECTOR_MODE", "auto").strip().lower()
    if mode in DIRECTOR_MODES:
        return mode
    path = report_path or Path(os.getenv("STATE_DIR", "data")) / "replay" / "report.json"
    try:
        verdict = json.loads(path.read_text()).get("director_verdict")
    except (OSError, ValueError, AttributeError):
        return "full"
    return "veto_only" if verdict == "costs_points" else "full"


def limit_to_vetoes(director_decision: "DecisionOutput", solver_decision: "DecisionOutput") -> "DecisionOutput":
    """Keep the solver's pick and the union of both sides' news vetoes."""
    final = solver_decision.model_copy(deep=True)
    final.veto_player_ids = sorted(set(final.veto_player_ids or []) | set(director_decision.veto_player_ids or []))
    final.veto_reason = final.veto_reason or director_decision.veto_reason
    final.source = "SOLVER_DIRECTOR_VETOES"
    final.rationale = (f"{final.rationale} The AI Director is limited to news vetoes "
                       f"(it would have picked {director_decision.chosen_move_name}, "
                       f"captain {director_decision.captain_name}).")
    # Keep a record of what the Director asked for; none of it is applied in this mode.
    for prefix in ("captain", "vice_captain"):
        asked = getattr(director_decision, f"{prefix}_override")
        if asked:
            review = getattr(director_decision, f"{prefix}_override_note")
            setattr(final, f"{prefix}_override", asked)
            setattr(final, f"{prefix}_override_applied", False)
            setattr(final, f"{prefix}_override_note",
                    f"Not applied: Director limited to vetoes. Review would have said: {review}")
    return final


FLAGGED_NEWS_LEVELS = ("DOUBT_75", "DOUBT_50", "RULED_OUT")
VETO_NEWS_LEVELS = ("DOUBT_50", "RULED_OUT")


def veto_supported(info: Optional[PlayerNewsIntel]) -> bool:
    """Whether the news on record can justify an LLM veto (benching / not buying a player).

    FPL's own flag (any status but available, or under 100% to play) or news that names the
    player as ruled out / 50% counts. Web chatter alone (MONITOR, DOUBT_75) does not: in GW15
    an old groin-rehab article and two Reddit threads would have benched a fit Haaland.
    """
    if info is None:
        return False
    chance = info.chance_of_playing_next_round
    return (info.status not in ("a", "", None) or (chance is not None and chance < 100)
            or info.risk_level in VETO_NEWS_LEVELS)


def describe_news(info: PlayerNewsIntel) -> str:
    """What the news on record says about a player, in FPL's own terms.

    Used as the veto reason instead of the LLM's wording: in a GW16 2026-27 dry run the
    Director called Van Hecke "ruled out" while FPL had him at 75%.
    """
    chance = info.chance_of_playing_next_round
    fpl = f"FPL {chance if chance is not None else 100}% to play"
    if info.official_fpl_news:
        fpl += f" ({info.official_fpl_news})"
    return f"{info.web_name}: {fpl}, news {info.risk_level}"


def captain_switch_tolerance() -> float:
    """Most projected points an LLM captain switch may give up without a fitness reason."""
    try:
        return max(0.0, float(os.getenv("CAPTAIN_OVERRIDE_MAX_XP_COST", "1.5")))
    except ValueError:
        return 1.5


def relevant_eo(
    league_analysis: Optional[LeagueAnalysis],
    risk_mode: str,
    my_league_rank: Optional[int],
) -> Dict[int, float]:
    """Effective ownership among the rivals that matter for this risk mode.

    CHASE: only the rivals ranked above you, since those are the points you need to make up.
    Otherwise (and when nobody is above you or their picks are missing): the whole league.
    Built from rivals' last known lineups, so it is an estimate of the coming gameweek.
    """
    if league_analysis is None:
        return {}
    if risk_mode == "CHASE" and my_league_rank and league_analysis.rival_picks:
        above = {r.entry_id for r in league_analysis.rivals if r.rank < my_league_rank}
        lineups = [picks for entry, picks in league_analysis.rival_picks.items() if entry in above]
        if lineups:
            totals: Dict[int, float] = {}
            for picks in lineups:
                for pid, mult in picks.items():
                    totals[pid] = totals.get(pid, 0.0) + mult
            return {pid: round(100.0 * t / len(lineups), 1) for pid, t in totals.items()}
    return dict(league_analysis.raw_eo)


def review_captain_override(
    chosen: CandidateSquad,
    target: Any,
    *,
    risk_mode: str,
    eo: Dict[int, float],
    flagged_ids: Set[int],
    tolerance: float,
) -> Tuple[bool, str]:
    """Decide whether the LLM may move the armband from the solver's captain to ``target``.

    Switching captain changes your gap to every rival by exactly the difference in the two
    players' points, whatever their ownership: ownership only changes how much your rank
    swings. So the test is the projected-points cost; ownership only settles close calls.
    """
    current = chosen.captain
    has_attackers = any(s.element_type in (3, 4) for s in chosen.starters)
    if target.element_type in (1, 2) and has_attackers:
        return False, f"Rejected: {target.web_name} is a goalkeeper/defender and cannot hold the captaincy."
    if current is None:
        return True, f"Accepted: no solver captain to compare {target.web_name} with."
    if current.id == target.id:
        return True, f"{target.web_name} was already the captain."

    multiplier = 2 if chosen.active_chip == "3xc" else 1
    cost = round((current.xp - target.xp) * multiplier, 2)
    t_eo, c_eo = eo.get(target.id, 0.0), eo.get(current.id, 0.0)
    detail = (f"{target.web_name} {target.xp:.1f} xP / {t_eo:.0f}% EO vs "
              f"{current.web_name} {current.xp:.1f} xP / {c_eo:.0f}% EO")

    if current.id in flagged_ids or current.injury_multiplier < 1.0:
        return True, f"Accepted: {current.web_name} has a fitness flag ({detail})."
    if cost <= 0:
        return True, f"Accepted: projects at least as well ({detail})."
    if cost > tolerance:
        return False, (f"Rejected: costs {cost:.1f} projected points, over the "
                       f"{tolerance:.1f} limit, with no fitness flag on {current.web_name} ({detail}).")
    if risk_mode == "DEFEND" and t_eo < c_eo:
        return False, f"Rejected: close call, and DEFEND keeps the higher-EO captain ({detail})."
    if risk_mode == "CHASE" and t_eo > c_eo:
        return False, f"Rejected: close call, and CHASE keeps the lower-EO captain ({detail})."
    return True, f"Accepted: costs {cost:.1f} projected points, within the {tolerance:.1f} limit ({detail})."


class DecisionOutput(BaseModel):
    """Final decision produced by AI Director (or deterministic fallback)."""
    selected_candidate_index: int
    selected_candidate: CandidateSquad
    chosen_move_name: str
    transfers_description: str
    captain_name: str
    vice_captain_name: str
    projected_net_xp: float
    rationale: str
    source: str  # "LLM_DIRECTOR" or "MATHEMATICAL_FALLBACK"
    news_alerts: List[str] = Field(default_factory=list)
    captain_override: Optional[str] = None
    vice_captain_override: Optional[str] = None
    # What happened to each override: applied or not, and why (None when none was asked for).
    captain_override_applied: Optional[bool] = None
    captain_override_note: Optional[str] = None
    vice_captain_override_applied: Optional[bool] = None
    vice_captain_override_note: Optional[str] = None
    veto_player_ids: Optional[List[int]] = Field(default_factory=list)
    veto_reason: Optional[str] = None
    # LLM vetoes dropped because the news on record did not support them, and why.
    rejected_veto_ids: List[int] = Field(default_factory=list)
    veto_note: Optional[str] = None


class AIDirector:
    """Evaluates optimizer candidate moves against mini-league threat dynamics and live press conference news."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
        max_retries: int = 3,
    ):
        self.api_key = api_key if api_key is not None else os.getenv("LLM_API_KEY", "").strip()
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        env_timeout = os.getenv("LLM_TIMEOUT", "").strip()
        self.timeout = timeout if timeout is not None else (int(env_timeout) if env_timeout.isdigit() else 45)
        env_retries = os.getenv("LLM_MAX_RETRIES", "").strip()
        self.max_retries = int(env_retries) if env_retries.isdigit() else max_retries

    def _extract_candidate_news_alerts(
        self,
        candidate: CandidateSquad,
        news_intel: Optional[Union[Dict[int, PlayerNewsIntel], List[PlayerNewsIntel]]] = None,
    ) -> List[str]:
        """Collect relevant news alerts for players involved in a chosen candidate."""
        if not news_intel:
            return []

        intel_by_id: Dict[int, PlayerNewsIntel] = {}
        if isinstance(news_intel, dict):
            intel_by_id = news_intel
        elif isinstance(news_intel, list):
            intel_by_id = {item.player_id: item for item in news_intel if hasattr(item, "player_id")}

        alerts: List[str] = []
        # Key focal players in chosen candidate
        focal_players = list(candidate.starters)
        if candidate.captain:
            focal_players.append(candidate.captain)
        if candidate.vice_captain:
            focal_players.append(candidate.vice_captain)
        for t in candidate.transfers:
            focal_players.append(t.player_in)

        seen_ids = set()
        for p in focal_players:
            if p.id in seen_ids:
                continue
            seen_ids.add(p.id)
            if p.id in intel_by_id:
                info = intel_by_id[p.id]
                # A cleared player with no FPL news is not an alert, whatever search turned up:
                # GW15 2026-27 put a 🚨 on Barnes for an unrelated "Leicester manager" snippet.
                if info.risk_level != "CLEARED" or info.official_fpl_news:
                    alerts.append(info.summary())

        return alerts

    @staticmethod
    def _is_temperature_rejection(resp) -> bool:
        try:
            err = resp.json().get("error") or {}
        except ValueError:
            return False
        return err.get("param") == "temperature" or "temperature" in str(err.get("message", ""))

    def _build_fallback_decision(
        self,
        optimization_result: OptimizationResult,
        reason: str = "Automated mathematical optimization",
        news_intel: Optional[Union[Dict[int, PlayerNewsIntel], List[PlayerNewsIntel]]] = None,
    ) -> DecisionOutput:
        """Fallback to the candidate with highest strategic value score and net xP."""
        candidates = optimization_result.candidates
        if not candidates:
            raise ValueError("No candidates available for fallback decision.")

        best_candidate_idx = optimizer_choice_index(optimization_result)
        chosen = candidates[best_candidate_idx]
        c_name = chosen.captain.web_name if chosen.captain else "Unknown"
        vc_name = chosen.vice_captain.web_name if chosen.vice_captain else "Unknown"

        if chosen.transfers_count == 0:
            tx_desc = "No transfers (Roll/Bank transfer)."
        else:
            tx_desc = ", ".join([f"{t.player_out.web_name} ➔ {t.player_in.web_name}" for t in chosen.transfers])

        basis = (f"a rolling strategy score of {chosen.strategic_value_score}"
                 if chosen.rolling_plan is not None else f"a MILP projection of {chosen.net_xp} net xP")
        rationale = (
            f"Selected {chosen.name} based on {basis}. "
            f"Handing armband to {c_name} with {vc_name} as vice-captain to maximize expected points."
        )

        logger.info(f"Fallback decision made: {chosen.name}")
        news_alerts = self._extract_candidate_news_alerts(chosen, news_intel)

        # Automated safety check: if any starter is ruled out or doubtful with negative news, trigger veto
        veto_ids: List[int] = []
        veto_reason: Optional[str] = None
        if news_intel:
            intel_map = news_intel if isinstance(news_intel, dict) else {item.player_id: item for item in news_intel if hasattr(item, "player_id")}
            for s in chosen.starters:
                info = intel_map.get(s.id)
                if info and (info.risk_level in ("RULED_OUT", "DOUBT_50") or (info.risk_level == "DOUBT_75" and info.sentiment_score < 0)):
                    veto_ids.append(s.id)
            if veto_ids:
                vetoed_names = [s.web_name for s in chosen.starters if s.id in veto_ids]
                veto_reason = f"Automated safety check: doubtful/injured starter(s) {', '.join(vetoed_names)} flagged by news intel."

        return DecisionOutput(
            selected_candidate_index=best_candidate_idx,
            selected_candidate=chosen,
            chosen_move_name=chosen.name,
            transfers_description=tx_desc,
            captain_name=c_name,
            vice_captain_name=vc_name,
            projected_net_xp=chosen.net_xp,
            rationale=rationale,
            source="MATHEMATICAL_FALLBACK",
            news_alerts=news_alerts,
            veto_player_ids=veto_ids,
            veto_reason=veto_reason,
        )

    @staticmethod
    def _flagged_player_ids(
        news_intel: Optional[Union[Dict[int, PlayerNewsIntel], List[PlayerNewsIntel]]],
    ) -> Set[int]:
        """Players whose news says they are doubtful or out."""
        if not news_intel:
            return set()
        items = news_intel.values() if isinstance(news_intel, dict) else news_intel
        return {item.player_id for item in items
                if getattr(item, "risk_level", None) in FLAGGED_NEWS_LEVELS and hasattr(item, "player_id")}

    def evaluate_and_decide(
        self,
        optimization_result: OptimizationResult,
        league_analysis: Optional[LeagueAnalysis] = None,
        news_intel: Optional[Union[Dict[int, PlayerNewsIntel], List[PlayerNewsIntel]]] = None,
        competitive_context: Optional[Dict[str, Any]] = None,
        chip_season_plan: Optional[Dict[str, Any]] = None,
        recent_performance: Optional[Dict[str, Any]] = None,
        target: Optional[Dict[str, Any]] = None,
    ) -> DecisionOutput:
        """
        Send prompt to LLM containing solver candidates, mini-league threat dynamics,
        live press conference / injury intelligence, competitive rank context, chip season plan,
        and recent performance history for feedback-aware tactical decision-making.
        Fallback to PuLP top net xP candidate on error or missing API key.
        """
        candidates = optimization_result.candidates
        if not candidates:
            raise ValueError("Optimization result contains 0 candidates.")

        if not self.api_key:
            logger.info("LLM_API_KEY not configured. Using deterministic mathematical MILP solver.")
            return self._build_fallback_decision(optimization_result, "No API key configured", news_intel)

        risk_mode = (competitive_context or {}).get("risk_mode", "NEUTRAL")
        # Measure ownership against the same target the optimiser prices risk against
        # (managers near the overall-rank target, or the mini-league rival); without one,
        # fall back to the mini-league.
        overall_rank_objective = bool(target) and target.get("objective") == "overall_rank"
        if target and target.get("eo") is not None:
            eo = {int(pid): float(v) for pid, v in target["eo"].items()}
            eo_scope = target.get("name") or "your head-to-head target"
        else:
            eo = relevant_eo(league_analysis, risk_mode,
                             (competitive_context or {}).get("rank_in_mini_league"))
            eo_scope = ("the rivals ranked above you in your mini-league" if risk_mode == "CHASE"
                        else "your mini-league")
        flagged_ids = self._flagged_player_ids(news_intel)
        tolerance = captain_switch_tolerance()

        # Format candidates context for LLM
        candidate_summaries = []
        for idx, cand in enumerate(candidates):
            c_name = cand.captain.web_name if cand.captain else "N/A"
            vc_name = cand.vice_captain.web_name if cand.vice_captain else "N/A"
            tx_list = [f"OUT: {t.player_out.web_name} (£{t.player_out.cost_m}m) ➔ IN: {t.player_in.web_name} (£{t.player_in.cost_m}m)" for t in cand.transfers]

            # xP confidence flags, underlying Vaastav stats, and Moneyball metrics for transfer targets
            xp_flags = []
            for t in cand.transfers:
                conf = t.player_in.xp_confidence
                if conf != "HIGH":
                    xp_flags.append(f"{t.player_in.web_name} xP confidence: {conf}")
                if t.player_in.imminent_price_change == "RISE_IMMINENT":
                    xp_flags.append(f"{t.player_in.web_name} [PRICE RISE IMMINENT]: target threshold met (buying captures +£0.1m rise)")
                elif abs(t.player_in.price_momentum) >= 0.1:
                    direction = "rising" if t.player_in.price_momentum > 0 else "falling"
                    xp_flags.append(f"{t.player_in.web_name} price {direction} (momentum: {t.player_in.price_momentum:+.2f})")
                if t.player_out.imminent_price_change == "FALL_IMMINENT":
                    xp_flags.append(f"{t.player_out.web_name} [PRICE FALL IMMINENT]: selling avoids -£0.1m loss")
                if t.player_in.set_piece_role:
                    xp_flags.append(f"{t.player_in.web_name} [SET PIECES]: {t.player_in.set_piece_role}")
                if t.player_in.rolling_xgi_90 is not None and t.player_in.rolling_xgi_90 >= 0.40:
                    xp_flags.append(f"{t.player_in.web_name} strong underlying attacking threat ({t.player_in.rolling_xgi_90:.2f} xGI/90)")
                if t.player_in.moneyball_tag == "UNDERVALUED_REGRESSION":
                    delta_str = f"{t.player_in.xgi_delta:+.2f}" if t.player_in.xgi_delta is not None else "+0.8"
                    xp_flags.append(f"{t.player_in.web_name} [MONEYBALL BUY]: underperforming xGI by {delta_str} (positive mean reversion candidate)")
                elif t.player_in.moneyball_tag == "HIGH_EFFICIENCY_ENABLER":
                    vorp_str = f"{t.player_in.vorp_per_m:.2f}" if t.player_in.vorp_per_m is not None else "1.8"
                    xp_flags.append(f"{t.player_in.web_name} [MONEYBALL ENABLER]: elite budget yield ({vorp_str} VORP/£m)")
                elif t.player_in.moneyball_tag == "OVERVALUED_HAULER":
                    xp_flags.append(f"{t.player_in.web_name} [MONEYBALL CAUTION]: overperforming underlying xGI")
                if t.player_in.implied_goal_pct is not None and t.player_in.implied_goal_pct >= 40.0:
                    xp_flags.append(f"{t.player_in.web_name} [MARKET ODDS]: {t.player_in.implied_goal_pct:.1f}% anytime goal probability")
                elif t.player_in.implied_cs_pct is not None and t.player_in.implied_cs_pct >= 38.0 and t.player_in.position in ["GKP", "DEF"]:
                    xp_flags.append(f"{t.player_in.web_name} [MARKET ODDS]: {t.player_in.implied_cs_pct:.1f}% clean sheet probability")
                if t.player_in.minutes_reliability == "LOW":
                    xp_flags.append(f"{t.player_in.web_name} minutes risk (recent starts/mins below threshold)")

            bench_summary = [f"{p.web_name} (Sub #{p.bench_order})" for p in cand.bench]
            starter_names = [f"{p.web_name} ({p.xp:.1f} xP, {eo.get(p.id, 0.0):.0f}% EO)"
                             for p in cand.starters]
            candidate_summaries.append({
                "candidate_index": idx,
                "option_name": cand.name,
                "transfers_count": cand.transfers_count,
                "transfers": tx_list if tx_list else ["Roll / No transfers"],
                "formation": cand.formation,
                "starters": starter_names,
                "captain": (f"{c_name} ({cand.captain.xp:.1f} xP)" if cand.captain else c_name),
                "vice_captain": vc_name,
                "vice_captain_strategy": cand.vice_captain_strategy,
                "bench_order": bench_summary,
                "gross_xp": cand.gross_xp,
                "hit_cost": cand.hit_cost,
                "net_xp": cand.net_xp,
                "multi_gw_xp": cand.multi_gw_xp,
                "strategic_value_score": cand.strategic_value_score,
                "robust_value": cand.robust_value,
                "rolling_plan": cand.rolling_plan,
                "bank_remaining_m": cand.bank_remaining_m,
                "xp_data_flags": xp_flags if xp_flags else [],
            })

        # Format Threat Matrix
        threats_summary = {}
        if overall_rank_objective:
            threats_summary = {"note": "The objective is overall rank; mini-league ownership is not used. "
                                       f"Starter EO is measured over {eo_scope}."}
        elif league_analysis and league_analysis.total_managers > 0:
            threats_summary = {
                "league_name": league_analysis.league_name,
                "total_rival_managers": league_analysis.total_managers,
                "rival_captains": league_analysis.captain_distribution,
                "shields_owned_high_eo": [f"{p.web_name} ({p.eo_percent}% EO)" for p in league_analysis.threat_matrix.shields],
                "vulnerabilities_unowned_high_eo": [f"{p.web_name} ({p.eo_percent}% EO)" for p in league_analysis.threat_matrix.vulnerabilities],
                "daggers_owned_differentials": [f"{p.web_name} ({p.eo_percent}% EO)" for p in league_analysis.threat_matrix.daggers],
            }

        # Format Live News & Press Conference Intel
        # Prioritize players directly involved in the solver's candidate squads
        candidate_pids = set()
        for cand in candidates:
            if cand.captain:
                candidate_pids.add(cand.captain.id)
            if cand.vice_captain:
                candidate_pids.add(cand.vice_captain.id)
            for s in cand.starters:
                candidate_pids.add(s.id)
            for b in cand.bench:
                candidate_pids.add(b.id)
            for t in cand.transfers:
                candidate_pids.add(t.player_in.id)
                candidate_pids.add(t.player_out.id)

        squad_news_list: List[str] = []
        league_news_list: List[str] = []

        if news_intel:
            items = list(news_intel.values()) if isinstance(news_intel, dict) else list(news_intel)
            for item in items:
                if hasattr(item, "summary"):
                    if item.risk_level != "CLEARED" or item.official_fpl_news or item.live_search_snippets:
                        txt = item.summary()
                        p_id = getattr(item, "player_id", None)
                        if p_id in candidate_pids:
                            squad_news_list.append(txt)
                        else:
                            league_news_list.append(txt)
                elif isinstance(item, dict):
                    league_news_list.append(str(item))

        # Squad/candidate alerts come first so they are never truncated
        news_list = squad_news_list + league_news_list

        max_idx = len(candidates) - 1
        risk_note = (competitive_context or {}).get("risk_mode_note", "")

        manager_decryption_rubric = {
            "high_rotation_or_cameo_risk": "Phrases like 'felt something in training', 'assess in the morning', 'touch and go', 'illness', 'managing his load', 'European game coming'. Action: Avoid captaincy; ensure reliable vice-captain; favor alternative candidates.",
            "cleared_solid_starter": "Phrases like 'trained fully all week', 'ready to go', 'cleared by medical team', 'no concerns'. Action: Full confidence.",
            "emergency_veto_rule": "If breaking news or injury flags reveal that any starter, squad member, or transfer target in the solver's top candidates is injured, doubtful, or benched (e.g. DOUBT_75/50/RULED_OUT or negative manager update), specify their player ID(s) in veto_player_ids to trigger an instant mathematical re-solve where they are sidelined/benched."
        }

        forced_chip = (chip_season_plan or {}).get("forced_chip")
        chip_directive = ""
        if forced_chip:
            chip_directive = (
                f"MANDATORY CHIP DIRECTIVE: The '{forced_chip.upper()}' chip has been user-forced for this gameweek. "
                f"You MUST select the candidate move corresponding to the {forced_chip.upper()} strategy. "
            )

        prompt = {
            "instruction": (
                "You are an elite Director of Football and veteran Fantasy Premier League strategist. "
                + (f"OBJECTIVE: overall rank. Your target is {eo_scope}; risk_mode is measured against them. "
                   "Mini-league standings in competitive_context are for reference only. "
                   if overall_rank_objective else "")
                +
                "Evaluate the mathematical MILP candidates, mini-league threat dynamics, Moneyball statistical metrics, "
                "breaking press conference / injury news, and recent performance history. "
                f"Select the single best move option (candidate_index: 0 to {max_idx}). "
                f"CRITICAL: The current competitive risk mode is '{risk_mode}'. {risk_note} "
                f"{chip_directive}"
                "If risk_mode is DEFEND: strongly prefer rolling, avoid hits, protect shields. "
                "If risk_mode is CHASE: actively consider high-EV Moneyball differentials (marked [MONEYBALL BUY] with high xGI and low EO%) to close the points gap to your target. "
                "If risk_mode is NEUTRAL: balance xP optimisation with risk management. "
                "When rolling_plan is present, use strategic_value_score to compare discounted net points, "
                "downside, and any chip opportunity cost. When robust_value is present it is the same "
                "score averaged over sampled forecast errors; prefer it, as the solver does. "
                "Future transfers are provisional. "
                "Only the first gameweek of the selected option is being decided now. "
                "CAPTAINCY AND EFFECTIVE OWNERSHIP (EO): "
                "- Each starter is listed with its projected points (xP) and EO. "
                f"EO here is measured over {eo_scope}, from their last known lineups, so it is an estimate. "
                "- Switching captain from A to B changes your gap to every rival by exactly B's points minus A's points, "
                "whatever their EO. EO does not change expected points; it only changes how much your rank swings. "
                "Never captain a player just because his EO is high. "
                f"- A captain_override that projects more than {tolerance:.1f} points below the solver's captain will be rejected "
                "unless the solver's captain has an injury/rotation flag (DOUBT_75/50/RULED_OUT). Leave captain_override null "
                "when you agree with the solver's captain. "
                "- Use EO only to settle close calls: in DEFEND prefer the higher-EO captain (stay with the pack); "
                "in CHASE prefer the captain the rivals above you own less (that is how you gain ground). "
                "- A vice-captain does NOT shield you from rival EO if your captain plays. "
                "- NEVER assign the captaincy to a Goalkeeper or Defender. "
                "PROJECTION TRACK RECORD: 'recent_performance' is the rolling gap between projected and actual team scores over 6-8 gameweeks (mean_bias > 0 means projections ran high). One gameweek is mostly luck, so never react to a single result. If status is PROJECTIONS_RUN_HIGH, treat small projected gains (especially those that need a hit) with extra scepticism; otherwise judge options on their merits. "
                "If breaking news or injury intelligence reveals that any starter, squad member, or transfer target is injured, doubtful, or benched (e.g. risk level DOUBT_75/50/RULED_OUT or negative press conference report), you may issue a 'veto_player_ids' (list of their player IDs) to trigger a clean re-solve without them starting. "
                "Describe a player's fitness exactly as his news record gives it: quote FPL's chance of playing, and call him "
                "ruled out only when his risk level is RULED_OUT (a 75% doubt is a doubt, not out). "
                "Provide your tactical rationale in EXACTLY two concise, impactful sentences balancing "
                "expected points (xP), injury safety from latest news, defensive shielding vs differential upside, "
                "and your competitive position. "
                "Respond in strictly valid JSON format matching the schema."
            ),
            "recent_performance": recent_performance or {},
            "manager_decryption_rubric": manager_decryption_rubric,
            "competitive_context": competitive_context or {},
            "chip_season_plan": chip_season_plan or {},
            "candidates": candidate_summaries,
            "league_threats": threats_summary,
            "breaking_news_and_injuries": news_list[:25],
            "schema": {
                "selected_candidate_index": f"int (0 to {max_idx})",
                "captain_override": "optional str (web_name of starter to captain, or null)",
                "vice_captain_override": "optional str (web_name of starter to vice-captain, or null)",
                "veto_player_ids": "optional list[int] (player IDs to veto due to late breaking news)",
                "veto_reason": "optional str",
                "rationale": "str (concise 2-sentence tactical rationale)"
            }
        }

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a professional FPL Tactical Decision Director. Output valid JSON only."},
                {"role": "user", "content": json.dumps(prompt, indent=2)}
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
        }

        parsed = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
                resp.raise_for_status()
                resp_data = resp.json()
                content_str = resp_data["choices"][0]["message"]["content"]
                cleaned_str = content_str.strip()
                if cleaned_str.startswith("```"):
                    lines = cleaned_str.splitlines()
                    if lines and lines[0].startswith("```"):
                        lines = lines[1:]
                    if lines and lines[-1].strip() == "```":
                        lines = lines[:-1]
                    cleaned_str = "\n".join(lines).strip()
                parsed = json.loads(cleaned_str)
                break
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as net_err:
                if attempt < self.max_retries:
                    sleep_time = attempt * 2
                    logger.warning(
                        f"LLM Director attempt {attempt}/{self.max_retries} failed ({net_err}). "
                        f"Retrying in {sleep_time}s..."
                    )
                    time.sleep(sleep_time)
                else:
                    logger.warning(f"LLM Director call timed out / connection failed after {self.max_retries} attempts ({net_err}). Engaging automated mathematical fallback.")
                    return self._build_fallback_decision(optimization_result, f"LLM timeout/network error: {net_err}", news_intel)
            except requests.exceptions.HTTPError as http_err:
                status_code = resp.status_code if 'resp' in locals() and resp is not None else 0
                if status_code == 400 and "temperature" in body and self._is_temperature_rejection(resp):
                    # Newer reasoning models (e.g. GPT-5/6) only accept the default temperature.
                    logger.info(f"Model {self.model} rejected custom temperature; retrying with the default.")
                    body.pop("temperature")
                    continue
                if status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    sleep_time = attempt * 2
                    logger.warning(
                        f"LLM Director attempt {attempt}/{self.max_retries} returned HTTP {status_code}. "
                        f"Retrying in {sleep_time}s..."
                    )
                    time.sleep(sleep_time)
                else:
                    logger.warning(f"LLM Director HTTP error {status_code} ({http_err}). Engaging automated mathematical fallback.")
                    return self._build_fallback_decision(optimization_result, f"LLM HTTP error: {http_err}", news_intel)
            except Exception as exc:
                logger.warning(f"LLM Director call failed ({exc}). Engaging automated mathematical fallback.")
                return self._build_fallback_decision(optimization_result, f"LLM error: {exc}", news_intel)

        if not parsed:
            return self._build_fallback_decision(optimization_result, "Empty or invalid LLM response", news_intel)

        chosen_idx = int(parsed.get("selected_candidate_index", 0))
        if chosen_idx < 0 or chosen_idx >= len(candidates):
            chosen_idx = 0
        rationale_text = str(parsed.get("rationale") or "").strip()

        captain_override = parsed.get("captain_override")
        vice_captain_override = parsed.get("vice_captain_override")
        raw_veto_ids = parsed.get("veto_player_ids") or []
        veto_player_ids = [int(pid) for pid in raw_veto_ids if str(pid).isdigit()]
        veto_reason = parsed.get("veto_reason")
        rejected_veto_ids: List[int] = []
        veto_note: Optional[str] = None
        if news_intel is not None and veto_player_ids:
            intel_map = news_intel if isinstance(news_intel, dict) else {
                item.player_id: item for item in news_intel if hasattr(item, "player_id")}
            rejected_veto_ids = [pid for pid in veto_player_ids if not veto_supported(intel_map.get(pid))]
            if rejected_veto_ids:
                veto_player_ids = [pid for pid in veto_player_ids if pid not in rejected_veto_ids]
                described = []
                for pid in rejected_veto_ids:
                    info = intel_map.get(pid)
                    described.append(f"{info.web_name} (FPL {info.chance_of_playing_next_round if info.chance_of_playing_next_round is not None else 100}%, "
                                     f"news {info.risk_level})" if info else f"player {pid} (no news on record)")
                veto_note = ("Rejected veto: " + ", ".join(described)
                             + " — FPL does not flag them and no news names them as out or 50%.")
                logger.warning(f"AI Director {veto_note}")
                if not veto_player_ids:
                    veto_reason = None
            if veto_player_ids:
                veto_reason = "News veto: " + "; ".join(
                    describe_news(intel_map[pid]) for pid in veto_player_ids) + "."

        chosen = candidates[chosen_idx].model_copy(deep=True)

        # Captain override: allowed only when it does not give up projected points without a reason.
        captain_applied: Optional[bool] = None
        captain_note: Optional[str] = None
        if captain_override and isinstance(captain_override, str):
            target_norm = captain_override.strip().lower()
            target = next((p for p in chosen.starters if p.web_name.lower() == target_norm), None)
            if target is None:
                captain_applied, captain_note = False, f"Rejected: {captain_override} is not in the starting XI."
            else:
                captain_applied, captain_note = review_captain_override(
                    chosen, target, risk_mode=risk_mode, eo=eo, flagged_ids=flagged_ids, tolerance=tolerance)
                if captain_applied and chosen.captain and chosen.captain.id != target.id:
                    gain = (target.xp - chosen.captain.xp) * (2 if chosen.active_chip == "3xc" else 1)
                    chosen.net_xp = round(chosen.net_xp + gain, 2)
                if captain_applied:
                    for s in chosen.starters:
                        s.is_captain = (s.id == target.id)
                    chosen.captain = target
            log = logger.info if captain_applied else logger.warning
            log(f"AI Director captain override '{captain_override}': {captain_note}")

        # Preserve a distinct deputy when the captain override promotes the existing one.
        vice_applied: Optional[bool] = None
        vice_note: Optional[str] = None
        vice = chosen.vice_captain
        if vice_captain_override and isinstance(vice_captain_override, str):
            target_norm = vice_captain_override.strip().lower()
            wanted = next((p for p in chosen.starters if p.web_name.lower() == target_norm), None)
            if wanted is None:
                vice_applied, vice_note = False, f"Rejected: {vice_captain_override} is not in the starting XI."
            elif wanted.is_captain:
                vice_applied, vice_note = False, f"Rejected: {wanted.web_name} is the captain."
            else:
                vice, vice_applied, vice_note = wanted, True, f"Accepted: {wanted.web_name} is vice-captain."
            if not vice_applied:
                logger.warning(f"AI Director vice-captain override '{vice_captain_override}': {vice_note}")
        if vice is None or vice.id == chosen.captain.id:
            vice = max((p for p in chosen.starters if not p.is_captain), key=lambda p: p.xp)
        for starter in chosen.starters:
            starter.is_vice_captain = starter.id == vice.id
        chosen.vice_captain = vice

        c_name = chosen.captain.web_name if chosen.captain else "Unknown"
        vc_name = chosen.vice_captain.web_name if chosen.vice_captain else "Unknown"

        if chosen.transfers_count == 0:
            tx_desc = "No transfers (Roll/Bank transfer)."
        else:
            tx_desc = ", ".join([f"{t.player_out.web_name} ➔ {t.player_in.web_name}" for t in chosen.transfers])

        if not rationale_text:
            rationale_text = (
                f"Selected {chosen.name} to maximize expected points ({chosen.net_xp} net xP). "
                f"Captaincy assigned to {c_name} to capitalize on favorable fixture metrics."
            )

        logger.info(f"AI Director decision received: {chosen.name}")
        news_alerts = self._extract_candidate_news_alerts(chosen, news_intel)

        return DecisionOutput(
            selected_candidate_index=chosen_idx,
            selected_candidate=chosen,
            chosen_move_name=chosen.name,
            transfers_description=tx_desc,
            captain_name=c_name,
            vice_captain_name=vc_name,
            projected_net_xp=chosen.net_xp,
            rationale=rationale_text,
            source="LLM_DIRECTOR",
            news_alerts=news_alerts,
            captain_override=captain_override,
            vice_captain_override=vice_captain_override,
            captain_override_applied=captain_applied,
            captain_override_note=captain_note,
            vice_captain_override_applied=vice_applied,
            vice_captain_override_note=vice_note,
            veto_player_ids=veto_player_ids,
            veto_reason=veto_reason,
            rejected_veto_ids=rejected_veto_ids,
            veto_note=veto_note,
        )

