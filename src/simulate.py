"""Season simulator: run the bot's own decision loop through a past season.

Each simulated gameweek rebuilds what the bot would have seen before the deadline
and nothing later:

* players: FPL-Core-Insights' per-gameweek FPL snapshot taken after the previous
  gameweek (prices, status, chance of playing, form, ep_next, set pieces), with
  positions and clubs from vaastav;
* fixtures: the season's schedule with results hidden from this gameweek on (the
  schedule itself is the final one, so rearranged fixtures are known early);
* forecasts: Gegenbot's points model fitted on earlier gameweeks only.

The decision path is the live one up to the solver's pick: player metrics, the
optimizer, the rolling planner and the multi-week plan, then
``optimizer_choice_index``, then the live recheck of a Bench Boost or Triple
Captain against the final lineup. Chips follow ``ENABLE_AUTO_CHIPS`` and the
threshold settings, with the season's real chip set (see ``chip_inventory``). The
LLM Director and news vetoes are not simulated. The squad, bank, purchase prices (FPL's half-profit selling rule),
free transfers (rolling up to five) and hits carry over week to week, and each
gameweek is scored on finalized points with ``src.replay.score_pick``.

Settings are the environment variables the bot already reads (``HORIZON_LENGTH``,
``DECAY_FACTOR``, ``FPL_MAX_HIT_POINTS``, ...), so each configuration runs in its own
process:

    python -m src.simulate run --season 2025-26 --set FPL_MAX_HIT_POINTS=4
    python -m src.simulate grid --season 2024-25 --season 2025-26   # standard comparison
    python -m src.simulate grid --grid chips                          # chip thresholds
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

SEASONS = ("2024-25", "2025-26")
START_GW = 3  # the points model needs finished gameweeks to fit on
MAX_FREE_TRANSFERS = 5
BUDGET = 1000  # tenths of £1m


def _none(value):
    if value is None:
        return None
    try:
        if isinstance(value, float) and math.isnan(value):
            return None
    except TypeError:
        pass
    return value.item() if hasattr(value, "item") else value


def chip_inventory(season: str) -> List[Dict[str, Any]]:
    """The chips a manager held, in the shape of FPL's my-team ``chips`` list.

    2024-25: a Wildcard for each half, one Free Hit, Bench Boost and Triple Captain.
    From 2025-26: two of each, one per half (GW1-19, GW20-38).
    """
    halves = ((1, 19), (20, 38))
    if int(season[:4]) >= 2025:
        spans = [(name, half) for name in ("wildcard", "freehit", "bboost", "3xc") for half in halves]
    else:
        spans = [("wildcard", half) for half in halves] + [(name, (1, 38)) for name in ("freehit", "bboost", "3xc")]
    return [{"name": name, "start_event": start, "stop_event": stop, "status_for_entry": "available",
             "played_by_entry": []} for name, (start, stop) in spans]


def play_chip(inventory: List[Dict[str, Any]], chip: str, gw: int) -> None:
    """Spend the instance of ``chip`` whose window holds ``gw`` (the one expiring first)."""
    held = [c for c in inventory if c["name"] == chip and c["status_for_entry"] == "available"
            and c["start_event"] <= gw <= c["stop_event"]]
    if not held:
        raise ValueError(f"{chip} is not available in GW{gw}")
    spent = min(held, key=lambda c: c["stop_event"])
    spent.update(status_for_entry="played", played_by_entry=[gw])


def sell_price(bought: int, now: int) -> int:
    """FPL selling price in tenths: half of any rise (rounded down), all of any fall."""
    return now if now <= bought else bought + (now - bought) // 2


class SeasonData:
    """Pre-deadline views of one past season."""

    def __init__(self, state_dir: Path, season: str):
        from src.learning import data

        self.season = season
        full = f"{season[:4]}-{int(season[:4]) + 1}"
        vaastav = Path(state_dir) / "vaastav" / season
        insights = Path(state_dir) / "core_insights_history"
        data.download_vaastav([season], Path(state_dir) / "vaastav")
        data.download_core_insights([season], insights)
        merged = pd.read_csv(vaastav / "merged_gw.csv", low_memory=False)
        teams = pd.read_csv(vaastav / "teams.csv")
        self.teams = [{"id": int(t.id), "name": t.name, "short_name": t.short_name,
                       "strength": int(t.strength) if pd.notna(t.strength) else 3}
                      for t in teams.itertuples()]
        team_ids = dict(zip(teams["name"], teams["id"]))
        merged = merged.loc[merged["position"].isin(data.POSITIONS)].copy()
        merged["element_type"] = merged["position"].map(data.POSITIONS)
        merged["team_id"] = merged["team"].map(team_ids)
        merged["round"] = merged["round"].astype(int)
        self.clubs = merged[["element", "round", "element_type", "team_id"]].drop_duplicates(["element", "round"])
        self.names = merged.groupby("element")["name"].last()
        self.history = data.convert_vaastav(pd.read_csv(vaastav / "merged_gw.csv", low_memory=False), teams)
        self.actuals = merged.groupby(["round", "element"]).agg(
            points=("total_points", "sum"), minutes=("minutes", "sum"),
            cards=("yellow_cards", "sum")).reset_index()
        fixtures = pd.read_csv(vaastav / "fixtures.csv").dropna(subset=["event"])
        fixtures["event"] = fixtures["event"].astype(int)
        self.fixture_rows = fixtures
        kickoff = pd.to_datetime(fixtures["kickoff_time"], utc=True)
        self.deadlines = (fixtures.assign(kickoff=kickoff).groupby("event")["kickoff"].min()
                          - pd.Timedelta(minutes=90))
        self.snapshots = pd.read_csv(insights / full / "playerstats.csv", low_memory=False)
        from src.engine import fixture_risk

        final = [{"id": int(f.id), "event": int(f.event), "team_h": int(f.team_h), "team_a": int(f.team_a)}
                 for f in fixtures.itertuples()]
        self.moved = fixture_risk.moved_matches(final)
        self.state_dir = Path(state_dir)
        self._risk = None

    def risk(self):
        """Blank/double risk fitted only on seasons before this one (no foresight)."""
        if self._risk is None:
            from src.engine import fixture_risk

            earlier = sorted(p.name for p in (self.state_dir / "vaastav").iterdir()
                             if p.is_dir() and p.name < self.season)
            model = fixture_risk.fit_from_vaastav(self.state_dir / "vaastav", earlier)
            self._risk = {"model": model, "strengths": {t["id"]: t["strength"] for t in self.teams}}
        return self._risk

    @property
    def last_gameweek(self) -> int:
        """The last gameweek with results in the archive (it lags during a season)."""
        return int(self.actuals["round"].max())

    def bootstrap(self, gw: int) -> Dict[str, Any]:
        state = self.snapshots.loc[self.snapshots["gw"] == gw - 1].drop_duplicates("id", keep="last")
        clubs = self.clubs.loc[self.clubs["round"] <= gw].sort_values("round").groupby("element").last()
        elements = []
        for row in state.to_dict("records"):
            pid = int(row["id"])
            if row.get("status") == "a" and row.get("chance_of_playing_next_round") == 0:
                row["chance_of_playing_next_round"] = None  # archive artefact; FPL leaves it blank
            if pid not in clubs.index:
                continue  # never registered to a club yet
            club = clubs.loc[pid]
            elements.append({
                "id": pid, "web_name": _none(row.get("web_name")) or str(self.names.get(pid, pid)),
                "element_type": int(club["element_type"]), "team": int(club["team_id"]),
                # FPL's API (and the metrics code) count prices in tenths; the snapshots use £m.
                "now_cost": int(round(float(row["now_cost"]) * 10)),
                **{key: _none(row.get(key)) for key in (
                    "form", "points_per_game", "ep_next", "status", "chance_of_playing_next_round",
                    "selected_by_percent", "total_points", "minutes", "transfers_in_event", "transfers_out_event",
                    "penalties_order", "corners_and_indirect_freekicks_order", "direct_freekicks_order", "news")},
            })
        events = [{"id": int(event), "deadline_time": deadline.isoformat().replace("+00:00", "Z"),
                   "finished": event < gw, "data_checked": event < gw, "is_next": event == gw,
                   "is_current": event == gw - 1} for event, deadline in self.deadlines.items()]
        return {"elements": elements, "teams": self.teams, "events": events}

    def fixtures(self, gw: int) -> List[Dict[str, Any]]:
        out = []
        for f in self.fixture_rows.to_dict("records"):
            done = f["event"] < gw
            out.append({"id": int(f["id"]), "event": int(f["event"]), "team_h": int(f["team_h"]),
                        "team_a": int(f["team_a"]), "kickoff_time": f["kickoff_time"], "finished": done,
                        "team_h_difficulty": int(f["team_h_difficulty"]),
                        "team_a_difficulty": int(f["team_a_difficulty"]),
                        "team_h_score": _none(f.get("team_h_score")) if done else None,
                        "team_a_score": _none(f.get("team_a_score")) if done else None})
        if os.getenv("SIM_SCHEDULE", "known") == "known":
            from src.engine.fixture_risk import known_schedule

            out = known_schedule(out, gw, self.moved)
        return out

    def outcomes(self, gw: int, ids) -> Dict[int, Dict[str, int]]:
        week = self.actuals.loc[self.actuals["round"] == gw].set_index("element")
        return {pid: {"points": int(week.at[pid, "points"]) if pid in week.index else 0,
                      "minutes": int(week.at[pid, "minutes"]) if pid in week.index else 0,
                      "cards": int(week.at[pid, "cards"]) if pid in week.index else 0} for pid in ids}


def _players(data: SeasonData, gw: int, source: str):
    from src.engine import points_model as pm
    from src.engine.metrics import calculate_player_metrics

    bootstrap, fixtures = data.bootstrap(gw), data.fixtures(gw)
    history = data.history.loc[data.history["gw"] < gw]
    horizon = max(1, int(os.getenv("HORIZON_LENGTH", "3")))
    config = pm.active_config(Path(os.getenv("STATE_DIR", "data")) / "model_config")
    model = pm.forecast_players(bootstrap, history, fixtures, gw, horizon, config=config)
    players = calculate_player_metrics(bootstrap, fixtures, current_event=gw, odds_data={},
                                       schedule_complete=True, model_forecasts=model, next_gw_source=source)
    return players, fixtures


def _lineup_chip(optimizer, result, chosen, planner, recommended, gw):
    """The live recheck of a Bench Boost or Triple Captain against the final lineup (src.main)."""
    active = chosen.active_chip
    lineup_chip = active or (recommended if planner is None else None)
    if lineup_chip not in ("bboost", "3xc"):
        return active
    baseline = chosen.model_copy(deep=True)
    if active == "bboost":
        baseline.net_xp -= sum(p.xp for p in baseline.bench)
    elif active == "3xc":
        baseline.net_xp -= baseline.captain.xp
    if lineup_chip == "bboost":
        evaluation = optimizer.evaluate_bench_boost(
            baseline, min_bench_xp=float(os.getenv("BENCH_BOOST_MIN_BENCH_XP", "16.0")), current_gw=gw)
    else:
        evaluation = optimizer.evaluate_triple_captain(
            baseline, min_captain_xp=float(os.getenv("TRIPLE_CAPTAIN_MIN_XP", "11.5")), current_gw=gw)
    planned = planner is not None and bool(
        (result.chip_evaluation.evaluations[lineup_chip].opportunity or {}).get("planned"))
    active = lineup_chip if evaluation.threshold_met or planned else None
    if active and planner is not None:
        ordinary = max(c.strategic_value_score for c in result.candidates if not c.active_chip)
        chosen.net_xp = evaluation.projected_xp
        opportunity = result.chip_evaluation.evaluations[lineup_chip].opportunity or {}
        planner.record(chosen, opportunity_cost=opportunity.get("best_later_gain") or 0.0)
        if chosen.strategic_value_score - ordinary <= 0:
            active = None
    chosen.active_chip = active
    chosen.net_xp = evaluation.projected_xp if active else round(baseline.net_xp, 2)
    return active


def _decide(players, fixtures, gw, squad, bank, free, selling, hit_cap, inventory=(), risk=None):
    """The live decision path up to the solver's pick (see run_pipeline in src.main)."""
    from src.chips import available_chips
    from src.engine.horizon import add_horizon_candidate
    from src.engine.optimizer import FPLOptimizer, optimizer_choice_index
    from src.engine import sampling
    from src.engine.strategy import RollingPlanner

    optimizer = FPLOptimizer(players)
    scheduled = {f["event"] for f in fixtures if not f["finished"]}
    weeks = [gw]
    for week in range(gw + 1, gw + min(4, optimizer.horizon_length)):
        if week not in scheduled:
            break
        weeks.append(week)
    planner = None
    if len(weeks) > 1 or gw >= 38:  # GW38: let the chip plan spend what is left
        planner = RollingPlanner(optimizer, gw, weeks, squad, bank, free, selling_prices=selling,
                                 max_hit_points=hit_cap, fixtures=fixtures, fixture_risk=risk)
    chips_on = os.getenv("ENABLE_AUTO_CHIPS", "false").lower() in ("true", "1", "yes")
    eligible = available_chips(gw, list(inventory)) if chips_on else []
    result = optimizer.optimize(current_squad_ids=squad, bank_m=bank, free_transfers=free,
                                selling_prices=selling, current_gw=gw, evaluate_chips=bool(eligible),
                                available_chips=eligible,
                                include_chip_candidates=planner is None and bool(eligible),
                                rolling_strategy=planner is not None)
    if planner is not None and os.getenv("MULTI_PERIOD_PLAN", "true").lower() in ("true", "1", "yes"):
        try:
            add_horizon_candidate(optimizer, planner, result, current_squad_ids=squad, bank_m=bank,
                                  free_transfers=free, selling_prices=selling)
        except Exception as exc:
            logger.warning("GW%s multi-week plan failed (%s)", gw, exc)
    if planner is not None:
        planner.annotate(result, list(inventory), bool(eligible))
        sampling.apply(planner, result)
    # The live executor refuses anything above the hit cap.
    result.candidates = [c for c in result.candidates if c.hit_cost <= hit_cap] or result.candidates[:1]
    chosen = result.candidates[optimizer_choice_index(result)].model_copy(deep=True)
    recommended = result.chip_evaluation.recommended_chip if result.chip_evaluation else None
    chip = _lineup_chip(optimizer, result, chosen, planner, recommended, gw) if eligible else None
    if chip and chip not in eligible:
        raise RuntimeError(f"GW{gw}: chose unavailable chip {chip}")
    chosen.active_chip = chip
    if planner is not None and chosen.rolling_plan is not None:
        later = (chosen.rolling_plan or {}).get("chip_opportunity_cost", 0.0) if chip else 0.0
        planner.record(chosen, opportunity_cost=later)
    return optimizer, chosen


def simulate(data: SeasonData, source: str = "model", start_gw: int = START_GW,
             end_gw: Optional[int] = None) -> Dict[str, Any]:
    from src.replay import score_pick

    hit_cap = max(0, int(os.getenv("FPL_MAX_HIT_POINTS", "0")))
    if end_gw is not None and end_gw > data.last_gameweek:
        raise ValueError(f"{data.season} has results only up to GW{data.last_gameweek}")
    end_gw = end_gw or data.last_gameweek
    squad, bank, free, bought, rounds = None, 0, 1, {}, []
    inventory = chip_inventory(data.season)
    started = time.monotonic()
    for gw in range(start_gw, end_gw + 1):
        players, fixtures = _players(data, gw, source)
        price = dict(zip(players["id"], players["now_cost"].astype(int)))
        if squad is None:
            from src.engine.optimizer import FPLOptimizer

            squad = FPLOptimizer(players).select_initial_squad(budget_m=BUDGET / 10)
            bought = {pid: price[pid] for pid in squad}
            bank = BUDGET - sum(bought.values())
        # Players who left the game are sold at their last price.
        squad = [pid for pid in squad if pid in price] + [pid for pid in squad if pid not in price]
        selling = {pid: sell_price(bought[pid], price.get(pid, bought[pid])) / 10 for pid in squad}
        risk = data.risk() if os.getenv("FIXTURE_RISK", "true").lower() in ("true", "1", "yes") else None
        optimizer, chosen = _decide(players, fixtures, gw, squad, bank / 10, free, selling, hit_cap, inventory,
                                    risk=risk)
        chip = chosen.active_chip
        if chip:
            play_chip(inventory, chip, gw)
        incoming = [t.player_in.id for t in chosen.transfers]
        outgoing = [t.player_out.id for t in chosen.transfers]
        picked = [p.id for p in chosen.starters + chosen.bench]
        if chip == "freehit":
            # One week only: the squad, bank and prices revert; saved transfers are kept.
            hits, free = 0, min(MAX_FREE_TRANSFERS, free + 1)
        else:
            bank += sum(round(selling[p] * 10) for p in outgoing) - sum(price[p] for p in incoming)
            for pid in outgoing:
                bought.pop(pid, None)
            for pid in incoming:
                bought[pid] = price[pid]
            squad = picked
            if chip == "wildcard":  # unlimited free transfers; saved ones are kept
                hits, free = 0, min(MAX_FREE_TRANSFERS, free + 1)
            else:
                hits = 4 * max(0, len(incoming) - free)
                free = min(MAX_FREE_TRANSFERS, max(0, free - len(incoming)) + 1)
        pick = {"starters": [[p.id, p.element_type] for p in chosen.starters],
                "bench": [[p.id, p.element_type] for p in chosen.bench],
                "captain": chosen.captain.id, "vice": chosen.vice_captain.id, "chip": chip, "hit": hits}
        points = score_pick(pick, data.outcomes(gw, picked))
        captain = data.outcomes(gw, [chosen.captain.id])[chosen.captain.id]["points"]
        rounds.append({"gameweek": gw, "points": points, "hit": hits, "transfers": len(incoming), "chip": chip,
                       "free_after": free, "bank": bank / 10, "projected": round(chosen.net_xp, 2),
                       "captain": chosen.captain.web_name, "captain_points": captain})
        logger.info("%s GW%s: %s pts (%s transfers, -%s%s) captain %s %s, bank %.1f", data.season, gw, points,
                    len(incoming), hits, f", {chip.upper()}" if chip else "", chosen.captain.web_name, captain, bank / 10)
    return {"season": data.season, "source": source, "start_gw": start_gw, "end_gw": end_gw,
            "total_points": sum(r["points"] for r in rounds), "hits": sum(r["hit"] for r in rounds),
            "transfers": sum(r["transfers"] for r in rounds),
            "captain_points": sum(r["captain_points"] for r in rounds),
            "chips": [[r["chip"], r["gameweek"], r["points"]] for r in rounds if r["chip"]],
            "seconds": round(time.monotonic() - started), "rounds": rounds}


# The standard comparison: each line changes one thing from the live defaults.
GRID = {
    "live defaults": {},
    "forecast ep_next": {"source": "ep_next"},
    "hit cap 4": {"FPL_MAX_HIT_POINTS": "4"},
    "hit cap 8": {"FPL_MAX_HIT_POINTS": "8"},
    "horizon 1": {"HORIZON_LENGTH": "1"},
    "horizon 5": {"HORIZON_LENGTH": "5"},
    "decay 0.7": {"DECAY_FACTOR": "0.7"},
    "decay 1.0": {"DECAY_FACTOR": "1.0"},
    "roll bonus 0": {"ROLLING_BONUS_XP": "0"},
    "roll bonus 3": {"ROLLING_BONUS_XP": "3"},
    "bench weight 0.25": {"BENCH_WEIGHT_FACTOR": "0.25"},
    "no multi-week plan": {"MULTI_PERIOD_PLAN": "false"},
}
# Chip settings: each line changes one threshold from the live values.
CHIP_GRID = {
    "live defaults": {},
    "no chips": {"ENABLE_AUTO_CHIPS": "false"},
    "wildcard gain 12": {"WILDCARD_MIN_XP_GAIN": "12"},
    "wildcard gain 25": {"WILDCARD_MIN_XP_GAIN": "25"},
    "free hit gain 10": {"FREE_HIT_MIN_XP_GAIN": "10"},
    "free hit gain 20": {"FREE_HIT_MIN_XP_GAIN": "20"},
    "bench boost 12": {"BENCH_BOOST_MIN_BENCH_XP": "12"},
    "bench boost 20": {"BENCH_BOOST_MIN_BENCH_XP": "20"},
    "triple captain 9": {"TRIPLE_CAPTAIN_MIN_XP": "9"},
    "triple captain 14": {"TRIPLE_CAPTAIN_MIN_XP": "14"},
}
# Season-long chip plan (src.engine.chipplan) against the thresholds it replaces.
PLAN_GRID = {
    "thresholds only": {"CHIP_PLAN": "false"},
    "chip plan": {},
    "plan discount 0.7": {"CHIP_PLAN_DISCOUNT": "0.7"},
    "plan discount 1.0": {"CHIP_PLAN_DISCOUNT": "1.0"},
    "plan spread 0": {"CHIP_PLAN_SPREAD": "0"},
    "plan spread 0.5": {"CHIP_PLAN_SPREAD": "0.5"},
}
# Sampled projections (src.engine.sampling) against the single forecast.
SAMPLE_GRID = {
    "single forecast": {},
    "sampled 20 sigma 0.2": {"SAMPLED_PROJECTIONS": "20"},
    "sampled 20 sigma 0.35": {"SAMPLED_PROJECTIONS": "20", "SAMPLE_SIGMA": "0.35"},
    "sampled 20 vote": {"SAMPLED_PROJECTIONS": "20", "SAMPLE_CHOICE": "vote"},
}
# Blank/double foresight: the final schedule (perfect foresight), the list as it
# was known at each deadline, and that list plus predicted blanks and doubles.
FIXTURE_GRID = {
    "final schedule": {"SIM_SCHEDULE": "final", "FIXTURE_RISK": "false"},
    "known schedule": {"FIXTURE_RISK": "false"},
    "known + predicted": {},
    "known, thresholds only": {"FIXTURE_RISK": "false", "CHIP_PLAN": "false"},
}
# Chance per week that an unforeseen Wildcard/Free Hit opportunity arises.
EVENT_GRID = {
    "event rate 0.1": {},
    "event rate 0.05": {"CHIP_PLAN_EVENT_RATE": "0.05"},
    "event rate 0.2": {"CHIP_PLAN_EVENT_RATE": "0.2"},
}
GRIDS = {"settings": GRID, "chips": CHIP_GRID, "chipplan": PLAN_GRID, "sampling": SAMPLE_GRID,
         "fixtures": FIXTURE_GRID, "events": EVENT_GRID}
# Live solver settings that are not in the environment of a fresh process.
LIVE_ENV = {"DECAY_FACTOR": "0.85", "HORIZON_LENGTH": "3", "BENCH_WEIGHT_FACTOR": "0.10",
            "HIT_MIN_NET_XP_GAIN": "5.0", "ROLLING_BONUS_XP": "1.5", "FPL_MAX_HIT_POINTS": "0",
            "MULTI_PERIOD_PLAN": "true", "MULTI_PERIOD_TIME_LIMIT": "30",
            "ENABLE_AUTO_CHIPS": "true", "WILDCARD_MIN_XP_GAIN": "18.0", "FREE_HIT_MIN_XP_GAIN": "14.0",
            "BENCH_BOOST_MIN_BENCH_XP": "16.0", "TRIPLE_CAPTAIN_MIN_XP": "11.5",
            "CHIP_PLAN": "true", "CHIP_PLAN_DISCOUNT": "0.7", "CHIP_PLAN_SPREAD": "0.25", "CHIP_PLAN_EVENT_RATE": "0.1",
            "SAMPLED_PROJECTIONS": "0", "SAMPLE_SIGMA": "0.2", "SAMPLE_CHOICE": "mean",
            "SIM_SCHEDULE": "known", "FIXTURE_RISK": "true",
            "TARGET_WILDCARD_GW": "", "TARGET_FREE_HIT_GW": "", "TARGET_BENCH_BOOST_GW": "",
            "TARGET_TRIPLE_CAPTAIN_GW": ""}


def _run_one(args):
    name, season, settings, state_dir, out_dir = args
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    for noisy in ("src.engine", "src.data_fetcher", "src.odds_tracker", "src.price_tracker"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = dict(settings)
    source = settings.pop("source", "model")
    env = {**LIVE_ENV, **settings}
    os.environ.update({**env, "STATE_DIR": str(state_dir)})
    path = Path(out_dir) / f"{season}__{name.replace(' ', '_')}.json"
    if path.exists():
        done = json.loads(path.read_text())
        if done.get("env") == {**env, "source": source}:  # reuse only an identical configuration
            return done
    result = simulate(SeasonData(state_dir, season), source=source)
    result.update(name=name, settings={**settings, "source": source}, env={**env, "source": source})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    return result


def summarize(results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = pd.DataFrame([{"config": r["name"], "season": r["season"], "points": r["total_points"],
                          "hits": r["hits"], "transfers": r["transfers"]} for r in results])
    table = rows.pivot_table(index="config", columns="season", values="points")
    table["total"] = table.sum(axis=1)
    if "live defaults" in table.index:
        table["vs live"] = table["total"] - table.loc["live defaults", "total"]
    hits = rows.groupby("config")[["hits", "transfers"]].sum()
    return table.join(hits).sort_values("total", ascending=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "grid"))
    parser.add_argument("--season", action="append", help="e.g. 2025-26 (repeatable)")
    parser.add_argument("--set", action="append", default=[], help="NAME=VALUE setting (run only)")
    parser.add_argument("--source", default="model", help="next-gameweek forecast: model or ep_next (run only)")
    parser.add_argument("--end-gw", type=int)
    parser.add_argument("--grid", choices=sorted(GRIDS), default="settings", help="which comparison (grid only)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--state-dir", type=Path, default=Path(os.getenv("STATE_DIR", "data")))
    parser.add_argument("--out", type=Path, default=Path("logs/simulations"))
    args = parser.parse_args()
    seasons = args.season or list(SEASONS)
    if args.command == "run":
        os.environ.update({**LIVE_ENV, **dict(item.split("=", 1) for item in args.set)})
        for season in seasons:
            result = simulate(SeasonData(args.state_dir, season), source=args.source, end_gw=args.end_gw)
            print(json.dumps({k: v for k, v in result.items() if k != "rounds"}))
        return
    out = args.out if args.grid == "settings" else args.out / args.grid
    jobs = [(name, season, settings, args.state_dir, out) for name, settings in GRIDS[args.grid].items()
            for season in seasons]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run_one, jobs))
    table = summarize(results)
    print(table.to_string())
    (out / "summary.txt").write_text(table.to_string() + "\n")


if __name__ == "__main__":
    main()
