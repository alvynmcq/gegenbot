"""Pre-deadline features for one gameweek.

``build_week`` sees only history rows from earlier gameweeks plus a roster of
facts known before the deadline (who is in which team, the fixtures, FPL's
ep_next, price, availability and set-piece duties). Nothing from the target
week's matches can reach a feature; tests/test_learning.py checks this by
scrambling every later row.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.engine import points_model as pm
from src.learning.data import STATUS_CODES, availability

FIRST_TRAINING_GW = 2  # the points-model features need one finished week
ROSTER_COLUMNS = ("element", "element_type", "team_id", "ep_next", "price", "chance_of_playing",
                  "penalties_order", "corners_order", "direct_freekicks_order",
                  "status_code", "selected_by", "net_transfers", "review_xp", "review_xmins")
FEATURES = (
    "element_type", "gw", "price", "ep_next", "chance_of_playing",
    "penalties_order", "corners_order", "direct_freekicks_order",
    "pm_xp", "p_play", "p60", "emin", "xg_p90", "xa_p90", "bonus_p90", "dc_p90", "saves_p90",
    "n_fixtures", "home_share", "opp_attack", "opp_defence", "own_attack", "own_defence",
    "mins_last1", "mins_avg3", "mins_avg6", "starts_avg3", "played_share6",
    "pts_last1", "form4", "ppg", "season_minutes",
    "status_code", "selected_by", "net_transfers",
    # Missing (NaN) before FPL Review exports were archived; LightGBM learns from the rest.
    "review_xp", "review_xmins",
)


def _recent(played: pd.DataFrame, n: int) -> pd.DataFrame:
    return played.groupby("element").tail(n).groupby("element")


def build_week(history: pd.DataFrame, fixtures: List[Dict[str, Any]], gw: int, roster: pd.DataFrame,
               config: pm.ModelConfig) -> pd.DataFrame:
    """One feature row per roster player for gameweek ``gw``."""
    prior = history.loc[history["gw"] < gw]
    if prior.loc[prior["matches"] > 0].empty or roster.empty:
        return pd.DataFrame(columns=["element", *FEATURES])
    state = pm.fit(prior, gw, config)
    league = state.league_goals

    by_team: Dict[int, List[tuple]] = {}
    for fixture in fixtures:
        if fixture.get("event") == gw:
            by_team.setdefault(int(fixture["team_h"]), []).append((int(fixture["team_a"]), True))
            by_team.setdefault(int(fixture["team_a"]), []).append((int(fixture["team_h"]), False))

    played = prior.loc[prior["matches"] > 0].sort_values("gw").copy()
    played["per_match_minutes"] = played["minutes"] / played["matches"]
    played["start_rate"] = played["starts"] / played["matches"]
    played["appeared"] = (played["minutes"] > 0).astype(float)
    last = played.groupby("element").last()
    recent3, recent6 = _recent(played, 3), _recent(played, 6)
    form_rows = played.loc[played["gw"] >= gw - 4].groupby("element")
    season = played.groupby("element")
    appearances = season["appeared"].sum()

    out = roster.loc[:, list(ROSTER_COLUMNS)].copy()
    out["gw"] = gw
    ids = out["element"]
    out["mins_last1"] = ids.map(last["per_match_minutes"])
    out["pts_last1"] = ids.map(last["total_points"])
    out["mins_avg3"] = ids.map(recent3["per_match_minutes"].mean())
    out["mins_avg6"] = ids.map(recent6["per_match_minutes"].mean())
    out["starts_avg3"] = ids.map(recent3["start_rate"].mean())
    out["played_share6"] = ids.map(recent6["appeared"].mean())
    out["form4"] = ids.map(form_rows["total_points"].mean())
    out["ppg"] = ids.map(season["total_points"].sum() / appearances.replace(0, np.nan))
    out["season_minutes"] = ids.map(season["minutes"].sum())

    players = state.players
    for name, column in (("p_play", "p_play"), ("p60", "p60"), ("emin", "emin"),
                         ("xg_p90", "expected_goals_p90"), ("xa_p90", "expected_assists_p90"),
                         ("bonus_p90", "bonus_p90"), ("dc_p90", "defensive_contribution_p90"),
                         ("saves_p90", "saves_p90")):
        out[name] = ids.map(players[column])

    rows = []
    for element, element_type, team in zip(out["element"], out["element_type"], out["team_id"]):
        games = by_team.get(int(team), [])
        if not games:
            rows.append((0.0, 0, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        xp = sum(pm.fixture_points(state, int(element), opp, home, 1.0, int(element_type), int(team))
                 for opp, home in games)
        rows.append((
            xp, len(games), sum(home for _, home in games) / len(games),
            np.mean([state.team_attack.get(opp, league) for opp, _ in games]) / league,
            np.mean([state.team_defence.get(opp, league) for opp, _ in games]) / league,
            state.team_attack.get(int(team), league) / league,
            state.team_defence.get(int(team), league) / league,
        ))
    fixture_cols = ["pm_xp", "n_fixtures", "home_share", "opp_attack", "opp_defence", "own_attack", "own_defence"]
    out[fixture_cols] = pd.DataFrame(rows, index=out.index, columns=fixture_cols)
    return out[["element", *FEATURES]].astype({c: float for c in FEATURES})


def training_roster(history: pd.DataFrame, gw: int) -> pd.DataFrame:
    """Players with a fixture in ``gw`` and the facts that were known before its deadline."""
    week = history.loc[(history["gw"] == gw) & (history["matches"] > 0)]
    previous_value = (history.loc[history["gw"] < gw].sort_values("gw")
                      .dropna(subset=["value"]).groupby("element")["value"].last())
    roster = pd.DataFrame({
        "element": week["element"].values,
        "element_type": week["element_type"].values,
        "team_id": week["team_id"].values,
        "ep_next": week["ep"].values,
        # A price frozen at the deadline if we have one, else last week's archived price.
        "price": week["price"].combine_first(week["element"].map(previous_value)).values,
        **{c: week[c].values for c in ("chance_of_playing", "penalties_order", "corners_order",
                                       "direct_freekicks_order", "status_code", "selected_by",
                                       "net_transfers", "review_xp", "review_xmins")},
    })
    return roster


def season_frame(season: Dict[str, Any], config: pm.ModelConfig,
                 gameweeks: Optional[List[int]] = None) -> pd.DataFrame:
    """Features plus targets (points, minutes) for every finished week of one season."""
    history = season["history"]
    weeks = gameweeks or sorted(int(g) for g in history["gw"].unique() if g >= FIRST_TRAINING_GW)
    frames = []
    for gw in weeks:
        features = build_week(history, season["fixtures"], gw, training_roster(history, gw), config)
        if features.empty:
            continue
        target = history.loc[history["gw"] == gw].set_index("element")
        features["points"] = features["element"].map(target["total_points"]).astype(float)
        features["minutes"] = features["element"].map(target["minutes"]).astype(float)
        features["season"] = season["name"]
        frames.append(features)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def live_roster(bootstrap: Dict[str, Any], review: Optional[Dict[int, tuple]] = None) -> pd.DataFrame:
    """The same roster facts, read from bootstrap-static before the deadline.

    ``review`` is FPL Review's (points, minutes) for the gameweek, from a fresh export.
    """
    review = review or {}
    def number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    rows = [{
        "element": e["id"], "element_type": e["element_type"], "team_id": e["team"],
        "ep_next": number(e.get("ep_next")), "price": number(e.get("now_cost")) / 10,
        "chance_of_playing": availability(e.get("status"), e.get("chance_of_playing_next_round")),
        "penalties_order": number(e.get("penalties_order")),
        "corners_order": number(e.get("corners_and_indirect_freekicks_order")),
        "direct_freekicks_order": number(e.get("direct_freekicks_order")),
        "status_code": STATUS_CODES.get(e.get("status"), np.nan),
        "selected_by": number(e.get("selected_by_percent")),
        "net_transfers": number(e.get("transfers_in_event")) - number(e.get("transfers_out_event")),
        "review_xp": number(review.get(e["id"], (None, None))[0]),
        "review_xmins": number(review.get(e["id"], (None, None))[1]),
    } for e in bootstrap.get("elements", []) if e.get("element_type") in (1, 2, 3, 4) and e.get("team")]
    return pd.DataFrame(rows, columns=list(ROSTER_COLUMNS))
