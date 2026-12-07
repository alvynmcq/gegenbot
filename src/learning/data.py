"""Gameweek-by-gameweek player history for the learned forecast model.

Every season becomes one DataFrame with a row per player per gameweek:
the points model's history columns, ``total_points`` (the target), and the
pre-deadline facts available for that week:

* ``ep`` - FPL's expected points for the week, from replay snapshots frozen before
  the deadline. vaastav's ``xP`` column is NOT used by default: it correlates
  0.72-0.83 with the week's actual points (pre-deadline ep_next: ~0.48), and is
  zero for whole runs of weeks, so it was recorded after the matches.
  ``LEARNING_USE_ARCHIVE_XP=true`` uses it anyway; ``xp_agreement`` keeps checking.
* ``value`` - price in £m as vaastav recorded it for the week (used one week later).
* ``price``, ``chance_of_playing``, set-piece orders, status, ownership and net
  transfers - from replay snapshots, and for 2024-25 onwards from FPL-Core-Insights'
  per-gameweek FPL snapshots (``core_insights_facts``). Its row for gameweek N is
  FPL's state after N's matches and before the next deadline, so it is used as the
  pre-deadline facts for N+1. Checked against our own frozen snapshots: its ep_next
  matches ours exactly, and it correlates ~0.5 with the next week's points like a
  genuine pre-deadline forecast, not ~0.75 like data recorded after the matches.

Past seasons come from vaastav/Fantasy-Premier-League. The current season comes
from FPL's own ``event/{gw}/live`` feeds (cached by the pipeline), with vaastav and
snapshot facts merged in.
"""
from __future__ import annotations

import io
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import requests

from src.engine import points_model as pm

logger = logging.getLogger(__name__)

VAASTAV = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
# Earlier seasons lack xG/xA (2022-23 only has it from mid-season) or starts.
PAST_SEASONS = ("2023-24", "2024-25", "2025-26")
VAASTAV_FILES = ("gws/merged_gw.csv", "teams.csv", "fixtures.csv")
POSITIONS = {"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
KNOWN_COLUMNS = ("price", "chance_of_playing", "penalties_order", "corners_order", "direct_freekicks_order",
                 "status_code", "selected_by", "net_transfers",
                 # FPL Review's pre-deadline points and minutes, from its archived exports (2026-27 GW15 on).
                 "review_xp", "review_xmins")
CORE_INSIGHTS = "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data"
CORE_INSIGHTS_PATHS = ("{season}/playerstats.csv", "{season}/playerstats/playerstats.csv")
# FPL status codes: available, doubtful, injured, suspended, unavailable (left), not in squad.
STATUS_CODES = {"a": 0, "d": 1, "i": 2, "s": 3, "u": 4, "n": 5}
COLUMNS = (*pm.HISTORY_COLUMNS, "total_points", "value", "ep", *KNOWN_COLUMNS)


def vaastav_name(season: str) -> str:
    """'2026-2027' -> '2026-27'."""
    return f"{season[:4]}-{season[-2:]}"


def download_vaastav(seasons: Iterable[str], root: Path, refresh: Iterable[str] = ()) -> None:
    """Fetch merged_gw, teams and fixtures per season; finished seasons are fetched once."""
    refresh = set(refresh)
    for season in seasons:
        folder = Path(root) / season
        for name in VAASTAV_FILES:
            path = folder / Path(name).name
            if path.exists() and season not in refresh:
                continue
            response = requests.get(f"{VAASTAV}/{season}/{name}", timeout=120)
            if response.status_code == 404 and season in refresh:
                logger.info("vaastav has no %s for %s yet", name, season)
                continue
            response.raise_for_status()
            folder.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(response.content)
            tmp.replace(path)


def _numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors="coerce") if column in df else 0.0
        df[column] = df[column].fillna(0.0)
    return df


def convert_vaastav(merged: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """vaastav rows (one per player per fixture) to one row per player per gameweek."""
    team_ids = dict(zip(teams["name"], teams["id"]))
    df = merged.loc[merged["position"].isin(POSITIONS)].copy()
    df["element_type"] = df["position"].map(POSITIONS)
    df["team_id"] = df["team"].map(team_ids)
    if df["team_id"].isna().any():
        raise ValueError(f"Unknown teams: {sorted(df.loc[df['team_id'].isna(), 'team'].unique())}")
    df["gw"] = df["round"].astype(int)
    df["matches"] = 1
    summed = ["matches", "minutes", "starts", "expected_goals_conceded", *pm.RATE_COLUMNS, "total_points"]
    df = _numeric(df, summed)
    df["value"] = pd.to_numeric(df["value"], errors="coerce") / 10
    use_xp = os.getenv("LEARNING_USE_ARCHIVE_XP", "false").lower() in ("true", "1", "yes")
    df["ep"] = pd.to_numeric(df["xP"], errors="coerce") if use_xp and "xP" in df else float("nan")
    out = df.groupby(["element", "gw"]).agg(
        {**{c: "sum" for c in summed}, "element_type": "last", "team_id": "last",
         "value": "last", "ep": "first"}).reset_index()
    for column in KNOWN_COLUMNS:
        out[column] = float("nan")
    return out[list(COLUMNS)].astype({"element": int, "gw": int, "element_type": int, "team_id": int})


def load_vaastav_season(root: Path, season: str, insights_root: Optional[Path] = None) -> Dict[str, Any]:
    folder = Path(root) / season
    history = convert_vaastav(pd.read_csv(folder / "merged_gw.csv", low_memory=False),
                              pd.read_csv(folder / "teams.csv"))
    history = _fill_known(history, core_insights_facts(insights_root, season), prefer_facts=True)
    fixtures = pd.read_csv(folder / "fixtures.csv").dropna(subset=["event"])
    return {"name": season, "history": history,
            "fixtures": [{"event": int(f.event), "team_h": int(f.team_h), "team_a": int(f.team_a)}
                         for f in fixtures.itertuples()]}


def event_live_history(bootstrap: Dict[str, Any], cache: Path) -> pd.DataFrame:
    """Rows from cached ``event/{gw}/live`` feeds, including total points."""
    meta = {e["id"]: (e.get("element_type"), e.get("team")) for e in bootstrap.get("elements", [])}
    rows = []
    for path in sorted(Path(cache).glob("gw*.json")):
        gw = int(path.stem[2:])
        for element in json.loads(path.read_text(encoding="utf-8")).get("elements", []):
            pid = element.get("id")
            element_type, team = meta.get(pid, (None, None))
            if not element_type or not team:
                continue
            stats = element.get("stats", {})
            row = {"element": pid, "gw": gw, "element_type": element_type, "team_id": team,
                   "matches": len(element.get("explain") or [])}
            for column in ("minutes", "starts", "expected_goals_conceded", *pm.RATE_COLUMNS, "total_points"):
                row[column] = pd.to_numeric(stats.get(column), errors="coerce")
            rows.append(row)
    df = _numeric(pd.DataFrame(rows, columns=list(COLUMNS)),
                  ["minutes", "starts", "expected_goals_conceded", *pm.RATE_COLUMNS, "total_points"])
    return df.astype({"element": int, "gw": int, "element_type": int, "team_id": int, "matches": int})


def availability(status: Any, chance: Any) -> float:
    """Chance of playing in percent; FPL leaves it blank when there is no news.

    An available player is 100: FPL-Core-Insights' 2025-26 snapshots store 0 for
    thousands of available players, where FPL itself left the field blank.
    """
    value = pd.to_numeric(chance, errors="coerce")
    if status == "a" and (pd.isna(value) or value == 0):
        return 100.0
    if pd.notna(value):
        return float(value)
    return 0.0 if status in ("i", "s", "u", "n") else float("nan")


def price_m(cost: pd.Series) -> pd.Series:
    """FPL-Core-Insights prices are in £m (FPL's API uses tenths); accept either."""
    return cost / 10 if cost.median() > 20 else cost


def download_core_insights(seasons: Iterable[str], root: Path, refresh: Iterable[str] = ()) -> None:
    """Per-gameweek FPL snapshots from olbauday/FPL-Core-Insights ('2025-26' -> '2025-2026')."""
    refresh = set(refresh)
    for season in seasons:
        name = f"{season[:4]}-{int(season[:4]) + 1}"
        path = Path(root) / name / "playerstats.csv"
        if path.exists() and season not in refresh and name not in refresh:
            continue
        for template in CORE_INSIGHTS_PATHS:
            try:
                response = requests.get(f"{CORE_INSIGHTS}/{template.format(season=name)}", timeout=120)
            except requests.RequestException as exc:
                logger.warning("FPL-Core-Insights %s unavailable (%s)", name, type(exc).__name__)
                break
            if response.status_code == 404:
                continue
            response.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(response.content)
            tmp.replace(path)
            break


def core_insights_facts(root: Optional[Path], season: str) -> pd.DataFrame:
    """Pre-deadline facts per player for gameweek N+1 from the snapshot taken after gameweek N."""
    columns = ["element", "gw", "ep", *KNOWN_COLUMNS]
    if root is None:
        return pd.DataFrame(columns=columns)
    path = Path(root) / f"{season[:4]}-{int(season[:4]) + 1}" / "playerstats.csv"
    if not path.exists():
        return pd.DataFrame(columns=columns)
    raw = pd.read_csv(path, low_memory=False)
    number = lambda column: pd.to_numeric(raw[column], errors="coerce") if column in raw else float("nan")
    facts = pd.DataFrame({
        "element": raw["id"].astype(int), "gw": raw["gw"].astype(int) + 1,
        "ep": number("ep_next"), "price": price_m(number("now_cost")),
        "chance_of_playing": [availability(s, c) for s, c in zip(raw["status"], raw["chance_of_playing_next_round"])],
        "penalties_order": number("penalties_order"), "corners_order": number("corners_and_indirect_freekicks_order"),
        "direct_freekicks_order": number("direct_freekicks_order"),
        "status_code": raw["status"].map(STATUS_CODES).astype(float),
        "selected_by": number("selected_by_percent"),
        "net_transfers": number("transfers_in_event") - number("transfers_out_event"),
    })
    return facts.drop_duplicates(["element", "gw"], keep="last").reindex(columns=columns)


def review_facts(state_dir: Optional[Path], season: str) -> pd.DataFrame:
    """FPL Review's forecast for each gameweek from the export archived before its deadline."""
    from src.engine.fplreview import MINUTES_COLUMN, POINTS_COLUMN, export_dir, parse_export

    columns = ["element", "gw", "ep", *KNOWN_COLUMNS]
    rows = []
    folder = export_dir(Path(state_dir)) / "archive" / season if state_dir else None
    for path in sorted(folder.glob("gw*.csv")) if folder and folder.is_dir() else []:
        gw = int(path.stem[2:])
        try:
            points, minutes = parse_export(path, POINTS_COLUMN), parse_export(path, MINUTES_COLUMN)
        except Exception as exc:
            logger.warning("Ignoring unreadable FPL Review archive %s (%s)", path, type(exc).__name__)
            continue
        rows += [{"element": pid, "gw": gw, "review_xp": by_gw.get(gw),
                  "review_xmins": minutes.get(pid, {}).get(gw)} for pid, by_gw in points.items()]
    return pd.DataFrame(rows).reindex(columns=columns) if rows else pd.DataFrame(columns=columns)


def _fill_known(history: pd.DataFrame, facts: pd.DataFrame, prefer_facts: bool) -> pd.DataFrame:
    if facts.empty:
        return history
    merged = history.merge(facts, on=["element", "gw"], how="left", suffixes=("", "_new"))
    for column in ("ep", *KNOWN_COLUMNS):
        new, old = merged[f"{column}_new"], merged[column]
        merged[column] = new.combine_first(old) if prefer_facts else old.combine_first(new)
    return merged.drop(columns=[c for c in merged if c.endswith("_new")])


def _timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def snapshot_facts(snapshot_dir: Path) -> pd.DataFrame:
    """ep_next and other known facts from snapshots frozen before their deadline."""
    rows = []
    for path in sorted(Path(snapshot_dir).glob("gw*.json")):
        try:
            snapshot = json.loads(path.read_text(encoding="utf-8"))
            if _timestamp(snapshot["captured_at"]) >= _timestamp(snapshot["deadline"]):
                logger.warning("Ignoring %s: captured after its deadline", path.name)
                continue
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Ignoring unreadable snapshot %s (%s)", path.name, type(exc).__name__)
            continue
        for pid, forecast in snapshot.get("forecasts", {}).items():
            known = forecast.get("known") or {}
            rows.append({"element": int(pid), "gw": int(snapshot["gameweek"]),
                         "ep": forecast.get("official_ep_next"),
                         **{column: known.get(column) for column in KNOWN_COLUMNS},
                         "chance_of_playing": availability(known.get("status"), known.get("chance_of_playing")),
                         "status_code": STATUS_CODES.get(known.get("status"))})
    df = pd.DataFrame(rows, columns=["element", "gw", "ep", *KNOWN_COLUMNS])
    for column in ("ep", *KNOWN_COLUMNS):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def current_season(season: str, bootstrap: Dict[str, Any], fixtures: List[dict], state_dir: Path,
                   vaastav_root: Optional[Path] = None, insights_root: Optional[Path] = None) -> Dict[str, Any]:
    """This season from cached FPL feeds, with vaastav (xP, value) and snapshot facts merged."""
    history = event_live_history(bootstrap, Path(state_dir) / "event_live" / season)
    merged_path = Path(vaastav_root or "") / vaastav_name(season) / "merged_gw.csv"
    if vaastav_root and merged_path.exists():
        teams = pd.read_csv(merged_path.parent / "teams.csv")
        archive = convert_vaastav(pd.read_csv(merged_path, low_memory=False), teams)[["element", "gw", "value", "ep"]]
        history = history.drop(columns=["value", "ep"]).merge(archive, on=["element", "gw"], how="left")
    facts = snapshot_facts(Path(state_dir) / "replay" / "snapshots" / season)
    if not facts.empty:
        history = history.merge(facts, on=["element", "gw"], how="left", suffixes=("", "_snap"))
        # A frozen pre-deadline value beats the archive's.
        for column in ("ep", *KNOWN_COLUMNS):
            history[column] = history[f"{column}_snap"].combine_first(history[column])
        history = history.drop(columns=[c for c in history if c.endswith("_snap")])
    # Our own frozen snapshots win; FPL-Core-Insights fills the weeks they miss.
    history = _fill_known(history, core_insights_facts(insights_root, season), prefer_facts=False)
    history = _fill_known(history, review_facts(state_dir, season), prefer_facts=True)
    return {"name": season, "history": history[list(COLUMNS)],
            "fixtures": [{"event": f["event"], "team_h": f["team_h"], "team_a": f["team_a"]}
                         for f in fixtures if isinstance(f.get("event"), int)]}


def xp_agreement(season: str, state_dir: Path, vaastav_root: Path) -> Optional[Dict[str, Any]]:
    """How closely vaastav's xP matches ep_next frozen before the deadline, where both exist."""
    merged_path = Path(vaastav_root) / vaastav_name(season) / "merged_gw.csv"
    facts = snapshot_facts(Path(state_dir) / "replay" / "snapshots" / season)
    if not merged_path.exists() or facts.empty:
        return None
    merged = pd.read_csv(merged_path, low_memory=False)
    archive = merged.groupby(["element", "round"])["xP"].first().rename("xp").reset_index()
    joined = facts.dropna(subset=["ep"]).merge(archive.rename(columns={"round": "gw"}), on=["element", "gw"])
    if joined.empty:
        return None
    return {"gameweeks": sorted(int(g) for g in joined["gw"].unique()), "players": len(joined),
            "exact_share": round(float(((joined["ep"] - joined["xp"]).abs() < 0.05).mean()), 3),
            "correlation": round(float(joined["ep"].corr(joined["xp"])), 3)}
