"""FPL Review projections from the Massive Data Planner CSV export.

The export is downloaded by hand once per gameweek (any time after the previous
deadline) into ``$STATE_DIR/fplreview/``. Columns: ``ID`` (FPL element id), ``Name``,
then ``<gw>_xMins`` and ``<gw>_Pts`` for each of the next gameweeks. An export is
used only when its first gameweek is the one being decided: an older file is stale.

Each fresh export is archived as ``fplreview/archive/<season>/gw<N>.csv`` so the
season simulator can replay FPL Review's full horizon later.
"""
from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

POINTS_COLUMN = re.compile(r"^(\d+)_Pts$")
MINUTES_COLUMN = re.compile(r"^(\d+)_xMins$")
MIN_COVERAGE = 0.9  # share of FPL's players the export must name


def export_dir(state_dir: Path) -> Path:
    return Path(state_dir) / "fplreview"


def latest_export(state_dir: Path) -> Optional[Path]:
    files = [p for p in export_dir(state_dir).glob("*.csv") if p.is_file()]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def parse_export(path: Path, pattern: re.Pattern = POINTS_COLUMN) -> Dict[int, Dict[int, float]]:
    """``{element id: {gameweek: value}}`` from one export: expected points, or with
    ``MINUTES_COLUMN`` expected minutes (a gameweek total, over both games of a double)."""
    frame = pd.read_csv(path)
    if "ID" not in frame.columns:
        raise ValueError(f"{path.name} has no ID column")
    weeks = {int(m.group(1)): column for column in frame.columns if (m := pattern.match(column))}
    if not weeks:
        raise ValueError(f"{path.name} has no {pattern.pattern} columns")
    forecasts = {}
    for row in frame.to_dict("records"):
        pid = pd.to_numeric(row["ID"], errors="coerce")
        if pd.isna(pid):
            continue
        points = {gw: pd.to_numeric(row[column], errors="coerce") for gw, column in sorted(weeks.items())}
        forecasts[int(pid)] = {gw: 0.0 if pd.isna(value) else float(value) for gw, value in points.items()}
    return forecasts


def export_first_gameweek(state_dir: Path) -> Optional[int]:
    """The first gameweek the newest export covers, or None without a readable export."""
    path = latest_export(state_dir)
    if path is None:
        return None
    try:
        header = pd.read_csv(path, nrows=0).columns
    except Exception:
        return None
    weeks = [int(m.group(1)) for column in header if (m := POINTS_COLUMN.match(column))]
    return min(weeks) if weeks else None


REMINDER_HOURS = (24, 4)


def reminder_due(state_dir: Path, gameweek: int, hours_left: float, sent: set) -> Optional[str]:
    """A reminder to download a fresh export, at most once per stage per gameweek.

    Only when the ``fplreview/`` folder exists (the user subscribes) and the newest
    export does not start at ``gameweek``.
    """
    if not export_dir(state_dir).is_dir() or export_first_gameweek(state_dir) == gameweek:
        return None
    stage = next((h for h in sorted(REMINDER_HOURS) if 1.5 < hours_left <= h), None)
    if stage is None or (gameweek, stage) in sent:
        return None
    sent.add((gameweek, stage))
    return (f"📥 *FPL Review export needed for GW{gameweek}*\n\n"
            f"About {hours_left:.0f}h to the deadline and no fresh projections yet. Download the "
            f"Massive Data Planner CSV and copy it to `gegenbot/data/fplreview/`. Without it "
            f"Gegenbot uses its own forecasts this week.")


def load_review_minutes(state_dir: Path, gameweek: int) -> Optional[Dict[int, Dict[int, float]]]:
    """Expected minutes from the newest export when it is fresh for ``gameweek``."""
    path = latest_export(state_dir)
    if path is None or export_first_gameweek(state_dir) != gameweek:
        return None
    try:
        return parse_export(path, MINUTES_COLUMN)
    except Exception:
        return None


def load_review_forecasts(state_dir: Path, bootstrap: Dict[str, Any], gameweek: int,
                          season: Optional[str] = None) -> Tuple[Optional[Dict[int, Dict[int, float]]], str]:
    """Fresh FPL Review forecasts for ``gameweek`` onwards, or None with the reason."""
    path = latest_export(state_dir)
    if path is None:
        return None, "no export in fplreview/"
    try:
        forecasts = parse_export(path)
    except Exception as exc:
        return None, f"{path.name} unreadable ({type(exc).__name__}: {exc})"
    first = min(next(iter(forecasts.values()), {gameweek - 1: 0}))
    if first != gameweek:
        return None, f"{path.name} starts at GW{first}, not GW{gameweek}: download a fresh export"
    ids = {element["id"] for element in bootstrap.get("elements", [])}
    coverage = len(ids & forecasts.keys()) / max(1, len(ids))
    if coverage < MIN_COVERAGE:
        return None, f"{path.name} names only {coverage:.0%} of FPL's players"
    if season:
        archive = export_dir(state_dir) / "archive" / season / f"gw{gameweek}.csv"
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, archive)
    weeks = sorted(next(iter(forecasts.values())))
    return forecasts, f"{path.name}, GW{weeks[0]}-{weeks[-1]}, {coverage:.0%} of players"
