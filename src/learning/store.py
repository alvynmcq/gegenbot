"""Saved models, the champion pointer, rollback, and live next-gameweek forecasts."""
from __future__ import annotations

import json
import logging
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.data_fetcher import forecast_season
from src.learning.data import event_live_history
from src.learning.features import build_week, live_roster
from src.learning.model import LearnedModel
from src.state import atomic_write_json, state_lock

logger = logging.getLogger(__name__)

KEEP_CHALLENGERS = 10
KEEP_CHAMPIONS = 10
MODEL_DIR = re.compile(r"\d{4}-\d{2}-\d{2}(-\d+)?$")


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)

    @property
    def pointer(self) -> Path:
        return self.root / "champion.json"

    def _read(self) -> Dict[str, Any]:
        try:
            return json.loads(self.pointer.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"current": None, "history": []}

    def current(self) -> Optional[str]:
        return self._read().get("current")

    def load_champion(self) -> Optional[LearnedModel]:
        name = self.current()
        return LearnedModel.load(self.root / name) if name else None

    def champion_recipe(self) -> Optional[str]:
        name = self.current()
        if not name:
            return None
        try:
            return json.loads((self.root / name / "meta.json").read_text(encoding="utf-8"))["recipe"]
        except (OSError, ValueError, KeyError):
            return None

    def new_dir(self, now: datetime) -> Path:
        name, suffix = now.date().isoformat(), 2
        while (self.root / name).exists():
            name, suffix = f"{now.date().isoformat()}-{suffix}", suffix + 1
        return self.root / name

    def set_champion(self, name: str) -> None:
        with state_lock(self.pointer):
            history = [h for h in self._read().get("history", []) if h != name] + [name]
            atomic_write_json(self.pointer, {"current": name, "history": history[-KEEP_CHAMPIONS:]}, mode=0o644)

    def rollback(self) -> Optional[str]:
        """Make the previous champion current again; None means no model (ep_next is used)."""
        with state_lock(self.pointer):
            history = list(self._read().get("history", []))
            if history:
                history.pop()
            while history and not (self.root / history[-1] / "meta.json").exists():
                history.pop()
            current = history[-1] if history else None
            atomic_write_json(self.pointer, {"current": current, "history": history}, mode=0o644)
        return current

    def prune(self) -> List[str]:
        """Keep past champions (for rollback) and the newest challengers; delete the rest."""
        keep = set(self._read().get("history", []))
        dirs = sorted((p for p in self.root.iterdir() if p.is_dir() and MODEL_DIR.match(p.name)),
                      key=lambda p: p.stat().st_mtime)
        keep.update(p.name for p in dirs[-KEEP_CHALLENGERS:])
        removed = []
        for path in dirs:
            if path.name not in keep:
                shutil.rmtree(path)
                removed.append(path.name)
        return removed


def _review(bootstrap: Dict[str, Any], gameweek: int, state_dir: Path) -> Dict[int, tuple]:
    """FPL Review's (points, minutes) for ``gameweek`` from a fresh export, else nothing."""
    from src.engine.fplreview import load_review_forecasts, load_review_minutes

    points, _ = load_review_forecasts(Path(state_dir), bootstrap, gameweek)
    minutes = load_review_minutes(Path(state_dir), gameweek) or {}
    return {pid: (by_gw.get(gameweek), minutes.get(pid, {}).get(gameweek)) for pid, by_gw in (points or {}).items()}


def predict_next(bootstrap: Dict[str, Any], fixtures: List[dict], gameweek: int, state_dir: Path,
                 models_dir: Path) -> Optional[Dict[int, float]]:
    """Champion forecasts for ``gameweek``, or None when there is no champion yet."""
    model = Store(models_dir).load_champion()
    if model is None:
        return None
    season = forecast_season(bootstrap.get("events", []))
    history = event_live_history(bootstrap, Path(state_dir) / "event_live" / season)
    features = build_week(history, fixtures, gameweek, live_roster(bootstrap, _review(bootstrap, gameweek, state_dir)),
                          model.pm_config)
    if features.empty:
        return None
    return {int(pid): round(float(xp), 3) for pid, xp in zip(features["element"], model.predict(features))}
