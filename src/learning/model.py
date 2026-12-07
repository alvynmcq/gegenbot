"""LightGBM forecast models: direct points, or minutes bucket x points if playing.

Models are saved as LightGBM text files plus ``meta.json`` (no pickles), so a
model directory can be inspected, kept and rolled back safely.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.engine import points_model as pm
from src.learning.features import FEATURES

THREADS = int(os.getenv("LEARNING_THREADS", "2"))
BASE_PARAMS = {"feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
               "num_threads": THREADS, "seed": 0, "deterministic": True, "force_row_wise": True,
               "verbose": -1}
# Candidate recipes; each run picks one on validation weeks before the held-out weeks.
RECIPES = {
    "direct_small": {"approach": "direct", "num_leaves": 15, "learning_rate": 0.05, "rounds": 300,
                     "min_data_in_leaf": 100},
    "direct_large": {"approach": "direct", "num_leaves": 31, "learning_rate": 0.03, "rounds": 600,
                     "min_data_in_leaf": 50},
    "two_stage_small": {"approach": "two_stage", "num_leaves": 15, "learning_rate": 0.05, "rounds": 300,
                        "min_data_in_leaf": 100},
    "two_stage_large": {"approach": "two_stage", "num_leaves": 31, "learning_rate": 0.03, "rounds": 600,
                        "min_data_in_leaf": 50},
}


def _lgb():
    import lightgbm  # imported lazily so the bot runs without it

    return lightgbm


def _params(recipe: Dict[str, Any], **extra) -> Dict[str, Any]:
    return {**BASE_PARAMS, "num_leaves": recipe["num_leaves"], "learning_rate": recipe["learning_rate"],
            "min_data_in_leaf": recipe["min_data_in_leaf"], **extra}


def minutes_bucket(minutes: pd.Series) -> np.ndarray:
    """0 = did not play, 1 = under 60 minutes, 2 = 60 or more."""
    return np.select([minutes >= 60, minutes > 0], [2, 1], 0)


class LearnedModel:
    def __init__(self, recipe_name: str, boosters: Dict[str, Any], features: List[str],
                 pm_config: pm.ModelConfig, meta: Dict[str, Any] = None):
        self.recipe_name = recipe_name
        self.recipe = (meta or {}).get("recipe_params") or RECIPES[recipe_name]
        self.boosters = boosters
        self.features = features
        self.pm_config = pm_config
        self.meta = meta or {}

    @classmethod
    def fit(cls, frame: pd.DataFrame, recipe_name: str, pm_config: pm.ModelConfig) -> "LearnedModel":
        lgb, recipe, features = _lgb(), RECIPES[recipe_name], list(FEATURES)
        X = frame[features]
        rounds = recipe["rounds"]
        if recipe["approach"] == "direct":
            boosters = {"points": lgb.train(_params(recipe, objective="regression"),
                                            lgb.Dataset(X, frame["points"]), rounds)}
        else:
            bucket = minutes_bucket(frame["minutes"])
            boosters = {"minutes": lgb.train(_params(recipe, objective="multiclass", num_class=3),
                                             lgb.Dataset(X, bucket), rounds)}
            for level in (1, 2):
                rows = bucket == level
                boosters[f"points_{level}"] = lgb.train(
                    _params(recipe, objective="regression"),
                    lgb.Dataset(X.loc[rows], frame.loc[rows, "points"]), rounds)
        return cls(recipe_name, boosters, features, pm_config)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        X = frame[self.features]
        if self.recipe["approach"] == "direct":
            pred = self.boosters["points"].predict(X)
        else:
            probs = self.boosters["minutes"].predict(X)
            pred = (probs[:, 1] * self.boosters["points_1"].predict(X)
                    + probs[:, 2] * self.boosters["points_2"].predict(X))
        return np.clip(pred, 0.0, None)

    def save(self, folder: Path, meta: Dict[str, Any]) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, booster in self.boosters.items():
            booster.save_model(str(folder / f"{name}.txt"))
        self.meta = {**meta, "recipe": self.recipe_name, "recipe_params": self.recipe,
                     "features": self.features, "points_model_config": asdict(self.pm_config),
                     "boosters": sorted(self.boosters)}
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "LearnedModel":
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta["features"] != list(FEATURES):
            raise ValueError("Saved model uses a different feature list from this code")
        lgb = _lgb()
        boosters = {name: lgb.Booster(model_file=str(folder / f"{name}.txt")) for name in meta["boosters"]}
        return cls(meta["recipe"], boosters, meta["features"], pm.ModelConfig(**meta["points_model_config"]), meta)
