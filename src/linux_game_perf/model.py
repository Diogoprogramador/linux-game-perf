"""Modelo preditivo: hardware (+ prior do ProtonDB) -> tier/FPS estimado.

Dois backends, mesma interface:
- sklearn RandomForestRegressor (se instalado e houver dados suficientes)
- heurística linear interpretável (fallback stdlib, coeficientes fixos)

FPS é ESTIMATIVA heurística calibrada por gpu_score × tier — o
ProtonDB não publica FPS por relatório. A telemetria real do MangoHud
(`telemetry.summarize_samples`) é a fonte de verdade para calibrar
depois, jogo a jogo. Isso está explícito nas explicações da predição.
"""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path

from .dataset import FEATURES, FEATURE_DEFAULTS, group_split
from .hardware import HardwareProfile, gpu_score_from_name
from .protondb import RANK_TIER, GameSummary

HEURISTIC_COEFFICIENTS = {
    "base": 1.2,
    "gpu_score": 1.8,
    "cpu_cores_norm": 0.6,
    "ram_gb_norm": 0.4,
    "proton_is_ge": 0.15,
    "driver_unknown_penalty": -0.2,
}

TIER_FPS_FACTOR = {"borked": 0.10, "bronze": 0.55, "silver": 0.75,
                   "gold": 0.90, "platinum": 1.0, "pending": 0.80}


def _clamp_rank(value: float) -> float:
    return max(0.0, min(4.0, float(value)))


def heuristic_rank(features: dict) -> float:
    c = HEURISTIC_COEFFICIENTS
    rank = (
        c["base"]
        + c["gpu_score"] * features.get("gpu_score", 0.5)
        + c["cpu_cores_norm"] * (min(features.get("cpu_cores", 8.0), 16.0) / 16.0)
        + c["ram_gb_norm"] * (min(features.get("ram_gb", 16.0), 32.0) / 32.0)
        + c["proton_is_ge"] * features.get("proton_is_ge", 0.0)
        + (c["driver_unknown_penalty"] if not features.get("driver_known", 1.0) else 0.0)
    )
    return _clamp_rank(rank)


def rank_to_tier(rank: float) -> str:
    if rank >= 3.5:
        return "platinum"
    if rank >= 2.5:
        return "gold"
    if rank >= 1.5:
        return "silver"
    if rank >= 0.5:
        return "bronze"
    return "borked"


def features_from_row(row: dict) -> list[float]:
    return [float(row.get(name, FEATURE_DEFAULTS[name]) or FEATURE_DEFAULTS[name]) for name in FEATURES]


def features_from_hardware(profile) -> dict:
    if isinstance(profile, dict):
        profile = HardwareProfile.from_dict(profile)
    return {
        "cpu_cores": float(profile.cpu_cores or 8),
        "ram_gb": float(profile.ram_gb or 16.0),
        "gpu_score": profile.gpu_score() if hasattr(profile, "gpu_score") else gpu_score_from_name(profile.gpu_model),
        "proton_is_ge": 0.0,
        "driver_known": 1.0 if (profile.driver not in (None, "", "unknown")) else 0.0,
        "kernel_major": float("".join(ch for ch in (profile.kernel or "6") if ch.isdigit())[:1] or 6),
    }


@dataclass
class Prediction:
    expected_tier: str
    stability_score: float
    estimated_fps: dict
    confidence: str
    backend: str
    explanations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class PerformanceModel:
    def __init__(self):
        self.backend = "heuristic"
        self.metrics: dict = {}
        self._sklearn_model = None

    # ---------------- treino ----------------
    def train(self, rows: list[dict]) -> dict:
        rows = list(rows or [])
        self.metrics = {"n_train": len(rows), "features": list(FEATURES)}
        if not rows:
            self.backend = "heuristic"
            self.metrics.update({"mae": None, "warning": "sem linhas de treino; usando heurística"})
            return self.metrics

        y = [float(r.get("rating_rank", 0.0)) for r in rows]
        distinct = len(set(y))
        sklearn_model = None
        if len(rows) >= 20 and distinct >= 2:
            try:
                from sklearn.ensemble import RandomForestRegressor

                sklearn_model = RandomForestRegressor(
                    n_estimators=200, random_state=42, n_jobs=-1)
            except Exception:
                sklearn_model = None

        if sklearn_model is not None:
            # Métrica honesta: split agrupado por appid (sem vazamento).
            train_rows, test_rows = group_split(rows, test_fraction=0.2, seed=42)
            if train_rows and test_rows:
                probe = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
                probe.fit([features_from_row(r) for r in train_rows],
                          [float(r.get("rating_rank", 0.0)) for r in train_rows])
                preds = probe.predict([features_from_row(r) for r in test_rows])
                mae = sum(abs(float(p) - float(r.get("rating_rank", 0.0)))
                          for p, r in zip(preds, test_rows)) / len(test_rows)
                self.metrics.update({"mae_group_split": round(mae, 3),
                                     "n_test_group_split": len(test_rows)})
            sklearn_model.fit([features_from_row(r) for r in rows], y)
            self._sklearn_model = sklearn_model
            self.backend = "sklearn-randomforest"
            self.metrics["mae"] = self.metrics.get("mae_group_split")
        else:
            errors = [abs(heuristic_rank({k: float(r.get(k, FEATURE_DEFAULTS[k]) or FEATURE_DEFAULTS[k])
                                           for k in FEATURES}) - float(r.get("rating_rank", 0.0)))
                      for r in rows]
            self.metrics.update({
                "mae_in_sample": round(sum(errors) / len(errors), 3) if errors else None,
                "warning": "sklearn ausente ou dados insuficientes; heurística linear",
            })
            self.metrics["mae"] = self.metrics["mae_in_sample"]
            self.backend = "heuristic"
        return self.metrics

    def predict_rank(self, features: dict) -> float:
        if self._sklearn_model is not None:
            vector = [[float(features.get(name, FEATURE_DEFAULTS[name]) or FEATURE_DEFAULTS[name])
                       for name in FEATURES]]
            return _clamp_rank(float(self._sklearn_model.predict(vector)[0]))
        return heuristic_rank(features)

    # ---------------- predição ----------------
    def predict(self, profile, summary: GameSummary | dict | None = None) -> Prediction:
        if isinstance(summary, dict):
            summary = GameSummary.from_api(summary)
        features = features_from_hardware(profile)
        model_rank = self.predict_rank(features)
        explanations = [
            f"GPU {profile.gpu_model if hasattr(profile, 'gpu_model') else profile.get('gpu_model', '?')} "
            f"(score heurístico {features['gpu_score']:.2f}/1.0), "
            f"{features['cpu_cores']:.0f} núcleos, {features['ram_gb']:.0f} GB RAM.",
            f"Backend: {self.backend}",
            "FPS abaixo é estimativa heurística (o ProtonDB não publica FPS); "
            "calibre com a telemetria real do MangoHud.",
        ]

        if summary is not None and summary.effective_tier == "borked":
            expected = "borked"
            stability = 0.10
            factor = TIER_FPS_FACTOR["borked"]
            confidence = summary.confidence
            explanations.append(
                f"Tier borked no ProtonDB ({summary.total} relatos): "
                "hardware não salva jogo que a comunidade não consegue rodar.")
        else:
            if summary is not None and summary.tier_rank >= 0:
                blended = 0.5 * model_rank + 0.5 * summary.tier_rank
                factor = 0.5 * TIER_FPS_FACTOR.get(summary.effective_tier, 0.8) \
                    + 0.5 * TIER_FPS_FACTOR.get(rank_to_tier(model_rank), 0.8)
                stability = blended / 4.0
                confidence = summary.confidence
                explanations.append(
                    f"Predição do modelo: {rank_to_tier(model_rank)}; prior ProtonDB: "
                    f"{summary.effective_tier} ({summary.confidence}, {summary.total} relatos).")
            else:
                blended = model_rank
                factor = TIER_FPS_FACTOR.get(rank_to_tier(model_rank), 0.8)
                stability = model_rank / 4.0
                confidence = "inadequate"
                explanations.append("Sem sumário do ProtonDB: predição só pelo hardware local.")
            expected = rank_to_tier(blended)

        capability = features["gpu_score"] * factor
        high = max(5, round(20 + capability * 140))
        estimated = {
            "high_settings_fps": high,
            "high": high,
            "medium": min(360, max(high + 1, round(high * 1.35))),
            "low": min(360, max(high + 1, round(high * 1.8))),
            "basis": "1080p, estimativa heurística pré-jogo",
        }
        return Prediction(
            expected_tier=expected,
            stability_score=round(max(0.0, min(1.0, stability)), 3),
            estimated_fps=estimated,
            confidence=confidence,
            backend=self.backend,
            explanations=explanations,
        )

    # ---------------- persistência ----------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": self.backend,
            "metrics": self.metrics,
            "features": list(FEATURES),
            "coefficients": HEURISTIC_COEFFICIENTS,
        }
        if self._sklearn_model is not None:
            with path.with_suffix(".pkl").open("wb") as fh:
                pickle.dump(self._sklearn_model, fh)
            payload["sklearn_pickle"] = path.with_suffix(".pkl").name
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PerformanceModel":
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = cls()
        model.backend = payload.get("backend", "heuristic")
        model.metrics = payload.get("metrics", {})
        pickle_name = payload.get("sklearn_pickle")
        if pickle_name:
            pkl_path = path.with_name(pickle_name)
            if pkl_path.exists():
                with pkl_path.open("rb") as fh:
                    model._sklearn_model = pickle.load(fh)
        return model
