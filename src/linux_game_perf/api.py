"""API FastAPI (opcional): pip install '.[api]'"""

from __future__ import annotations

from fastapi import Body, FastAPI, HTTPException

from .hardware import HardwareProfile, detect_hardware
from .model import PerformanceModel
from .protondb import GameSummary, ProtonDBClient
from .recommend import recommend
from .telemetry import TelemetrySample, summarize_samples


def create_app(model: PerformanceModel | None = None) -> FastAPI:
    app = FastAPI(title="linux-game-perf", version="0.1.0",
                  description="Compatibilidade e FPS estimados de jogos no Linux, "
                              "a partir do hardware + ProtonDB, antes de abrir o jogo.")
    predictor = model or PerformanceModel()

    @app.get("/health")
    def health():
        return {"status": "ok", "backend": predictor.backend}

    @app.get("/hardware")
    def hardware():
        return detect_hardware().to_dict()

    @app.get("/games/{appid}/summary")
    def game_summary(appid: int):
        summary = ProtonDBClient().get_summary(appid)
        if summary is None:
            raise HTTPException(status_code=404, detail="sem relatórios no ProtonDB para este appid")
        return summary.to_dict()

    @app.post("/predict")
    def predict(payload: dict = Body(...)):
        """{appid?, name?, hardware:{...}, summary:{tier,score,confidence,total}}"""
        appid = int(payload.get("appid") or 0)
        profile = HardwareProfile.from_dict(payload.get("hardware") or {})
        if not payload.get("hardware"):
            profile = detect_hardware()
        summary = None
        if payload.get("summary"):
            summary = GameSummary.from_api(payload["summary"], appid=appid)
        elif appid:
            summary = ProtonDBClient().get_summary(appid)
        prediction = predictor.predict(profile, summary)
        rec = recommend(profile, summary, prediction)
        if appid and not rec.appid:
            rec.appid = appid
        return {
            "appid": appid,
            "name": payload.get("name"),
            "hardware": profile.to_dict(),
            "summary": summary.to_dict() if summary else None,
            "prediction": prediction.to_dict(),
            "recommendation": rec.to_dict(),
        }

    @app.post("/telemetry/summary")
    def telemetry_summary(payload: dict = Body(...)):
        raw_samples = payload.get("samples") or []
        allowed = set(TelemetrySample.__dataclass_fields__)
        samples = [TelemetrySample(**{k: v for k, v in s.items() if k in allowed})
                   for s in raw_samples if isinstance(s, dict)]
        return summarize_samples(samples)

    return app


app = create_app()
