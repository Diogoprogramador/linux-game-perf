"""Recomendação acionável: Proton, launch options e ajustes gráficos."""

from __future__ import annotations

from dataclasses import dataclass, field

from .hardware import HardwareProfile
from .model import Prediction
from .protondb import GameSummary


@dataclass
class Recommendation:
    appid: int = 0
    expected_tier: str = "pending"
    stability_score: float = 0.0
    estimated_fps: dict = field(default_factory=dict)
    proton_version: str = "Proton Experimental"
    launch_options: str = "MANGOHUD=1 %command%"
    environment: dict = field(default_factory=dict)
    graphics_settings: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def recommend(profile, summary: GameSummary | None, prediction: Prediction) -> Recommendation:
    if isinstance(profile, dict):
        profile = HardwareProfile.from_dict(profile)
    effective_tier = summary.effective_tier if summary else prediction.expected_tier
    gpu_score = profile.gpu_score()
    vendor = (profile.gpu_vendor or "unknown").lower()

    notes: list[str] = []
    risks: list[str] = []

    if effective_tier == "borked":
        proton_version = "GE-Proton (versão mais recente) — tentar antes de desistir"
        risks.append("Tier borked no ProtonDB: relatos indicam que o jogo não roda; "
                     "só teste com GE-Proton e esteja pronto para reembolso.")
    elif effective_tier in ("bronze", "silver"):
        proton_version = "GE-Proton (versão mais recente)"
        notes.append("Tier bronze/silver: GE-Proton costuma incluir correções que o Proton "
                     "padrão ainda não tem para este título.")
    elif effective_tier == "pending":
        proton_version = "Proton Experimental"
        notes.append("Poucos ou nenhum relatório no ProtonDB para este appid: "
                     "a recomendação é mais incerta que o normal.")
    else:
        proton_version = "Proton Experimental ou a versão padrão do Steam"

    env = {"MANGOHUD": "1"}
    if vendor == "nvidia":
        env["__GL_SHADER_DISK_CACHE"] = "1"
    elif vendor == "amd":
        env["RADV_PERFTEST"] = "gpl"
    env_prefix = " ".join(f"{k}={v}" for k, v in env.items())
    launch_options = f"{env_prefix} gamemoderun %command%"

    if gpu_score >= 0.80 and effective_tier in ("gold", "platinum"):
        preset, scale, textures, shadows = "high", 100, "high", "high"
    elif gpu_score >= 0.55:
        preset, scale, textures, shadows = "medium", 100, "medium", "medium"
    elif gpu_score >= 0.35:
        preset, scale, textures, shadows = "medium", 85, "medium", "low"
    else:
        preset, scale, textures, shadows = "low", 75, "low", "low"

    if (profile.ram_gb or 16) < 16:
        notes.append(f"RAM de {profile.ram_gb:g} GB: feche apps em segundo plano e "
                     "prefira texturas low/medium para evitar stutter por swap.")
    if (profile.cpu_cores or 8) < 8:
        notes.append(f"CPU com {profile.cpu_cores} núcleos físicos: priorize "
                     "resolution scale/escalonamento (FSR/XeSS) a subir shadows.")
    if profile.driver in (None, "", "unknown"):
        notes.append("Driver de GPU não identificado automaticamente: confira se está "
                     "usando o driver recomendado (Mesa atual ou driver NVIDIA oficial).")
    if summary is not None and summary.confidence in ("inadequate", "low"):
        risks.append(f"Confiança baixa no ProtonDB ({summary.confidence}, "
                     f"{summary.total} relatos): tier pode mudar com novos reports.")
    if effective_tier in ("bronze", "silver") and gpu_score < 0.55:
        risks.append("Jogo exigente + GPU de entrada: FPS abaixo de 30 mesmo no low é plausível.")

    return Recommendation(
        appid=summary.appid if summary else 0,
        expected_tier=prediction.expected_tier,
        stability_score=prediction.stability_score,
        estimated_fps=dict(prediction.estimated_fps or {}),
        proton_version=proton_version,
        launch_options=launch_options,
        environment=env,
        graphics_settings={
            "preset": preset,
            "resolution_scale_pct": scale,
            "textures": textures,
            "shadows": shadows,
            "anti_aliasing": "FSR/XeSS se disponível" if scale < 100 else "TAA",
            "vsync": "off (use limiter do MangoHud se houver tearing)",
        },
        notes=notes,
        risks=risks,
    )


def format_recommendation(rec: Recommendation, name: str | None = None) -> str:
    title = name or (f"Steam app {rec.appid}" if rec.appid else "Jogo")
    fps = rec.estimated_fps or {}
    lines = [
        f"== {title} ==",
        f"Tier esperado: {rec.expected_tier} (estabilidade {rec.stability_score:.2f}/1.0)",
    ]
    if fps:
        lines.append(
            f"FPS estimado (1080p, heurística pré-jogo): "
            f"~{fps.get('low', '?')} low / ~{fps.get('medium', '?')} medium / "
            f"~{fps.get('high', '?')} high")
    lines += [
        f"Proton sugerido: {rec.proton_version}",
        f"Opções de inicialização (Steam): {rec.launch_options}",
        "Configurações gráficas sugeridas:",
    ]
    for key, value in rec.graphics_settings.items():
        lines.append(f"  - {key}: {value}")
    if rec.notes:
        lines.append("Observações:")
        lines += [f"  - {n}" for n in rec.notes]
    if rec.risks:
        lines.append("Riscos:")
        lines += [f"  - {r}" for r in rec.risks]
    return "\n".join(lines)
