"""Construção do dataset de treino a partir de relatórios normalizados.

Decisão anti-vazamento (data leakage): as FEATURES são só hardware +
ambiente (núcleos, RAM, score da GPU, GE-Proton, driver conhecido,
kernel). appid, rating-alvo e o tier agregado do ProtonDB ficam FORA
das features — o sumário entra depois, na inferência, como prior
separado. E o split treino/teste é por appid: o mesmo jogo nunca
aparece dos dois lados.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .hardware import gpu_score_from_name
from .protondb import TIER_RANK, ReportRecord, normalize_report

FEATURES = ["cpu_cores", "ram_gb", "gpu_score", "proton_is_ge", "driver_known", "kernel_major"]

FEATURE_DEFAULTS = {
    "cpu_cores": 8.0, "ram_gb": 16.0, "gpu_score": 0.5,
    "proton_is_ge": 0.0, "driver_known": 1.0, "kernel_major": 6.0,
}


def _infer_cores(cpu_name: str) -> int | None:
    m = re.search(r"(\d+)\s*[- ]?core", cpu_name or "", re.IGNORECASE)
    return int(m.group(1)) if m else None


def _kernel_major(kernel: str) -> float:
    m = re.search(r"(\d+)", kernel or "")
    return float(m.group(1)) if m else FEATURE_DEFAULTS["kernel_major"]


def row_from_report(report: ReportRecord) -> dict:
    cpu_cores = report.cpu_cores or _infer_cores(report.cpu) or 4
    proton = (report.proton_version or "").lower()
    return {
        "appid": report.appid,
        "rating_tier": report.rating_tier,
        "rating_rank": float(TIER_RANK[report.rating_tier]),
        "cpu_cores": float(cpu_cores),
        "ram_gb": float(report.ram_gb or 16.0),
        "gpu_score": round(gpu_score_from_name(report.gpu), 3),
        "proton_is_ge": 1.0 if ("ge-proton" in proton or "proton-ge" in proton) else 0.0,
        "driver_known": 1.0 if report.driver else 0.0,
        "kernel_major": _kernel_major(report.kernel),
        # rastreabilidade (não são features):
        "cpu": report.cpu, "gpu": report.gpu,
        "proton_version": report.proton_version, "distro": report.distro,
    }


def build_rows(reports: list[ReportRecord | None]) -> list[dict]:
    """Deduplica por (appid, cpu, gpu, proton, rating, ram) e vira linhas."""
    seen = set()
    rows = []
    for report in reports or []:
        if report is None:
            continue
        key = (report.appid, report.cpu, report.gpu, report.proton_version,
               report.rating_tier, report.ram_gb)
        if key in seen:
            continue
        seen.add(key)
        rows.append(row_from_report(report))
    return rows


def group_split(rows: list[dict], test_fraction: float = 0.2, seed: int = 42):
    """Split agrupado por appid (leakage-safe). Jogo ≠ treino ∩ teste."""
    if not rows:
        return [], []
    by_appid: dict[int, list[dict]] = {}
    for row in rows:
        by_appid.setdefault(int(row["appid"]), []).append(row)
    appids = list(by_appid)
    random.Random(seed).shuffle(appids)
    target = len(rows) * max(0.0, min(1.0, test_fraction))
    test_ids, count = set(), 0
    for appid in appids:
        if count >= target:
            break
        if len(appids) == 1:
            break  # um único jogo: tudo vai para treino
        test_ids.add(appid)
        count += len(by_appid[appid])
    train = [r for r in rows if int(r["appid"]) not in test_ids]
    test = [r for r in rows if int(r["appid"]) in test_ids]
    return train, test


def load_reports_file(path: str | Path) -> list[ReportRecord | None]:
    """Aceita JSON (array ou {reports:[...]}) ou JSONL de relatórios brutos."""
    text = Path(path).read_text(encoding="utf-8")
    text = text.strip()
    if not text:
        return []
    if text.startswith("[") or text.startswith("{"):
        data = json.loads(text)
        items = data.get("reports", data) if isinstance(data, dict) else data
        return [normalize_report(item) for item in items]
    return [normalize_report(json.loads(line)) for line in text.splitlines() if line.strip()]


def load_rows_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def save_rows_jsonl(rows: list[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
