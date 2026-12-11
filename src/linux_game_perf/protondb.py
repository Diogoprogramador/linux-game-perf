"""Cliente ProtonDB (endpoint oficial de sumário) + normalização de relatórios.

Verificado ao vivo:
  GET https://protondb.com/api/v1/reports/summaries/{appid}.json  -> 200 JSON / 404 sem reports
  GET https://protondb.com/data/counts.json                       -> contadores globais

O endpoint antigo de relatórios individuais por appid
(/api/v1/reports/app/{id}) retorna 404 desde a reformulação do site;
por isso `normalize_report` aceita os formatos públicos conhecidos
(dump do ProtonDB, protondb.max-p.me, VMDB) e o CLI recebe relatórios
via arquivo (--reports-file) em vez de depender de URL com hash interno.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

TIER_RANK = {"borked": 0, "bronze": 1, "silver": 2, "gold": 3, "platinum": 4}
RANK_TIER = {v: k for k, v in TIER_RANK.items()}
CONFIDENCE_RANK = {"inadequate": 0, "low": 1, "moderate": 2, "high": 3, "strong": 4}
VALID_TIERS = set(TIER_RANK) | {"pending"}

USER_AGENT = "linux-game-perf/0.1 (+https://www.protondb.com)"


@dataclass
class GameSummary:
    appid: int = 0
    tier: str = "pending"
    score: float = 0.0
    confidence: str = "inadequate"
    total: int = 0
    trending_tier: str | None = None
    best_reported_tier: str | None = None
    provisional_tier: str | None = None

    @property
    def effective_tier(self) -> str:
        if self.tier and self.tier != "pending":
            return self.tier
        return self.provisional_tier or "pending"

    @property
    def tier_rank(self) -> int:
        return TIER_RANK.get(self.effective_tier, -1)

    @property
    def confidence_rank(self) -> int:
        return CONFIDENCE_RANK.get(self.confidence, 0)

    @classmethod
    def from_api(cls, data: dict, appid: int = 0) -> "GameSummary":
        data = data or {}
        return cls(
            appid=int(data.get("appId", data.get("appid", appid)) or appid or 0),
            tier=str(data.get("tier", "pending")).lower(),
            score=float(data.get("score", 0.0) or 0.0),
            confidence=str(data.get("confidence", "inadequate")).lower(),
            total=int(data.get("total", 0) or 0),
            trending_tier=(str(data["trendingTier"]).lower() if data.get("trendingTier") else None),
            best_reported_tier=(str(data["bestReportedTier"]).lower() if data.get("bestReportedTier") else None),
            provisional_tier=(str(data["provisionalTier"]).lower() if data.get("provisionalTier") else None),
        )

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["effective_tier"] = self.effective_tier
        return d


@dataclass
class ReportRecord:
    appid: int
    rating_tier: str
    cpu: str = ""
    cpu_cores: int | None = None
    gpu: str = ""
    ram_gb: float | None = None
    proton_version: str = ""
    distro: str = ""
    driver: str = ""
    kernel: str = ""
    notes: str = ""


def extract_ram_gb(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return round(v / 1024, 2) if v > 1000 else v  # >1000 => veio em MB
    m = re.search(r"([\d][\d.,]*)", str(value).replace(",", "."))
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    unit = str(value).lower()
    if "mb" in unit or "mib" in unit:
        return round(v / 1024, 2)
    return v


def _first(*values):
    for v in values:
        if v not in (None, ""):
            return v
    return ""


def normalize_report(raw: dict, default_appid: int | None = None) -> ReportRecord | None:
    """Normaliza formatos conhecidos de relatório para ReportRecord.

    Retorna None se não houver appid válido ou rating reconhecível —
    preferência a descartar linha suja a inventar dado.
    """
    if not isinstance(raw, dict):
        return None
    setup = raw.get("setup") if isinstance(raw.get("setup"), dict) else {}
    specs = raw.get("specs") if isinstance(raw.get("specs"), dict) else {}

    appid_raw = _first(raw.get("appId"), raw.get("appid"), raw.get("app_id"),
                       setup.get("appid"), default_appid)
    try:
        appid = int(appid_raw)
    except (TypeError, ValueError):
        return None

    rating_raw = _first(raw.get("rating"), raw.get("tier"), setup.get("rating"))
    rating = str(rating_raw).strip().lower()
    if rating not in TIER_RANK:
        return None

    cores_raw = _first(setup.get("cpu_cores"), raw.get("cpuCores"), specs.get("cpuCores"))
    cpu_cores = None
    try:
        cpu_cores = int(cores_raw) if cores_raw not in (None, "") else None
    except (TypeError, ValueError):
        cpu_cores = None

    notes = raw.get("notes", "")
    return ReportRecord(
        appid=appid,
        rating_tier=rating,
        cpu=str(_first(specs.get("cpu"), setup.get("cpu"), raw.get("cpu"))),
        cpu_cores=cpu_cores,
        gpu=str(_first(specs.get("gpu"), setup.get("gpu"), raw.get("gpu"))),
        ram_gb=extract_ram_gb(_first(specs.get("ram"), setup.get("ram_gb"), setup.get("ram"), raw.get("ram"))),
        proton_version=str(_first(raw.get("protonVersion"), setup.get("proton_version"), raw.get("proton_version"))),
        distro=str(_first(raw.get("os"), setup.get("distro"), raw.get("distro"))),
        driver=str(_first(raw.get("gpuDriver"), setup.get("gpu_driver_version"), raw.get("driver"))),
        kernel=str(_first(setup.get("kernel"), raw.get("kernel"))),
        notes=str(notes)[:2000] if notes else "",
    )


def _urllib_fetcher(url: str, timeout: float = 15.0) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace") if e.fp else ""
    except Exception:
        return 0, ""


class ProtonDBClient:
    def __init__(self, base_url: str = "https://protondb.com", fetcher=None, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._fetcher = fetcher or (lambda url: _urllib_fetcher(url, timeout=self.timeout))

    def _get_json(self, path: str):
        status, body = self._fetcher(f"{self.base_url}{path}")
        if status != 200:
            return None
        try:
            return json.loads(body)
        except (ValueError, TypeError):
            return None

    def get_summary(self, appid: int) -> GameSummary | None:
        """404 do ProtonDB = jogo sem reports (página HTML), não erro fatal."""
        data = self._get_json(f"/api/v1/reports/summaries/{int(appid)}.json")
        if data is None:
            return None
        return GameSummary.from_api(data, appid=appid)

    def get_counts(self) -> dict:
        return self._get_json("/data/counts.json") or {}
