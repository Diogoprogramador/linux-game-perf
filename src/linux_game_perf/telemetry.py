"""Telemetria local: snapshot do sistema + parser de log do MangoHud.

O MangoHud grava CSV quando `MANGOHUD=1` com log ativado; os nomes de
coluna variam entre versões, então o parser usa aliases e ignora
colunas extras / linhas inválidas.
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import time
from dataclasses import dataclass


@dataclass
class TelemetrySample:
    timestamp: float = 0.0
    cpu_pct: float = 0.0
    ram_pct: float = 0.0
    ram_used_gb: float = 0.0
    gpu_pct: float | None = None
    vram_used_gb: float | None = None
    cpu_temp_c: float | None = None
    gpu_temp_c: float | None = None
    fps: float | None = None

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _meminfo() -> tuple[float, float]:
    """(usada_gb, pct) a partir de /proc/meminfo."""
    values = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    values[parts[0][:-1]] = float(parts[1])  # kB
    except (OSError, ValueError):
        return 0.0, 0.0
    total = values.get("MemTotal", 0.0)
    avail = values.get("MemAvailable", 0.0)
    if total <= 0:
        return 0.0, 0.0
    used_gb = (total - avail) / (1024 * 1024)
    return round(used_gb, 2), round((total - avail) / total * 100, 1)


def _thermal_cpu_temp() -> float | None:
    try:
        zones = sorted(os.listdir("/sys/class/thermal"))
    except OSError:
        return None
    for zone in zones:
        base = f"/sys/class/thermal/{zone}"
        try:
            with open(os.path.join(base, "type"), encoding="utf-8") as fh:
                kind = fh.read().strip().lower()
            if "cpu" not in kind and "x86" not in kind:
                continue
            with open(os.path.join(base, "temp"), encoding="utf-8") as fh:
                return round(int(fh.read().strip()) / 1000.0, 1)
        except (OSError, ValueError):
            continue
    return None


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _to_float_or_none(text) -> float | None:
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def read_amd_gpu(drm_root: str = "/sys/class/drm") -> tuple[float | None, float | None]:
    """(busy %, VRAM usada GB) via sysfs do amdgpu; (None, None) sem AMD."""
    try:
        entries = sorted(os.listdir(drm_root))
    except OSError:
        return None, None
    for entry in entries:
        if not entry.startswith("card") or "-" in entry:
            continue
        device = os.path.join(drm_root, entry, "device")
        gpu_pct = _to_float_or_none(_read_text(os.path.join(device, "gpu_busy_percent")))
        vram_bytes = _to_float_or_none(_read_text(os.path.join(device, "mem_info_vram_used")))
        if gpu_pct is not None:
            vram_gb = round(vram_bytes / (1024**3), 2) if vram_bytes is not None else None
            return gpu_pct, vram_gb
    return None, None


def parse_nvidia_smi_csv(text: str) -> tuple[float | None, float | None]:
    """Parseia 'utilization.gpu,memory.used' (MiB) do nvidia-smi."""
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            util = _to_float_or_none(parts[0])
            mem_mib = _to_float_or_none(parts[1])
            if util is not None:
                vram_gb = round(mem_mib / 1024, 2) if mem_mib is not None else None
                return util, vram_gb
    return None, None


def read_gpu_utilization() -> tuple[float | None, float | None]:
    """Utilização/VRAM da GPU: sysfs AMD primeiro, nvidia-smi como reserva."""
    gpu_pct, vram_gb = read_amd_gpu()
    if gpu_pct is not None:
        return gpu_pct, vram_gb
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3)
            return parse_nvidia_smi_csv(out.stdout or "")
        except Exception:
            return None, None
    return gpu_pct, vram_gb


def snapshot() -> TelemetrySample:
    """Foto instantânea. Usa psutil se disponível; senão /proc + loadavg."""
    cpu_pct = 0.0
    gpu_pct = None
    vram_used_gb = None
    cpu_temp = None
    gpu_temp = None
    ram_used, ram_pct = _meminfo()
    try:
        with open("/proc/loadavg", encoding="utf-8") as fh:
            load1 = float(fh.read().split()[0])
        cpu_pct = round(min(100.0, load1 / max(1, os.cpu_count() or 1) * 100), 1)
    except (OSError, ValueError, IndexError):
        pass
    try:
        import psutil  # opcional

        cpu_pct = round(psutil.cpu_percent(interval=0.1), 1)
        vm = psutil.virtual_memory()
        ram_used, ram_pct = round(vm.used / (1024**3), 2), round(vm.percent, 1)
        try:
            temps = psutil.sensors_temperatures()
            for entries in temps.values():
                for e in entries:
                    name = (e.label or "").lower()
                    if "cpu" in name or "core" in name:
                        cpu_temp = cpu_temp or float(e.current)
                    elif "gpu" in name or "edge" in name or "junction" in name:
                        gpu_temp = gpu_temp or float(e.current)
        except Exception:
            pass
    except Exception:
        pass
    if cpu_temp is None:
        cpu_temp = _thermal_cpu_temp()
    if gpu_pct is None or vram_used_gb is None:
        gpu_util, gpu_vram = read_gpu_utilization()
        if gpu_pct is None:
            gpu_pct = gpu_util
        if vram_used_gb is None:
            vram_used_gb = gpu_vram
    return TelemetrySample(
        cpu_pct=cpu_pct, ram_pct=ram_pct, ram_used_gb=ram_used,
        gpu_pct=gpu_pct, vram_used_gb=vram_used_gb,
        cpu_temp_c=cpu_temp, gpu_temp_c=gpu_temp,
    )


_ALIASES = {
    "fps": ("fps", "fps_avg", "framerate", "frame_rate"),
    "cpu_pct": ("cpu_load", "cpu_usage", "cpu", "cpu_util"),
    "cpu_temp_c": ("cpu_temp", "cpu_temperature"),
    "gpu_pct": ("gpu_load", "gpu_usage", "gpu_util", "gpu"),
    "gpu_temp_c": ("gpu_temp", "gpu_temperature"),
    "ram_mb": ("ram", "ram_used", "memory_ram"),
    "vram_mb": ("vram", "vram_used", "gpu_memory"),
}


def _to_float(value) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def parse_mangohud_log(text: str) -> list[TelemetrySample]:
    if not text or "fps" not in text.splitlines()[0].lower():
        return []
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return []
    header = {h.strip().lower(): h for h in reader.fieldnames if h}
    samples: list[TelemetrySample] = []
    for row in reader:
        lowered = {(k or "").strip().lower(): v for k, v in row.items()}
        vals = {}
        for field, aliases in _ALIASES.items():
            for alias in aliases:
                if alias in header:
                    vals[field] = _to_float(lowered.get(header[alias]))
                    break
        if vals.get("fps") is None:
            continue  # linha suja: nunca inventar FPS
        ram_mb, vram_mb = vals.get("ram_mb"), vals.get("vram_mb")
        samples.append(TelemetrySample(
            cpu_pct=vals.get("cpu_pct") or 0.0,
            cpu_temp_c=vals.get("cpu_temp_c"),
            gpu_pct=vals.get("gpu_pct"),
            gpu_temp_c=vals.get("gpu_temp_c"),
            ram_used_gb=round(ram_mb / 1024, 2) if ram_mb and ram_mb > 200 else (ram_mb or 0.0),
            vram_used_gb=round(vram_mb / 1024, 2) if vram_mb and vram_mb > 200 else vram_mb,
            fps=vals["fps"],
        ))
    return samples


def _avg(values) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def _max(values) -> float | None:
    vals = [v for v in values if v is not None]
    return round(max(vals), 2) if vals else None


def summarize_samples(samples: list[TelemetrySample]) -> dict:
    fps_values = sorted(s.fps for s in samples if s.fps is not None)
    fps_1pct_low = None
    if fps_values:
        k = max(1, int(len(fps_values) * 0.01))
        fps_1pct_low = round(sum(fps_values[:k]) / k, 2)
    return {
        "samples": len(samples),
        "fps_avg": _avg([s.fps for s in samples]),
        "fps_1pct_low": fps_1pct_low,
        "fps_max": _max([s.fps for s in samples]),
        "cpu_pct_avg": _avg([s.cpu_pct for s in samples]),
        "cpu_pct_max": _max([s.cpu_pct for s in samples]),
        "ram_used_gb_avg": _avg([s.ram_used_gb for s in samples]),
        "ram_used_gb_max": _max([s.ram_used_gb for s in samples]),
        "gpu_pct_avg": _avg([s.gpu_pct for s in samples]),
        "cpu_temp_c_max": _max([s.cpu_temp_c for s in samples]),
        "gpu_temp_c_max": _max([s.gpu_temp_c for s in samples]),
    }


def sample_loop(duration_s: float = 5.0, interval_s: float = 1.0, sampler=snapshot) -> list[TelemetrySample]:
    samples = []
    end = time.monotonic() + max(0.0, duration_s)
    while True:
        samples.append(sampler())
        if time.monotonic() >= end:
            break
        time.sleep(min(interval_s, max(0.0, end - time.monotonic())))
    return samples
