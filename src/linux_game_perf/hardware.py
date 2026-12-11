"""Detecção de hardware local — somente stdlib, tolerante a falhas.

Ordem de fontes: /proc/cpuinfo, /proc/meminfo, lspci, glxinfo,
nvidia-smi (se existir), /etc/os-release e variáveis de sessão.
Nada aqui levanta exceção por ferramenta ausente: campo desconhecido
vira "unknown"/None.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass, field


def parse_cpuinfo(text: str) -> tuple[str, int]:
    model = "unknown"
    cores = 0
    processors = 0
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "model name" and value:
            model = value
        elif key == "cpu cores" and value.isdigit():
            cores = int(value)
        elif key == "processor":
            processors += 1
    if cores <= 0:
        cores = processors or (os.cpu_count() or 1)
    return model, cores


def parse_meminfo_mb(text: str) -> int:
    """Retorna MemTotal em kB (como está em /proc/meminfo)."""
    m = re.search(r"MemTotal:\s*(\d+)", text)
    return int(m.group(1)) if m else 0


def parse_lspci(text: str) -> tuple[str, str]:
    """Extrai (modelo, vendor) da primeira linha VGA/3D do lspci."""
    for line in text.splitlines():
        low = line.lower()
        if "vga" not in low and "3d controller" not in low and "display" not in low:
            continue
        vendor = "unknown"
        if "nvidia" in low:
            vendor = "nvidia"
        elif "advanced micro devices" in low or "[amd/ati]" in low or "radeon" in low:
            vendor = "amd"
        elif "intel" in low:
            vendor = "intel"
        brackets = re.findall(r"\[([^\]]+)\]", line)
        model = brackets[-1] if brackets else line.split(":", 2)[-1].strip()
        return model.strip(), vendor
    return "unknown", "unknown"


def gpu_score_from_name(name: str) -> float:
    """Score heurístico 0..1 de capacidade gráfica pelo nome da GPU.

    É uma feature para o modelo, não um benchmark. Ordenação importa
    mais que o valor absoluto.
    """
    n = (name or "").lower()
    if not n or n == "unknown":
        return 0.25
    # Integradas primeiro (evita falso positivo de "iris"/"uhd").
    if any(k in n for k in ("uhd graphics", "hd graphics", "intel gma", "integrated")):
        return 0.15
    if "iris xe" in n:
        return 0.30
    if "rtx" in n:
        m = re.search(r"rtx\s*(\d)", n)
        gen = int(m.group(1)) if m else 2
        return {5: 0.97, 4: 0.90, 3: 0.82, 2: 0.72}.get(gen, 0.75)
    if "gtx" in n:
        m = re.search(r"gtx\s*(\d)", n)
        gen = int(m.group(1)) if m else 1
        return {16: 0.55}.get(gen, 0.45 if gen == 1 else 0.35)
    if re.search(r"\bgt\s*(1030|710|730|740)\b", n) or n.strip().startswith("gt "):
        return 0.22  # dedicada de entrada: acima da integrada, abaixo de qualquer GTX
    if "rx " in n or "radeon" in n:
        m = re.search(r"rx\s*(\d)", n)
        gen = int(m.group(1)) if m else 5
        return {9: 0.95, 7: 0.85, 6: 0.74, 5: 0.58}.get(gen, 0.50)
    if "arc" in n and "intel" in n:
        return 0.65
    if "vega" in n:
        return 0.50
    if "radeon" in n:
        return 0.40
    return 0.25


@dataclass
class HardwareProfile:
    cpu_model: str = "unknown"
    cpu_cores: int = 1
    cpu_threads: int | None = None
    ram_gb: float = 8.0
    gpu_model: str = "unknown"
    gpu_vendor: str = "unknown"
    vram_gb: float | None = None
    kernel: str = ""
    distro: str = "unknown"
    driver: str = "unknown"
    display_server: str = "unknown"

    def __post_init__(self):
        if not self.cpu_threads:
            self.cpu_threads = self.cpu_cores

    def gpu_score(self) -> float:
        return gpu_score_from_name(self.gpu_model)

    def to_dict(self) -> dict:
        data = dict(self.__dict__)
        data["gpu_score"] = round(self.gpu_score(), 3)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "HardwareProfile":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in (data or {}).items() if k in known})


def _run(cmd: list[str], timeout: float = 5.0) -> str:
    if not shutil.which(cmd[0]):
        return ""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout or ""
    except Exception:
        return ""


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    except OSError:
        return ""


def detect_hardware() -> HardwareProfile:
    cpu_model, cpu_cores = parse_cpuinfo(_read("/proc/cpuinfo"))
    threads_text = _read("/proc/cpuinfo")
    cpu_threads = threads_text.count("processor") or os.cpu_count() or cpu_cores
    mem_kb = parse_meminfo_mb(_read("/proc/meminfo"))
    ram_gb = round(mem_kb / (1024 * 1024), 1) if mem_kb else 0.0

    gpu_model, gpu_vendor = parse_lspci(_run(["lspci"]))
    driver = "unknown"
    vram_gb = None
    if gpu_vendor == "nvidia":
        out = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader,nounits"])
        if out.strip():
            parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
            if parts:
                gpu_model = parts[0]
            if len(parts) > 1:
                driver = parts[1]
            if len(parts) > 2 and parts[2].isdigit():
                vram_gb = round(int(parts[2]) / 1024, 1)
    if gpu_model == "unknown":
        glx = _run(["glxinfo"])
        m = re.search(r"OpenGL renderer string:\s*(.+)", glx)
        if m:
            gpu_model = m.group(1).strip()
            gpu_vendor = gpu_score_vendor(gpu_model)
    if gpu_vendor == "amd" and driver == "unknown":
        driver = "mesa (provável)"

    distro = "unknown"
    for line in _read("/etc/os-release").splitlines():
        if line.startswith("ID="):
            distro = line.split("=", 1)[1].strip().strip('"')
            break

    if os.environ.get("WAYLAND_DISPLAY"):
        display = "wayland"
    elif os.environ.get("DISPLAY"):
        display = "x11"
    elif os.environ.get("XDG_SESSION_TYPE") in ("wayland", "x11"):
        display = os.environ["XDG_SESSION_TYPE"]
    else:
        display = "unknown"

    return HardwareProfile(
        cpu_model=cpu_model,
        cpu_cores=cpu_cores,
        cpu_threads=cpu_threads,
        ram_gb=ram_gb or 8.0,
        gpu_model=gpu_model,
        gpu_vendor=gpu_vendor,
        vram_gb=vram_gb,
        kernel=platform.release() or "unknown",
        distro=distro,
        driver=driver,
        display_server=display,
    )


def gpu_score_vendor(name: str) -> str:
    n = (name or "").lower()
    if "nvidia" in n or "geforce" in n:
        return "nvidia"
    if "radeon" in n or "amd" in n:
        return "amd"
    if "intel" in n:
        return "intel"
    return "unknown"
