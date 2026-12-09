#!/usr/bin/env python3
"""
qwen4-turing-lab — Helpers multiplataforma (Linux / macOS), 100% stdlib.

Centraliza tudo que difere entre Linux (NVIDIA/CUDA, /proc, cgroup v2) e
macOS Apple Silicon (Metal, memoria unificada, sysctl, vm_stat), para que
doctor.py / run_safe.py / setup_wizard.py / chat_tui.py / bench_baseline.py
nao precisem espalhar `if sys.platform` pelo codigo.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ── Identificacao do sistema ────────────────────────────────────────────────

def system() -> str:
    """'linux' | 'darwin' | outro (lowercase)."""
    return platform.system().lower()


def is_macos() -> bool:
    return system() == "darwin"


def is_linux() -> bool:
    return system() == "linux"


def is_apple_silicon() -> bool:
    return is_macos() and platform.machine().lower() in ("arm64", "aarch64")


def os_label() -> str:
    if is_macos():
        ver = platform.mac_ver()[0] or "?"
        return f"macOS {ver} ({platform.machine()})"
    if is_linux():
        return f"Linux {platform.release()} ({platform.machine()})"
    return f"{platform.system()} {platform.release()}"


def run_cmd(cmd: List[str], timeout: float = 4.0) -> Optional[str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return None


# ── macOS: sysctl / vm_stat / diskutil ──────────────────────────────────────

def sysctl(name: str) -> Optional[str]:
    if not is_macos():
        return None
    return run_cmd(["sysctl", "-n", name], timeout=2.0)


def sysctl_int(name: str) -> Optional[int]:
    val = sysctl(name)
    if val is None:
        return None
    try:
        return int(val.strip())
    except ValueError:
        return None


def mac_chip_name() -> str:
    """Ex.: 'Apple M1', 'Apple M3 Pro'."""
    return (sysctl("machdep.cpu.brand_string") or platform.processor() or "Apple Silicon").strip()


def mac_cpu_cores() -> Tuple[int, int, int]:
    """(nucleos_performance, nucleos_fisicos, threads_logicas)."""
    logical = sysctl_int("hw.logicalcpu") or os.cpu_count() or 1
    physical = sysctl_int("hw.physicalcpu") or logical
    perf = sysctl_int("hw.perflevel0.physicalcpu") or physical
    return perf, physical, logical


def mac_memory_gb() -> Tuple[float, float]:
    """(total_gb, disponivel_gb) — disponivel ~ free + inactive + speculative + purgeable."""
    total_b = sysctl_int("hw.memsize") or 0
    total_gb = round(total_b / (1024**3), 2)

    out = run_cmd(["vm_stat"], timeout=2.0)
    if not out:
        return total_gb, 0.0
    m_page = re.search(r"page size of (\d+) bytes", out)
    page = int(m_page.group(1)) if m_page else 16384
    pages: Dict[str, int] = {}
    for line in out.splitlines():
        m = re.match(r'^"?([^":]+)"?:\s+(\d+)\.?$', line.strip())
        if m:
            pages[m.group(1).strip().lower()] = int(m.group(2))
    avail_pages = (
        pages.get("pages free", 0)
        + pages.get("pages inactive", 0)
        + pages.get("pages speculative", 0)
        + pages.get("pages purgeable", 0)
    )
    avail_gb = round((avail_pages * page) / (1024**3), 2)
    if total_gb > 0:
        avail_gb = min(avail_gb, total_gb)
    return total_gb, avail_gb


def metal_working_set_gb(total_gb: float) -> float:
    """
    Quanto da memoria unificada o Metal deixa a GPU usar.

    Respeita o override `sudo sysctl iogpu.wired_limit_mb=<MB>` se existir; senao usa
    o padrao observado do macOS (recommendedMaxWorkingSetSize): ~2/3 da RAM em Macs
    de ate ~36 GB e ~3/4 acima disso.
    """
    override_mb = sysctl_int("iogpu.wired_limit_mb") or 0
    if override_mb > 0:
        return round(override_mb / 1024.0, 2)
    frac = 0.67 if total_gb <= 36.0 else 0.75
    return round(total_gb * frac, 2)


# Banda de memoria unificada (GB/s) — especificacoes publicas da Apple por chip.
# Ordem importa: padroes mais especificos primeiro. Valores de chips mais novos
# que nao estejam aqui caem no fallback conservador.
APPLE_BANDWIDTH_GBS: List[Tuple[str, float]] = [
    ("m4 max", 546.0),
    ("m4 pro", 273.0),
    ("m4", 120.0),
    ("m3 ultra", 819.0),
    ("m3 max", 400.0),
    ("m3 pro", 150.0),
    ("m3", 100.0),
    ("m2 ultra", 800.0),
    ("m2 max", 400.0),
    ("m2 pro", 200.0),
    ("m2", 100.0),
    ("m1 ultra", 800.0),
    ("m1 max", 400.0),
    ("m1 pro", 200.0),
    ("m1", 68.0),
    ("m5", 153.0),
]


def apple_bandwidth_gbs(chip_name: str) -> float:
    low = chip_name.lower()
    for pattern, bw in APPLE_BANDWIDTH_GBS:
        if pattern in low:
            return bw
    return 100.0


def mac_storage_is_ssd(path: str = ".") -> bool:
    out = run_cmd(["diskutil", "info", path], timeout=4.0)
    if out and re.search(r"Solid State:\s+Yes", out):
        return True
    # Todo Mac Apple Silicon tem SSD interno NVMe (Apple Fabric)
    return is_apple_silicon()


# ── Memoria e processos (multiplataforma) ───────────────────────────────────

def linux_meminfo_kb() -> Dict[str, int]:
    mem: Dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                mem[k.strip()] = int(v.strip().split()[0])
    except Exception:
        pass
    return mem


def memory_gb() -> Tuple[float, float]:
    """(total_gb, disponivel_gb) em Linux ou macOS."""
    if is_macos():
        return mac_memory_gb()
    mem = linux_meminfo_kb()
    total = round(mem.get("MemTotal", 0) / (1024 * 1024), 2)
    avail = round(mem.get("MemAvailable", mem.get("MemFree", 0)) / (1024 * 1024), 2)
    return total, avail


def find_pid(process_name: str) -> Optional[int]:
    out = run_cmd(["pgrep", "-x", process_name], timeout=1.0)
    if not out:
        return None
    try:
        return int(out.splitlines()[0].strip())
    except ValueError:
        return None


def process_rss_gb(pid: int) -> Optional[float]:
    """RSS total do processo em GB (Linux via /proc, macOS via ps)."""
    if is_linux():
        try:
            status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
            m = re.search(r"VmRSS:\s+(\d+)\s+kB", status)
            if m:
                return round(int(m.group(1)) / (1024 * 1024), 2)
        except Exception:
            return None
        return None
    out = run_cmd(["ps", "-o", "rss=", "-p", str(pid)], timeout=1.0)
    if out:
        try:
            return round(int(out.strip()) / (1024 * 1024), 2)
        except ValueError:
            return None
    return None


def process_mem_split_gb(pid: int) -> Tuple[Optional[float], Optional[float]]:
    """(anon_gb, file_mmap_gb). No macOS so ha RSS total (retornado como anon, mmap=None)."""
    if is_linux():
        try:
            status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
            m_anon = re.search(r"^RssAnon:\s+(\d+)\s+kB", status, re.MULTILINE)
            m_file = re.search(r"^RssFile:\s+(\d+)\s+kB", status, re.MULTILINE)
            anon = round(int(m_anon.group(1)) / (1024 * 1024), 1) if m_anon else None
            filem = round(int(m_file.group(1)) / (1024 * 1024), 1) if m_file else None
            return anon, filem
        except Exception:
            return None, None
    return process_rss_gb(pid), None


# ── Navegador ───────────────────────────────────────────────────────────────

def browser_open_cmd() -> Optional[List[str]]:
    """Comando para abrir URL no navegador padrao, ou None se nao houver sessao grafica."""
    if is_macos() and shutil.which("open"):
        return ["open"]
    if (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) and shutil.which("xdg-open"):
        return ["xdg-open"]
    return None


def open_url(url: str) -> bool:
    cmd = browser_open_cmd()
    if not cmd:
        return False
    try:
        subprocess.Popen(cmd + [url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return True
    except Exception:
        return False


# ── Dicas de instalacao por plataforma ──────────────────────────────────────

def install_hint(packages: List[str]) -> str:
    """Comando sugerido para instalar dependencias de build no SO atual."""
    if not packages:
        return ""
    if is_macos():
        brew = [p for p in packages if p != "xcode-clt"]
        parts = []
        if "xcode-clt" in packages:
            parts.append("xcode-select --install")
        if brew:
            parts.append("brew install " + " ".join(sorted(set(brew))))
        return " && ".join(parts)
    return "sudo apt update && sudo apt install -y " + " ".join(sorted(set(packages)))


if __name__ == "__main__":
    print(os_label())
    print("memory_gb:", memory_gb())
    if is_macos():
        print("chip:", mac_chip_name(), "| cores:", mac_cpu_cores())
        total, _ = mac_memory_gb()
        print("metal working set:", metal_working_set_gb(total), "GB")
    sys.exit(0)
