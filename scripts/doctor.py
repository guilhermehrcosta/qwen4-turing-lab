#!/usr/bin/env python3
"""
qwen4-turing-lab — Hardware & Feasibility Doctor

Inspeciona GPU, CPU, RAM, NVMe/SSD, espaco em disco e toolchain local para
estimar viabilidade, alocacao de memoria (VRAM / RAM / NVMe), tok/s esperado
e trade-off de qualidade para rodar Qwen4-35B-A3B (+ 20.5B Engram).

Privacidade: nao coleta hostname, username, IPs, seriais de hardware ou paths
absolutos no output JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import platform_utils as pu  # noqa: E402


# Perfis conhecidos de quantizacao Unsloth GGUF para Qwen4-35B-A3B
# Engram IQ4_NL separado = ~11.52 GB (streaming direto do SSD/NVMe)
ENGRAM_IQ4_GB = 11.52

QUANT_PROFILES = [
    {
        "name": "UD-IQ4_XS",
        "bits_effective": 4.25,
        "backbone_gb": 21.5,
        "active_gb_per_tok": 1.65,
        "quality_score": "Alta (95-98% do FP16)",
        "quality_note": "Melhor equilibrio para codigo, raciocinio e JSON estrito.",
    },
    {
        "name": "UD-IQ3_XXS",
        "bits_effective": 3.15,
        "backbone_gb": 17.5,
        "active_gb_per_tok": 1.25,
        "quality_score": "Boa (90-94%)",
        "quality_note": "Bom meio-termo quando RAM ou disco estao mais apertados.",
    },
    {
        "name": "UD-IQ2_XXS",
        "bits_effective": 2.35,
        "backbone_gb": 13.8,
        "active_gb_per_tok": 0.92,
        "quality_score": "Media (80-87%)",
        "quality_note": "Mais rapido, mas ja apresenta erros em codigo fino e JSON.",
    },
    {
        "name": "IQ1_S / ~1.5-bit",
        "bits_effective": 1.65,
        "backbone_gb": 10.2,
        "active_gb_per_tok": 0.65,
        "quality_score": "Experimental (<78%)",
        "quality_note": "Uso extremo de memoria baixa; degradacao perceptivel.",
    },
]

# Estimativas conservadoras de largura de banda de VRAM (GB/s) por GPU comum
KNOWN_GPU_BANDWIDTH_GBS: List[Tuple[str, float, bool]] = [
    # (padrao lowercase no nome, banda GB/s, tem_tensor_cores)
    ("1660 super", 336.0, False),
    ("1660 ti", 288.0, False),
    ("1660", 192.0, False),
    ("1650 super", 192.0, False),
    ("1650", 128.0, False),
    ("1080 ti", 484.0, False),
    ("1080", 320.0, False),
    ("1070", 256.0, False),
    ("1060", 192.0, False),
    ("2060 super", 448.0, True),
    ("2060", 336.0, True),
    ("2070", 448.0, True),
    ("2080 ti", 616.0, True),
    ("2080", 448.0, True),
    ("3060 ti", 448.0, True),
    ("3060", 360.0, True),
    ("3070", 448.0, True),
    ("3080", 760.0, True),
    ("3090", 936.0, True),
    ("4060 ti", 288.0, True),
    ("4060", 272.0, True),
    ("4070 super", 504.0, True),
    ("4070", 504.0, True),
    ("4080", 717.0, True),
    ("4090", 1008.0, True),
    ("5070", 672.0, True),
    ("5080", 960.0, True),
    ("5090", 1792.0, True),
]


@dataclass
class GPUInfo:
    detected: bool
    name: str
    vram_gb: float
    vram_used_gb: float
    vram_free_gb: float
    compute_cap: str
    driver_version: str
    has_tensor_cores: bool
    est_bandwidth_gbs: float
    supports_dp4a: bool
    backend: str = "none"  # cuda | metal | none
    unified_memory: bool = False  # Apple Silicon: VRAM e RAM sao o mesmo pool


@dataclass
class CPUInfo:
    model: str
    physical_cores: int
    logical_threads: int
    avx2: bool
    avx512: bool
    fma: bool
    f16c: bool


@dataclass
class MemoryInfo:
    ram_total_gb: float
    ram_available_gb: float
    est_ram_bandwidth_gbs: float


@dataclass
class StorageInfo:
    free_gb: float
    total_gb: float
    has_nvme: bool
    has_ssd: bool
    storage_class: str  # NVMe | SATA_SSD | HDD | UNKNOWN


def run_cmd(cmd: List[str], timeout: int = 4) -> Optional[str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return None


def detect_gpu() -> GPUInfo:
    out = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out and pu.is_apple_silicon():
        return detect_apple_gpu()
    if not out:
        return GPUInfo(
            detected=False,
            name="Nenhuma GPU NVIDIA detectada",
            vram_gb=0.0,
            vram_used_gb=0.0,
            vram_free_gb=0.0,
            compute_cap="N/A",
            driver_version="N/A",
            has_tensor_cores=False,
            est_bandwidth_gbs=0.0,
            supports_dp4a=False,
        )

    first_line = out.splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    name = parts[0] if len(parts) > 0 else "NVIDIA GPU"
    vram_mib = float(parts[1]) if len(parts) > 1 else 0.0
    vram_used_mib = float(parts[2]) if len(parts) > 2 else 0.0
    vram_free_mib = float(parts[3]) if len(parts) > 3 else max(0.0, vram_mib - vram_used_mib)
    driver = parts[4] if len(parts) > 4 else "unknown"
    cc = parts[5] if len(parts) > 5 else "0.0"

    vram_gb = round(vram_mib / 1024.0, 2)
    vram_used_gb = round(vram_used_mib / 1024.0, 2)
    vram_free_gb = round(vram_free_mib / 1024.0, 2)
    name_low = name.lower()

    est_bw = 250.0
    has_tc = False
    matched = False
    for pattern, bw, tc in KNOWN_GPU_BANDWIDTH_GBS:
        if pattern in name_low:
            est_bw = bw
            has_tc = tc
            matched = True
            break

    if not matched:
        try:
            cc_val = float(cc)
            has_tc = cc_val >= 7.0 and ("gtx" not in name_low)
            est_bw = 400.0 if cc_val >= 8.0 else 280.0
        except ValueError:
            has_tc = False

    try:
        cc_num = float(cc)
        dp4a = cc_num >= 6.1
    except ValueError:
        dp4a = False

    return GPUInfo(
        detected=True,
        name=name,
        vram_gb=vram_gb,
        vram_used_gb=vram_used_gb,
        vram_free_gb=vram_free_gb,
        compute_cap=cc,
        driver_version=driver,
        has_tensor_cores=has_tc,
        est_bandwidth_gbs=est_bw,
        supports_dp4a=dp4a,
        backend="cuda",
        unified_memory=False,
    )


def detect_apple_gpu() -> GPUInfo:
    """
    Apple Silicon (Metal): a 'VRAM' e o working set que o macOS libera para a GPU dentro
    da memoria unificada (~2/3 da RAM em Macs ate 36 GB). 'Livre' = min(working set, RAM
    disponivel agora), ja que GPU e CPU disputam o mesmo pool.
    """
    chip = pu.mac_chip_name()
    total_gb, avail_gb = pu.mac_memory_gb()
    ws_gb = pu.metal_working_set_gb(total_gb)
    free_gb = round(min(ws_gb, avail_gb), 2) if avail_gb > 0 else ws_gb
    return GPUInfo(
        detected=True,
        name=f"{chip} GPU (Metal, memoria unificada)",
        vram_gb=ws_gb,
        vram_used_gb=round(max(0.0, ws_gb - free_gb), 2),
        vram_free_gb=free_gb,
        compute_cap="metal",
        driver_version=f"macOS {platform.mac_ver()[0] or '?'}",
        has_tensor_cores=False,
        est_bandwidth_gbs=pu.apple_bandwidth_gbs(chip),
        supports_dp4a=False,
        backend="metal",
        unified_memory=True,
    )


def detect_cpu() -> CPUInfo:
    model = platform.processor() or "Unknown CPU"
    logical = os.cpu_count() or 1
    physical = max(1, logical // 2)
    flags = set()

    if pu.is_macos():
        perf, phys, logi = pu.mac_cpu_cores()
        # Em Apple Silicon usamos so os nucleos de performance para os experts na CPU
        # (os de eficiencia atrasam o decode). NEON/FMA estao sempre presentes no arm64.
        return CPUInfo(
            model=pu.mac_chip_name(),
            physical_cores=perf if pu.is_apple_silicon() else phys,
            logical_threads=logi,
            avx2=False,
            avx512=False,
            fma=pu.is_apple_silicon(),
            f16c=False,
        )

    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            m_name = re.search(r"model name\s*:\s*(.+)", content)
            if m_name:
                model = m_name.group(1).strip()
            m_cores = re.search(r"cpu cores\s*:\s*(\d+)", content)
            if m_cores:
                physical = int(m_cores.group(1))
            m_flags = re.search(r"flags\s*:\s*(.+)", content)
            if m_flags:
                flags = set(m_flags.group(1).split())
        except OSError:
            pass

    return CPUInfo(
        model=model,
        physical_cores=physical,
        logical_threads=logical,
        avx2="avx2" in flags,
        avx512=("avx512f" in flags),
        fma=("fma" in flags),
        f16c=("f16c" in flags),
    )


def detect_memory(cpu: CPUInfo) -> MemoryInfo:
    total_gb = 0.0
    avail_gb = 0.0

    if pu.is_macos():
        total_gb, avail_gb = pu.mac_memory_gb()
        bw = pu.apple_bandwidth_gbs(pu.mac_chip_name()) if pu.is_apple_silicon() else 36.0
        return MemoryInfo(ram_total_gb=total_gb, ram_available_gb=avail_gb, est_ram_bandwidth_gbs=bw)

    if os.path.exists("/proc/meminfo"):
        try:
            mem: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        k = parts[0].strip()
                        v = int(parts[1].strip().split()[0])
                        mem[k] = v
            total_gb = round(mem.get("MemTotal", 0) / (1024 * 1024), 2)
            avail_gb = round(
                mem.get("MemAvailable", mem.get("MemFree", 0)) / (1024 * 1024), 2
            )
        except Exception:
            pass

    # Estimativa conservadora de banda real efetiva em dual-channel (GB/s)
    # DDR5 (CPUs mais novas com AVX-512) ~55-70 GB/s; DDR4 desktop ~32-42 GB/s
    est_bw = 58.0 if cpu.avx512 else 36.0

    return MemoryInfo(
        ram_total_gb=total_gb,
        ram_available_gb=avail_gb,
        est_ram_bandwidth_gbs=est_bw,
    )


def detect_storage(path: str = ".") -> StorageInfo:
    usage = shutil.disk_usage(path)
    free_gb = round(usage.free / (1024**3), 1)
    total_gb = round(usage.total / (1024**3), 1)

    has_nvme = False
    has_ssd = False

    if pu.is_macos():
        ssd = pu.mac_storage_is_ssd(path)
        return StorageInfo(
            free_gb=free_gb,
            total_gb=total_gb,
            has_nvme=ssd and pu.is_apple_silicon(),
            has_ssd=ssd,
            storage_class="NVMe" if (ssd and pu.is_apple_silicon()) else ("SATA_SSD" if ssd else "UNKNOWN"),
        )

    lsblk_out = run_cmd(["lsblk", "-d", "-n", "-o", "NAME,ROTA,TRAN"])
    if lsblk_out:
        for line in lsblk_out.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                name = parts[0]
                rota = parts[1]
                tran = parts[2].lower() if len(parts) >= 3 else ""
                if name.startswith("loop") or name.startswith("sr"):
                    continue
                if tran == "nvme" or name.startswith("nvme"):
                    has_nvme = True
                    has_ssd = True
                elif rota == "0":
                    has_ssd = True

    if has_nvme:
        s_class = "NVMe"
    elif has_ssd:
        s_class = "SATA_SSD"
    else:
        s_class = "HDD" if lsblk_out else "UNKNOWN"

    return StorageInfo(
        free_gb=free_gb,
        total_gb=total_gb,
        has_nvme=has_nvme,
        has_ssd=has_ssd,
        storage_class=s_class,
    )


def detect_toolchain() -> Dict[str, bool]:
    tools = [
        "git",
        "gcc",
        "g++",
        "clang",
        "cmake",
        "ninja",
        "nvcc",
        "python3",
        "llama-cli",
        "llama-bench",
        "llama-server",
        "hf",
        "huggingface-cli",
    ]
    if pu.is_macos():
        tools.extend(["brew", "xcrun"])
    return {t: (shutil.which(t) is not None) for t in tools}


def estimate_quant(
    profile: dict, gpu: GPUInfo, cpu: CPUInfo, mem: MemoryInfo, storage: StorageInfo
) -> dict:
    if gpu.unified_memory:
        return estimate_quant_unified(profile, gpu, mem, storage)

    backbone_gb = profile["backbone_gb"]
    disk_needed_gb = round(backbone_gb + ENGRAM_IQ4_GB, 1)

    # Usa VRAM LIVRE real descontando ~0.8 GB de respiro para monitor/desktop/buffers CUDA
    usable_vram = max(0.0, gpu.vram_free_gb - 0.8) if gpu.detected else 0.0
    # Reserva ~3 GB de RAM pro SO e buffers
    usable_ram = max(0.0, mem.ram_available_gb - 2.0)
    combined_mem = usable_vram + usable_ram

    disk_ok = storage.free_gb >= (disk_needed_gb + 2.0)
    engram_fast = storage.storage_class in ("NVMe", "SATA_SSD")

    # Fracao do backbone que cabe na VRAM
    vram_fraction = min(1.0, usable_vram / backbone_gb) if backbone_gb > 0 else 0.0

    # Em Qwen4-35B-A3B, atenção + shared experts (~15-20% dos bytes ativos) tendem
    # a ficar prioritariamente na GPU mesmo com 6 GB de VRAM.
    active_gb = profile["active_gb_per_tok"]
    if gpu.detected and usable_vram >= 3.5:
        active_on_gpu_frac = min(1.0, max(vram_fraction, 0.22))
    elif gpu.detected and usable_vram >= 2.0:
        active_on_gpu_frac = min(1.0, max(vram_fraction, 0.12))
    else:
        active_on_gpu_frac = 0.0

    active_gpu_gb = active_gb * active_on_gpu_frac
    active_cpu_gb = active_gb * (1.0 - active_on_gpu_frac)

    # Eficiencia realista de banda em inferencia (decode):
    # GPU ~65% da banda teorica, CPU ~60-70% (AVX2/AVX-512)
    gpu_eff_bw = gpu.est_bandwidth_gbs * 0.65 if gpu.detected else 1.0
    cpu_eff_bw = mem.est_ram_bandwidth_gbs * (0.72 if cpu.avx512 else 0.62 if cpu.avx2 else 0.40)

    time_gpu = (active_gpu_gb / gpu_eff_bw) if active_gpu_gb > 0 else 0.0
    time_cpu = (active_cpu_gb / cpu_eff_bw) if active_cpu_gb > 0 else 0.0

    # Overhead fixo por token (sync GPU<->CPU + lookup Engram no SSD/NVMe)
    engram_overhead_s = 0.002 if storage.storage_class == "NVMe" else 0.008 if storage.storage_class == "SATA_SSD" else 0.060
    sync_overhead_s = 0.006 if (active_gpu_gb > 0 and active_cpu_gb > 0) else 0.002

    total_time_s = time_gpu + time_cpu + engram_overhead_s + sync_overhead_s
    tok_s_mid = 1.0 / total_time_s if total_time_s > 0 else 0.0
    tok_s_low = round(tok_s_mid * 0.78, 1)
    tok_s_high = round(tok_s_mid * 1.18, 1)

    # Ganho potencial teorico da engine custom (cache LRU de experts quentes na VRAM
    # + fusao Gated DeltaNet em shared memory) quando existe VRAM >= 4 GB em modo hibrido
    if gpu.detected and 0.15 < active_on_gpu_frac < 0.95:
        custom_low = round(tok_s_low * 1.25, 1)
        custom_high = round(tok_s_high * 1.55, 1)
        custom_est = f"{custom_low}–{custom_high} tok/s (se cache LRU bater >=40%)"
    elif active_on_gpu_frac >= 0.95:
        custom_est = f"{round(tok_s_low * 1.15, 1)}–{round(tok_s_high * 1.35, 1)} tok/s (fusao de kernels)"
    else:
        custom_est = "Ganho limitado (gargalo puro na DDR4/CPU)"

    # Classificacao de viabilidade
    if not engram_fast and storage.storage_class == "HDD":
        status = "LENTO (HDD)"
    elif combined_mem >= backbone_gb + 1.5 and disk_ok:
        status = "RECOMENDADO" if profile["name"] == "UD-IQ4_XS" else "VIAVEL"
    elif combined_mem >= backbone_gb - 1.0 and disk_ok:
        status = "APERTADO"
    elif combined_mem >= backbone_gb and not disk_ok:
        status = "FALTA DISCO"
    else:
        status = "INVIAVEL (RAM+VRAM)"

    # Placement legivel
    if active_on_gpu_frac >= 0.98:
        placement = "Backbone 100% VRAM | Engram no SSD/NVMe"
    elif active_on_gpu_frac > 0:
        placement = f"Atencao+Shared na VRAM (~{usable_vram:.1f} GB) | Experts na RAM | Engram no {storage.storage_class}"
    else:
        placement = f"Backbone na RAM (CPU) | Engram no {storage.storage_class}"

    return {
        "quant": profile["name"],
        "backbone_gb": backbone_gb,
        "engram_gb": ENGRAM_IQ4_GB,
        "disk_needed_gb": disk_needed_gb,
        "disk_ok": disk_ok,
        "status": status,
        "placement": placement,
        "baseline_tok_s_range": f"{tok_s_low}–{tok_s_high} tok/s",
        "custom_potential": custom_est,
        "quality": profile["quality_score"],
        "quality_note": profile["quality_note"],
    }


def estimate_quant_unified(profile: dict, gpu: GPUInfo, mem: MemoryInfo, storage: StorageInfo) -> dict:
    """
    Estimativa para memoria unificada (Apple Silicon / Metal).

    Nao soma 'VRAM + RAM' (e o mesmo pool). O backbone vive na RAM via mmap; o que nao
    couber na RAM fisica (descontando ~3 GB do macOS) e paginado do SSD a cada token.
    O Engram fica no SSD via `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`.
    """
    backbone_gb = profile["backbone_gb"]
    disk_needed_gb = round(backbone_gb + ENGRAM_IQ4_GB, 1)
    disk_ok = storage.free_gb >= (disk_needed_gb + 2.0)

    # Viabilidade: RAM total (apps podem ser fechados) menos ~3 GB do macOS
    usable_ram = max(0.0, mem.ram_total_gb - 3.0)
    # Velocidade: na pratica sobram ~4.5 GB a menos (macOS, apps, KV cache e page cache do Engram)
    speed_ram = max(0.0, mem.ram_total_gb - 4.5)
    ram_fraction = min(1.0, speed_ram / backbone_gb) if backbone_gb > 0 else 0.0

    active_gb = profile["active_gb_per_tok"]
    in_ram_gb = active_gb * ram_fraction
    from_ssd_gb = active_gb * (1.0 - ram_fraction)

    # Metal atinge ~60% da banda teorica no decode; SSD Apple em leituras aleatorias ~2.5 GB/s
    eff_bw = max(1.0, gpu.est_bandwidth_gbs * 0.60)
    ssd_bw = 2.5 if storage.storage_class == "NVMe" else 0.8
    total_time_s = (in_ram_gb / eff_bw) + (from_ssd_gb / ssd_bw) + 0.002 + 0.002
    tok_s_mid = 1.0 / total_time_s if total_time_s > 0 else 0.0
    tok_s_low = round(tok_s_mid * 0.55, 1)  # macOS + apps abertos disputam a mesma RAM
    tok_s_high = round(tok_s_mid * 1.10, 1)

    if usable_ram >= backbone_gb + 1.5 and disk_ok:
        status = "RECOMENDADO" if profile["name"] == "UD-IQ4_XS" else "VIAVEL"
    elif usable_ram >= backbone_gb - 1.0 and disk_ok:
        status = "APERTADO"
    elif not disk_ok and usable_ram >= backbone_gb - 1.0:
        status = "FALTA DISCO"
    elif disk_ok:
        status = "LENTO (SSD)"
    else:
        status = "INVIAVEL (RAM+DISCO)"

    ws = gpu.vram_gb
    if backbone_gb + 0.5 <= ws:
        placement = f"Backbone inteiro no working set Metal (~{ws:.1f} GB) | Engram no SSD"
    else:
        placement = (
            f"Atencao+shared+parte dos experts no Metal (~{ws:.1f} GB) | resto dos experts na CPU "
            f"(--n-cpu-moe){' + paginacao do SSD' if ram_fraction < 1.0 else ''} | Engram no SSD"
        )

    return {
        "quant": profile["name"],
        "backbone_gb": backbone_gb,
        "engram_gb": ENGRAM_IQ4_GB,
        "disk_needed_gb": disk_needed_gb,
        "disk_ok": disk_ok,
        "status": status,
        "placement": placement,
        "baseline_tok_s_range": f"{tok_s_low}–{tok_s_high} tok/s",
        "custom_potential": "N/A no Metal (ClassLRU e o patch SM 7.5 sao exclusivos de CUDA)",
        "quality": profile["quality_score"],
        "quality_note": profile["quality_note"],
    }


def print_doctor(gpu: GPUInfo, cpu: CPUInfo, mem: MemoryInfo, storage: StorageInfo, tools: Dict[str, bool], estimates: List[dict]) -> None:
    print("=" * 76)
    print("  qwen4-turing-lab — Diagnostico de Infraestrutura & Viabilidade")
    print("=" * 76)
    print("\n[1] HARDWARE DETECTADO")
    print(f"  Sistema    : {pu.os_label()}")
    if gpu.detected and gpu.backend == "metal":
        print(f"  GPU        : {gpu.name}")
        print(
            f"  Memoria    : {mem.ram_total_gb:.1f} GB unificada | working set Metal ~{gpu.vram_gb:.1f} GB "
            f"({gpu.vram_free_gb:.1f} GB livres agora)"
        )
        print(f"  Banda      : ~{gpu.est_bandwidth_gbs:.0f} GB/s (memoria unificada, compartilhada com a CPU)")
    elif gpu.detected:
        tc_str = "SIM" if gpu.has_tensor_cores else "NAO (prefill mais modesto; decode usa banda GDDR)"
        dp4a_str = "SIM (INT8 rapido)" if gpu.supports_dp4a else "NAO"
        print(f"  GPU        : {gpu.name}")
        print(
            f"  VRAM / CC  : {gpu.vram_gb:.2f} GB total | {gpu.vram_free_gb:.2f} GB livres "
            f"({gpu.vram_used_gb:.2f} GB desktop/apps) | SM {gpu.compute_cap} | Driver {gpu.driver_version}"
        )
        print(f"  Banda VRAM : ~{gpu.est_bandwidth_gbs:.0f} GB/s (estimada) | Tensor Cores: {tc_str}")
        print(f"  CUDA dp4a  : {dp4a_str}")
    else:
        print(f"  GPU        : {gpu.name}")

    isa = [k for k, v in [("AVX2", cpu.avx2), ("AVX-512", cpu.avx512), ("FMA", cpu.fma), ("F16C", cpu.f16c)] if v]
    print(f"  CPU        : {cpu.model}")
    print(f"  Nucleos    : {cpu.physical_cores} fisicos / {cpu.logical_threads} threads | ISA: {', '.join(isa) or 'basica'}")
    if gpu.unified_memory:
        print(f"  RAM        : {mem.ram_available_gb:.1f} GB disponiveis agora de {mem.ram_total_gb:.1f} GB (mesmo pool da GPU)")
    else:
        print(f"  RAM        : {mem.ram_total_gb:.1f} GB total | {mem.ram_available_gb:.1f} GB disponiveis (~{mem.est_ram_bandwidth_gbs:.0f} GB/s est.)")
    print(f"  Disco      : {storage.free_gb:.1f} GB livres / {storage.total_gb:.1f} GB | Classe: {storage.storage_class}")

    print("\n[2] TOOLCHAIN LOCAL")
    present = [k for k, v in tools.items() if v]
    missing = [k for k, v in tools.items() if not v]
    print(f"  Instalado  : {', '.join(present) or 'nenhum'}")
    print(f"  Faltando   : {', '.join(missing) or 'nada!'}")

    print("\n[3] RESUMO DE VIABILIDADE PARA QWEN4-35B-A3B (+ 20.5B ENGRAM)")
    print_estimate_table(estimates)

    # Gargalos e dica pratica
    print("\n[4] DIAGNOSTICO DE GARGALOS & PROXIMO PASSO")
    if gpu.backend == "metal":
        print("  * Perfil detectado: APPLE SILICON (Metal + memoria unificada).")
        print("  * Engine: llama.cpp mainline com Metal (o ik_llama.cpp e o patch SM 7.5 sao para CUDA).")
        print("  * Engram fica no SSD via `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`.")
        if mem.ram_total_gb < 24.0:
            print(f"  * ATENCAO: {mem.ram_total_gb:.0f} GB de RAM e pouco para um 35B. Use UD-IQ2_XXS, contexto curto,")
            print("    feche apps pesados e espere decode lento (experts paginados do SSD) e qualidade reduzida.")
        if not tools.get("cmake"):
            print("  * Para compilar o llama.cpp: xcode-select --install && brew install cmake")
    elif gpu.detected and gpu.vram_gb <= 8.0 and mem.ram_total_gb >= 24.0:
        print("  * Perfil detectado: HIBRIDO (VRAM enxuta + RAM abundante).")
        print("  * Seu maior trunfo: 32 GB+ de RAM segura o backbone inteiro em Q4 sem")
        print("    precisar destruir qualidade com 1-bit; o NVMe segura os 11.5 GB do Engram.")
        print("  * Seu gargalo principal no decode: banda da RAM DDR4 para experts offloaded.")
        if not gpu.has_tensor_cores:
            print("  * Nota Turing/GTX (sem Tensor Cores): foque em kernels __dp4a / half2")
            print("    e cache LRU de experts quentes na VRAM de 336 GB/s na Fase 2.")
    elif gpu.detected and gpu.vram_gb >= 20.0:
        print("  * Perfil detectado: HIGH-VRAM. O backbone UD-IQ4_XS cabe quase inteiro na GPU!")
    elif not gpu.detected:
        print("  * Perfil detectado: CPU-ONLY. Prefill sera mais lento, mas MoE (~3B ativos)")
        print("    ainda consegue velocidades usaveis com AVX2/AVX-512 + Engram em NVMe.")

    if storage.free_gb < 35.0:
        print(f"  * ATENCAO DISCO: apenas {storage.free_gb:.1f} GB livres. Libere espaco para ~35 GB")
        print("    se quiser baixar UD-IQ4_XS (~21.5 GB) + Engram IQ4_NL (~11.5 GB).")
    if not tools.get("nvcc") and gpu.detected and gpu.backend == "cuda":
        print("  * Para compilar llama.cpp com CUDA ou a engine Fase 2, instale o CUDA Toolkit (nvcc) + cmake.")


def print_estimate_table(estimates: List[dict]) -> None:
    print()
    header = f"  {'Quant':<16} {'Disco*':<9} {'Status':<14} {'Est. Baseline':<17} {'Qualidade'}"
    print(header)
    print("  " + "-" * 72)
    for e in estimates:
        print(
            f"  {e['quant']:<16} {e['disk_needed_gb']:>5.1f} GB  "
            f"{e['status']:<14} {e['baseline_tok_s_range']:<17} {e['quality']}"
        )
    print("\n  *Disco inclui backbone + Engram IQ4_NL (11.52 GB) via mmap/streaming do SSD.")
    print("\n  Alocacao & potencial da Engine Custom (Fase 2):")
    for e in estimates:
        print(f"   - {e['quant']}: {e['placement']}")
        print(f"     Qualidade: {e['quality_note']}")
        print(f"     Potencial Fase 2: {e['custom_potential']}")


def build_profile_summary(
    gpu: GPUInfo,
    mem: MemoryInfo,
    storage: StorageInfo,
    tools: Dict[str, bool],
    estimates: List[dict],
    ctx_override: int = 0,
) -> dict:
    """Gera perfil sanitizado salvo em results/.hardware_profile.json para guiar setup/download/cli/web."""
    viable = [e for e in estimates if e["status"] in ("RECOMENDADO", "VIAVEL", "APERTADO")]
    recommended_quant = viable[0]["quant"].split()[0] if viable else "UD-IQ2_XXS"
    feasible = len(viable) > 0 and storage.storage_class != "HDD"

    if gpu.backend == "metal":
        cuda_arch = "metal"
    elif gpu.detected and gpu.compute_cap not in ("N/A", "0.0"):
        cuda_arch = gpu.compute_cap.replace(".", "").strip()
    else:
        cuda_arch = "cpu"

    # Maior contexto seguro mantendo ~1.0 GB+ de folga pro monitor/browser (KV Q8_0 em >= 64k)
    if ctx_override > 0:
        rec_ctx = ctx_override
    elif gpu.backend == "metal":
        rec_ctx = default_metal_ctx(mem.ram_total_gb)
    elif gpu.detected and gpu.vram_free_gb >= 5.0:
        rec_ctx = 131072
    elif gpu.detected and gpu.vram_free_gb >= 4.0:
        rec_ctx = 65536
    elif gpu.detected and gpu.vram_free_gb >= 3.2:
        rec_ctx = 32768
    else:
        rec_ctx = 8192

    blockers: List[str] = []
    if not viable:
        blockers.append(
            f"Espaco em disco ({storage.free_gb:.1f} GB livres) ou RAM ({mem.ram_available_gb:.1f} GB) "
            "insuficientes para os quants padrao."
        )
    if storage.storage_class == "HDD":
        blockers.append("Armazenamento detectado como HDD mecanico (streaming do Engram ficara lento).")

    return {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": pu.system(),
        "backend": gpu.backend,
        "recommended_engine": "llama.cpp" if gpu.backend == "metal" else "ik_llama.cpp",
        "feasible": feasible,
        "recommended_quant": recommended_quant,
        "recommended_cuda_arch": cuda_arch,
        "recommended_ctx": rec_ctx,
        "gpu_name": gpu.name,
        "vram_gb": gpu.vram_gb,
        "ram_total_gb": mem.ram_total_gb,
        "disk_free_gb": storage.free_gb,
        "storage_class": storage.storage_class,
        "has_cmake": tools.get("cmake", False),
        "has_nvcc": tools.get("nvcc", False),
        "blockers": blockers,
    }


def default_metal_ctx(ram_total_gb: float) -> int:
    """Contexto padrao para Apple Silicon (KV cache disputa a mesma memoria unificada)."""
    if ram_total_gb >= 48.0:
        return 65536
    if ram_total_gb >= 30.0:
        return 32768
    if ram_total_gb >= 22.0:
        return 16384
    return 8192


def save_hardware_profile(profile: dict, path: Path = Path("results/.hardware_profile.json")) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnostico e estimativa de viabilidade para Qwen4-35B-A3B")
    parser.add_argument("--mode", choices=["doctor", "estimate"], default="doctor")
    parser.add_argument("--json", action="store_true", help="Emite JSON sanitizado (sem dados pessoais)")
    parser.add_argument("--ctx", type=int, default=0, help="Fixa um contexto padrao especifico no perfil salvo")
    parser.add_argument("--no-save", action="store_true", help="Nao salva results/.hardware_profile.json")
    args = parser.parse_args()

    gpu = detect_gpu()
    cpu = detect_cpu()
    mem = detect_memory(cpu)
    storage = detect_storage(".")
    tools = detect_toolchain()
    estimates = [estimate_quant(p, gpu, cpu, mem, storage) for p in QUANT_PROFILES]
    profile_summary = build_profile_summary(gpu, mem, storage, tools, estimates, ctx_override=args.ctx)

    if not args.no_save and args.mode == "doctor":
        save_hardware_profile(profile_summary)

    if args.json:
        payload = {
            "gpu": asdict(gpu),
            "cpu": asdict(cpu),
            "memory": asdict(mem),
            "storage": asdict(storage),
            "toolchain": tools,
            "estimates": estimates,
            "profile": profile_summary,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "estimate":
        print("=" * 76)
        print("  qwen4-turing-lab — Estimativa por Quantizacao (Qwen4-35B-A3B + Engram)")
        print("=" * 76)
        print_estimate_table(estimates)
        return 0

    print_doctor(gpu, cpu, mem, storage, tools, estimates)
    if not args.no_save:
        print(
            f"\n[OK] Perfil salvo em results/.hardware_profile.json "
            f"(quant={profile_summary['recommended_quant']} | backend={profile_summary['recommended_cuda_arch']} | ctx={profile_summary['recommended_ctx']})."
        )
        print("     `make cli`, `make web` e `make full` ja usam esse perfil automaticamente!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
