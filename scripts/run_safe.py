#!/usr/bin/env python3
"""
qwen4-turing-lab — Safe Launcher & Flag Guardrails (ik_llama.cpp / llama.cpp)

Objetivo: evitar CUDA OOM, flags quebradas entre forks e armadilhas conhecidas
(como carregar o Engram de 11.5 GB na VRAM ou combinar `-rtr` com CUDA hibrido).

Uso tipico:
  make run-dry                          # Simula, explica cada flag e mostra o comando
  make run MODEL=models/<shard1>.gguf   # Sobe llama-server com guardrails ativos
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Reaproveita deteccao de hardware sanitizada do doctor.py
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from doctor import (  # noqa: E402
    QUANT_PROFILES,
    CPUInfo,
    GPUInfo,
    MemoryInfo,
    StorageInfo,
    default_metal_ctx,
    detect_cpu,
    detect_gpu,
    detect_memory,
    detect_storage,
)
import platform_utils as pu  # noqa: E402


QWEN4_TOTAL_LAYERS = 40


def is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def find_free_port(preferred: int, host: str = "127.0.0.1", max_tries: int = 50) -> int:
    for p in range(preferred, preferred + max_tries):
        if is_port_free(p, host):
            return p
    return preferred


def find_binary(mode: str, explicit_bin: Optional[str]) -> Tuple[Optional[str], str]:
    """Localiza o binario e tenta identificar se e ik_llama.cpp ou llama.cpp."""
    target = "llama-server" if mode == "server" else "llama-cli"

    candidates: List[Tuple[Path, str]] = []
    if explicit_bin:
        candidates.append((Path(explicit_bin), "custom"))

    local = [
        (Path("third_party/ik_llama.cpp/build/bin") / target, "ik_llama.cpp"),
        (Path("third_party/llama.cpp/build/bin") / target, "llama.cpp"),
    ]
    if pu.is_macos():
        # No Mac o alvo e o llama.cpp mainline com Metal
        local.reverse()
    candidates.extend(local)

    for path, hint in candidates:
        if path.exists() and os.access(path, os.X_OK):
            return str(path), hint

    found = shutil.which(target)
    if found:
        return found, "path"

    return None, "not-installed"


def inspect_supported_flags(binary: Optional[str]) -> Tuple[Set[str], str]:
    """Le `--help` do binario real para nunca emitir flags inexistentes."""
    if not binary:
        return set(), "unknown"

    try:
        proc = subprocess.run(
            [binary, "--help"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return set(), "unknown"

    flags = set(re.findall(r"(?<!\w)(--?[a-zA-Z0-9][a-zA-Z0-9_-]*)", help_text))

    # Heuristica de identificacao do fork
    if "-rtr" in flags or "-dple" in flags or "--defer-ple" in flags or "-fmoe" in flags:
        engine_kind = "ik_llama.cpp"
    else:
        engine_kind = "llama.cpp"

    return flags, engine_kind


DISPLAY_HEADROOM_GB = 0.85  # Margem extra para monitor/desktop/compositor nao engasgar
DEFAULT_RAM_HEADROOM_GB = 6.0  # Folga obrigatoria de RAM pro SO/tmux/browser
MOE_CACHE_CPU_SHARE = "0.92"  # Roofline: evita entupir PCIe 3.0 (12 GB/s) mantendo 92% dos misses na DDR4
KV_PROFILE_CHOICES = ("auto", "iq4_nl", "q4_0", "q6_q4", "q8_0", "f16")


METAL_OS_HEADROOM_GB = 1.0  # Margem no working set Metal p/ WindowServer/apps
QWEN4_CORE_GB = 2.85  # Atencao DeltaNet/QSA + shared experts + compute buffer (~2.85 GiB medidos)


def resolve_kv_types(
    ctx_size: int,
    vram_gb: float,
    kv_profile: str = "auto",
    backend: str = "cuda",
    qwen4: bool = True,
) -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    """
    Resolve (type_k, type_v, indexer_type_k, resumo) para Qwen4 (30x DeltaNet + 10x QSA) ou GGUF generico.
    - Linux/CUDA + Qwen4: mantem o indexer QSA em Q8_0 (-ictk q8_0, -188 MiB em 128k sem perda de recall);
      em GPUs <= 8.5 GB e ctx >= 128k, 'auto' usa iq4_nl + ictk q8_0 (validado 6/6 em 66k tokens).
    - macOS/Metal: usa Q8_0 >= 32k ate 24 GB de working set (llama.cpp mainline, sem -ictk).
    - Modelos genericos (nao-Qwen4): nunca emite -ictk; em 'auto' usa Q8_0 apenas em contextos longos.
    """
    prof = (kv_profile or "auto").strip().lower()
    idx_type = "q8_0" if (qwen4 and backend != "metal") else None
    if prof == "f16":
        return None, None, None, "f16"
    if prof == "q8_0":
        return "q8_0", "q8_0", idx_type, "q8_0 + ictk q8_0" if idx_type else "q8_0"
    if prof == "q6_q4":
        return "q6_0", "q4_0", idx_type, "q6_0/q4_0 + ictk q8_0" if idx_type else "q6_0/q4_0"
    if prof == "q4_0":
        return "q4_0", "q4_0", idx_type, "q4_0 + ictk q8_0" if idx_type else "q4_0"
    if prof == "iq4_nl":
        return "iq4_nl", "iq4_nl", idx_type, "iq4_nl + ictk q8_0" if idx_type else "iq4_nl"

    # Modo 'auto'
    if backend == "metal":
        if ctx_size >= 32768 and vram_gb <= 24.0:
            return "q8_0", "q8_0", None, "q8_0 (auto Metal >=32k)"
        return None, None, None, "f16"

    if not qwen4:
        if ctx_size >= 32768 and vram_gb <= 8.5:
            return "q8_0", "q8_0", None, "q8_0 (auto generico >=32k)"
        return None, None, None, "f16"

    # Modo 'auto' calibrado empiricamente no laboratorio (Qwen4 + CUDA)
    if vram_gb <= 8.5:
        if ctx_size >= 131072:
            return "iq4_nl", "iq4_nl", "q8_0", "iq4_nl + ictk q8_0 (auto >=128k)"
        if ctx_size >= 65536:
            return "q8_0", "q8_0", "q8_0", "q8_0 + ictk q8_0 (auto 64k)"
        if ctx_size >= 32768:
            return None, None, "q8_0", "f16 + ictk q8_0 (auto 32k)"
        return None, None, None, "f16"

    if ctx_size >= 131072:
        return "q8_0", "q8_0", "q8_0", "q8_0 + ictk q8_0 (auto >=128k)"
    return None, None, None, "f16"


def estimate_kv_cache_gb(
    ctx_size: int, vram_gb: float, kv_profile: str = "auto", backend: str = "cuda"
) -> float:
    """Estima footprint real (GiB) do KV + indexer QSA + estado fixo DeltaNet (medido no llama_kv_cache_init)."""
    ctk, ctv, ictk, _ = resolve_kv_types(ctx_size, vram_gb, kv_profile=kv_profile, backend=backend, qwen4=True)
    # 30 camadas Gated DeltaNet fixas: ~63 MiB (0.062 GiB)
    fixed_deltanet_gb = 0.062

    # Tamanho medido por 131072 tokens para cada tensor (K ou V) das 10 camadas QSA
    per_128k_half = {
        None: 1.331,      # f16 (~1363 MiB por K ou V)
        "f16": 1.331,
        "q8_0": 0.665,    # 681.33 MiB medidos
        "q6_0": 0.509,    # 521.02 MiB medidos
        "q5_0": 0.431,
        "q4_0": 0.352,    # 360.70 MiB medidos
        "iq4_nl": 0.352,  # 360.70 MiB medidos
    }
    # Indexer QSA (cache_kr + cache_kp) por 131072 tokens: f16 = 400.78 MiB, q8_0 = 212.92 MiB
    per_128k_idx = 0.208 if ictk == "q8_0" else 0.391

    per_128k_total = per_128k_half.get(ctk, 0.665) + per_128k_half.get(ctv, 0.665) + per_128k_idx
    return round(fixed_deltanet_gb + (ctx_size / 131072.0) * per_128k_total, 2)


def compute_auto_moe_cache_mib(
    gpu: GPUInfo, ctx_size: int, n_cpu_moe: int, safe_vram: bool, kv_profile: str = "auto"
) -> int:
    """Calcula orcamento seguro para ClassLRU MoE Cache usando a VRAM livre que sobra apos contexto + monitor."""
    if not gpu.detected or n_cpu_moe <= 0 or gpu.backend != "cuda":
        # ClassLRU (--moe-cache-mib) e uma feature CUDA do ik_llama.cpp
        return 0
    # Medido real na 1660 Super: 2016 MiB modelo + 493 MiB compute + ~125 MiB runtime = ~2.57 GiB
    # Reserva +0.10 GiB extras em ctx >= 128k para pico de workspace no prefill longo (medido em 66k!)
    base_model_gb = 2.70 if ctx_size >= 131072 else 2.60
    kv_gb = estimate_kv_cache_gb(ctx_size, gpu.vram_gb, kv_profile=kv_profile)
    monitor_margin_gb = (DISPLAY_HEADROOM_GB + 0.45) if safe_vram else (DISPLAY_HEADROOM_GB + 0.15)
    spare_gb = gpu.vram_free_gb - (base_model_gb + kv_gb + monitor_margin_gb)
    if spare_gb < 0.35:
        return 0
    # Arredonda para baixo em multiplos de 128 MiB (limite seguro p/ nao encostar no monitor)
    mib = int((spare_gb * 1024) // 128) * 128
    return max(0, min(mib, 16384))


def supports_systemd_memory_cap() -> bool:
    if not pu.is_linux() or not shutil.which("systemd-run"):
        return False
    try:
        proc = subprocess.run(
            ["systemd-run", "--user", "--scope", "-p", "MemoryMax=1G", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=4,
        )
        return proc.returncode == 0
    except Exception:
        return False


def is_qwen4_model(model_path: Path) -> bool:
    """True para o Qwen4-35B-A3B (MoE + Engram). Outros GGUFs rodam em modo generico."""
    return "qwen4" in model_path.name.lower()


def quant_backbone_gb(model_path: Path) -> float:
    """Tamanho do backbone: arquivo real se existir (no Qwen4 o shard 1; o ultimo e o Engram), senao tabela do doctor."""
    try:
        if model_path.exists() and ("-00001-of-" in model_path.name or not is_qwen4_model(model_path)):
            return round(model_path.stat().st_size / (1024**3), 2)
    except OSError:
        pass
    if not is_qwen4_model(model_path):
        return 0.0  # desconhecido (arquivo ainda nao baixado)
    name = model_path.name
    for prof in QUANT_PROFILES:
        if prof["name"].split()[0] in name:
            return float(prof["backbone_gb"])
    return 21.5


def compute_metal_budget(
    gpu: GPUInfo, mem: MemoryInfo, safe_vram: bool, backbone_gb: float, ctx_hint: int
) -> Dict[str, object]:
    """
    Apple Silicon: tudo vive na memoria unificada, mas o Metal so pode alocar o working set
    (~2/3 da RAM). Coloca atencao+shared+o maximo de experts no Metal e manda o resto dos
    experts para a CPU (--n-cpu-moe), que le os mesmos bytes via mmap sem copiar.
    """
    ctx_size = ctx_hint if ctx_hint > 0 else default_metal_ctx(mem.ram_total_gb)
    headroom = METAL_OS_HEADROOM_GB + (0.5 if safe_vram else 0.0)
    # O que o Metal pode usar sem brigar com o macOS (working set e RAM fisica menos ~3 GB)
    usable = round(max(0.0, min(gpu.vram_gb, mem.ram_total_gb - 3.0) - headroom), 2)
    kv_gb = estimate_kv_cache_gb(ctx_size, gpu.vram_gb, kv_profile="auto", backend="metal")
    experts_gb = max(0.1, backbone_gb - QWEN4_CORE_GB)
    room = usable - QWEN4_CORE_GB - kv_gb

    if room >= experts_gb:
        n_cpu_moe = 0
        profile = f"Apple Silicon: backbone inteiro no Metal (~{usable:.1f} GB uteis); Engram no SSD"
    elif room <= 0.3:
        n_cpu_moe = QWEN4_TOTAL_LAYERS
        profile = f"Apple Silicon apertado: atencao+shared no Metal, todos os experts na CPU; Engram no SSD"
    else:
        n_cpu_moe = min(QWEN4_TOTAL_LAYERS, math.ceil(QWEN4_TOTAL_LAYERS * (1.0 - room / experts_gb)))
        profile = (
            f"Apple Silicon: atencao+shared+{QWEN4_TOTAL_LAYERS - n_cpu_moe} camadas de experts no Metal, "
            f"{n_cpu_moe} na CPU; Engram no SSD"
        )
    if backbone_gb > mem.ram_total_gb - 3.0:
        profile += " | backbone > RAM: experts paginados do SSD (lento)"

    return {
        "ngl": 99,
        "n_cpu_moe": n_cpu_moe,
        "ctx_size": ctx_size,
        "usable_vram_gb": usable,
        "profile": profile,
    }


def compute_generic_budget(
    gpu: GPUInfo, mem: MemoryInfo, safe_vram: bool, model_gb: float, ctx_hint: int
) -> Dict[str, object]:
    """
    Modelo denso/qualquer GGUF que nao e o Qwen4: sem experts nem Engram para mover.
    Tudo na GPU (-ngl 99) quando cabe; senao avisa e sugere --ngl menor.
    """
    if gpu.backend == "metal":
        ctx_size = ctx_hint if ctx_hint > 0 else min(32768, default_metal_ctx(mem.ram_total_gb) * 2)
        usable = round(max(0.0, min(gpu.vram_gb, mem.ram_total_gb - 3.0) - METAL_OS_HEADROOM_GB), 2)
    elif gpu.detected:
        ctx_size = ctx_hint if ctx_hint > 0 else 16384
        usable = round(max(0.0, gpu.vram_free_gb - DISPLAY_HEADROOM_GB - (0.45 if safe_vram else 0.0)), 2)
    else:
        return {
            "ngl": 0,
            "n_cpu_moe": 0,
            "ctx_size": ctx_hint if ctx_hint > 0 else 8192,
            "usable_vram_gb": 0.0,
            "profile": "Modelo generico em CPU-only",
        }
    if model_gb <= 0:
        fits = "tamanho desconhecido (baixe o arquivo para o calculo exato)"
    elif model_gb + 1.0 <= usable:
        fits = f"cabe inteiro na GPU ({model_gb:.1f} GB de ~{usable:.1f} GB uteis)"
    else:
        fits = f"NAO cabe inteiro na GPU ({model_gb:.1f} GB vs ~{usable:.1f} GB uteis) — use --ngl menor ou um quant menor"
    return {
        "ngl": 99,
        "n_cpu_moe": 0,
        "ctx_size": ctx_size,
        "usable_vram_gb": usable,
        "profile": f"Modelo generico (sem MoE/Engram do Qwen4): {fits}",
    }


def compute_safe_budget(
    gpu: GPUInfo,
    mem: MemoryInfo,
    safe_vram: bool,
    backbone_gb: float = 21.5,
    ctx_hint: int = 0,
    qwen4: bool = True,
) -> Dict[str, object]:
    """Calcula distribuicao segura usando VRAM LIVRE real (preservando saida de video)."""
    if not qwen4:
        return compute_generic_budget(gpu, mem, safe_vram, backbone_gb, ctx_hint)
    if gpu.backend == "metal":
        return compute_metal_budget(gpu, mem, safe_vram, backbone_gb, ctx_hint)
    if not gpu.detected or gpu.vram_free_gb < 2.5:
        return {
            "ngl": 0,
            "n_cpu_moe": QWEN4_TOTAL_LAYERS,
            "ctx_size": 4096,
            "usable_vram_gb": 0.0,
            "profile": "CPU-only (sem GPU ou VRAM livre insuficiente para manter desktop fluido)",
        }

    headroom = DISPLAY_HEADROOM_GB + (0.45 if safe_vram else 0.0)
    usable_vram = round(max(0.0, gpu.vram_free_gb - headroom), 2)

    if usable_vram >= 21.0:
        return {
            "ngl": 99,
            "n_cpu_moe": 0,
            "ctx_size": 32768,
            "usable_vram_gb": usable_vram,
            "profile": "High-VRAM: backbone inteiro na GPU; Engram fora da VRAM",
        }
    if usable_vram >= 13.5:
        return {
            "ngl": 99,
            "n_cpu_moe": 20 if safe_vram else 16,
            "ctx_size": 16384,
            "usable_vram_gb": usable_vram,
            "profile": "Mid-High VRAM (~16 GB): metade+ dos experts na GPU + folga p/ video",
        }
    if usable_vram >= 9.5:
        return {
            "ngl": 99,
            "n_cpu_moe": 30 if safe_vram else 26,
            "ctx_size": 16384,
            "usable_vram_gb": usable_vram,
            "profile": "Mid VRAM (~12 GB): atencao + bloco de experts na GPU + folga p/ video",
        }
    if usable_vram >= 6.0:
        return {
            "ngl": 99,
            "n_cpu_moe": 36 if safe_vram else 34,
            "ctx_size": 8192,
            "usable_vram_gb": usable_vram,
            "profile": "Compact VRAM (~8 GB): atencao/DeltaNet + shared na GPU, experts na RAM",
        }

    # ~3.0 GB a 5.9 GB livres uteis (inclui GTX 1660 Super 6 GB com monitor ligado!)
    # Com Gated DeltaNet (30/40 camadas de estado fixo), 32k de contexto usa apenas ~809 MiB de KV
    # e deixa >2.0 GB de VRAM livres pro monitor (total ~3.6 GB usados de 6.0 GB)!
    return {
        "ngl": 99,
        "n_cpu_moe": QWEN4_TOTAL_LAYERS,
        "ctx_size": 8192 if (safe_vram or usable_vram < 3.6) else 32768,
        "usable_vram_gb": usable_vram,
        "profile": "6 GB VRAM c/ Monitor (Turing): atencao DeltaNet/QSA + shared na GPU (32k ctx); routed experts na RAM; Engram no NVMe",
    }


def check_guardrails(
    gpu: GPUInfo,
    mem: MemoryInfo,
    storage: StorageInfo,
    model_path: Path,
    ctx_size: int,
    kv_profile: str,
    extra_args: List[str],
    allow_unsafe: bool,
    qwen4: bool = True,
) -> Tuple[List[str], List[str]]:
    """Retorna (warnings, blocking_errors)."""
    warnings: List[str] = []
    errors: List[str] = []

    # 1. Bloqueia -rtr em modo hibrido CUDA com K-quant (armadilha conhecida do ik_llama.cpp)
    if gpu.backend == "cuda" and "-rtr" in extra_args:
        msg = (
            "Flag '-rtr' detectada com GPU ativa: no ik_llama.cpp, '-rtr' em K-quants "
            "pode desativar aceleracao CUDA nas camadas repacked e derrubar o prefill. "
            "Remova '-rtr' ou passe --allow-unsafe se souber exatamente o que esta testando."
        )
        if allow_unsafe:
            warnings.append(msg)
        else:
            errors.append(msg)

    # 2. Alerta se disco for HDD mecanico
    if storage.storage_class == "HDD":
        warnings.append(
            "Armazenamento detectado como HDD mecanico: o streaming do Engram (11.5 GB) "
            "por token ficara muito lento. Prefira NVMe ou SSD SATA."
        )

    # 2b. macOS: nao existe cgroup/choom — sem teto rigido de RAM
    if pu.is_macos():
        warnings.append(
            "macOS nao tem cgroup v2/choom: nao ha teto rigido de RAM para o llama-server. "
            "Feche apps pesados (navegador, IDEs, Docker) e acompanhe a 'Pressao de memoria' no Monitor de Atividade."
        )

    # 3. Contexto alto demais para GPU de 6 GB + aviso se desktop/apps ja ocupam muita VRAM
    if gpu.backend == "cuda" and gpu.vram_used_gb >= 1.2 and gpu.vram_gb <= 8.0:
        warnings.append(
            f"Desktop/apps ja estao consumindo {gpu.vram_used_gb:.2f} GB de VRAM "
            f"(restam {gpu.vram_free_gb:.2f} GB livres). Se notar engasgos no monitor, "
            "feche abas/apps com aceleracao GPU ou use --safe-vram."
        )

    if qwen4 and gpu.backend == "cuda" and gpu.vram_gb <= 8.5:
        est_kv = estimate_kv_cache_gb(ctx_size, gpu.vram_gb, kv_profile=kv_profile, backend=gpu.backend)
        est_left = gpu.vram_free_gb - (2.60 + est_kv)
        if est_left < 0.60:
            warnings.append(
                f"Contexto ({ctx_size:,}) com KV '{kv_profile}' (~{est_kv:.2f} GB) deixa apenas "
                f"~{max(0.0, est_left):.2f} GB livres na VRAM para monitor/browser. "
                "Use --kv-profile iq4_nl (ou auto) ou reduza --ctx."
            )

    # 4. Verifica tamanho do arquivo de modelo vs RAM disponivel (quando arquivo existe)
    if model_path.exists() and gpu.unified_memory:
        size_gb = model_path.stat().st_size / (1024**3)
        if size_gb > mem.ram_total_gb - 3.0:
            warnings.append(
                f"O backbone '{model_path.name}' tem {size_gb:.1f} GB, mais que a RAM util do Mac "
                f"(~{mem.ram_total_gb - 3.0:.1f} GB): parte dos experts sera lida do SSD a cada token (decode lento, "
                "pressao de memoria alta). Prefira um quant menor ou contexto curto."
            )
        elif size_gb > mem.ram_available_gb:
            warnings.append(
                f"O backbone tem {size_gb:.1f} GB e so ha {mem.ram_available_gb:.1f} GB livres agora: "
                "feche apps pesados antes de subir para evitar swap."
            )
    elif model_path.exists():
        size_gb = model_path.stat().st_size / (1024**3)
        headroom = mem.ram_available_gb + max(0.0, gpu.vram_gb - 1.2)
        if size_gb > headroom:
            warnings.append(
                f"O shard '{model_path.name}' tem {size_gb:.1f} GB, acima da memoria livre "
                f"combinada estimada ({headroom:.1f} GB). Feche apps pesados (ex: navegador) "
                "ou use um quant menor (UD-IQ3_XXS / UD-IQ2_XXS) para evitar swap/OOM."
            )

    return warnings, errors


def build_command(
    binary_display: str,
    supported_flags: Set[str],
    engine_kind: str,
    model_path: Path,
    mode: str,
    host: str,
    port: int,
    gpu: GPUInfo,
    cpu: CPUInfo,
    ngl: int,
    n_cpu_moe: int,
    ctx_size: int,
    threads: int,
    moe_cache_mib: int,
    kv_profile: str,
    extra_args: List[str],
    qwen4: bool = True,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Monta comando seguro + lista explicativa (flag, motivo)."""
    # Quando o binario ainda nao existe (dry-run), usa conjunto padrao do engine alvo
    simulated = len(supported_flags) == 0

    def has_flag(flag: str) -> bool:
        if not simulated:
            return flag in supported_flags
        if engine_kind == "ik_llama.cpp":
            return flag in {
                "-m",
                "-ngl",
                "-t",
                "-c",
                "-ot",
                "-ncmoe",
                "--n-cpu-moe",
                "-fa",
                "--flash-attn",
                "-ctk",
                "-ctv",
                "-ictk",
                "-dple",
                "-dexp",
                "--moe-cache-mib",
                "--moe-cache-policy",
                "--moe-cache-cpu-share",
                "--jinja",
                "--reasoning",
                "--reasoning-budget",
                "--host",
                "--port",
            }
        return flag in {
            "-m",
            "-ngl",
            "-t",
            "-c",
            "-ot",
            "-ncmoe",
            "--n-cpu-moe",
            "-fa",
            "--flash-attn",
            "--load-mode",
            "--lazy-mode",
            "-ctk",
            "-ctv",
            "--jinja",
            "--reasoning",
            "--host",
            "--port",
        }

    cmd: List[str] = [binary_display]
    explanations: List[Tuple[str, str]] = []

    cmd.extend(["-m", str(model_path)])
    explanations.append(
        ("-m <modelo.gguf>", "Shard principal do Qwen4-35B-A3B (o 2o shard Engram e carregado automaticamente na mesma pasta)."
         if qwen4 else f"Modelo GGUF generico: {model_path.name}.")
    )

    if mode == "server":
        cmd.extend(["--host", host, "--port", str(port)])
        explanations.append(
            (f"--host {host} --port {port}", "Expoe API OpenAI-compatible localmente (usada pelo `make quality-check`).")
        )
        if has_flag("--jinja"):
            cmd.append("--jinja")
            explanations.append(
                ("--jinja", "Habilita o template Jinja oficial do Qwen4 (suporte a tool calling e controle de thinking).")
            )

    cmd.extend(["-ngl", str(ngl)])
    explanations.append(
        (f"-ngl {ngl}", "Mantem camadas de atencao (Gated DeltaNet + QSA), normas e shared experts na GPU"
         + (" (Metal)." if gpu.backend == "metal" else "."))
    )

    # Guardrail #1: Engram NUNCA vai para a VRAM em placas consumer (< 48 GB) — so existe no Qwen4
    if qwen4 and (not gpu.detected or gpu.vram_gb < 48.0):
        if has_flag("-ot"):
            cmd.extend(["-ot", "per_layer_token_embd=CPU"])
            explanations.append(
                ("-ot per_layer_token_embd=CPU", "GUARDRAIL: impede a tabela Engram (11.5 GB) de tentar entrar na VRAM e causar CUDA OOM.")
            )
        if has_flag("-dple"):
            cmd.append("-dple")
            explanations.append(
                ("-dple", "GUARDRAIL RAM: mantem a tabela Engram (10.7 GiB) no NVMe em vez de carregar na RAM.")
            )
        elif has_flag("--load-mode"):
            cmd.extend(["--load-mode", "mmap"])
            explanations.append(
                ("--load-mode mmap", "Mapeia o Engram direto do NVMe/SSD sem copiar 11.5 GB inteiros para a RAM.")
            )
            if has_flag("--lazy-mode"):
                cmd.extend(["--lazy-mode", "on"])
                explanations.append(
                    ("--lazy-mode on", "GUARDRAIL RAM: le as linhas do Engram sob demanda do SSD (llama.cpp mainline, guia Unsloth).")
                )
        if has_flag("-dexp"):
            cmd.append("-dexp")
            explanations.append(
                ("-dexp", "Carrega experts sob demanda via mmap no Linux (evita pico de RAM na inicializacao).")
            )

    # Guardrail #2: Offload dos experts MoE para a RAM conforme budget de VRAM
    if qwen4 and n_cpu_moe > 0 and gpu.detected and ngl > 0:
        if has_flag("--n-cpu-moe"):
            cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])
            explanations.append(
                (f"--n-cpu-moe {n_cpu_moe}", f"Mantem experts MoE de {n_cpu_moe}/{QWEN4_TOTAL_LAYERS} camadas "
                 + (f"na CPU para caber nos {gpu.vram_gb:.0f} GB de working set Metal." if gpu.backend == "metal"
                    else f"na RAM para caber nos {gpu.vram_gb:.0f} GB de VRAM."))
            )
        elif has_flag("-ncmoe"):
            cmd.extend(["-ncmoe", str(n_cpu_moe)])
            explanations.append(
                (f"-ncmoe {n_cpu_moe}", f"Mantem experts MoE de {n_cpu_moe}/{QWEN4_TOTAL_LAYERS} camadas na RAM para caber nos {gpu.vram_gb:.0f} GB de VRAM.")
            )
        elif has_flag("-ot"):
            cmd.extend(["-ot", ".ffn_.*_exps.=CPU"])
            explanations.append(
                ("-ot .ffn_.*_exps.=CPU", "Fallback universal: mantem todos os routed experts na RAM/CPU e atencao na GPU.")
            )

    cmd.extend(["-c", str(ctx_size)])
    explanations.append(
        (f"-c {ctx_size}", "Janela de contexto calibrada para a VRAM disponivel (Gated DeltaNet mantem KV leve).")
    )

    cmd.extend(["-t", str(threads)])
    explanations.append(
        (f"-t {threads}", f"Usa os {threads} nucleos "
         + ("de performance do Apple Silicon" if gpu.backend == "metal" else "fisicos da CPU")
         + (" para calcular os experts offloaded sem thrashing." if gpu.backend == "metal"
            else " para calcular os experts offloaded sem thrashing de SMT."))
    )

    # Flash Attention + KV Cache & Indexer QSA calibrados para VRAM disponivel
    if gpu.detected and ngl > 0:
        if has_flag("-fa"):
            cmd.extend(["-fa", "on"])
            explanations.append(
                ("-fa on", "Ativa Flash Attention nas camadas QSA para economizar VRAM no contexto.")
            )
        ctk, ctv, ictk, kv_desc = resolve_kv_types(
            ctx_size, gpu.vram_gb, kv_profile=kv_profile, backend=gpu.backend, qwen4=qwen4
        )
        already_kv = any(f in extra_args for f in ("-ctk", "--cache-type-k", "-ctv", "--cache-type-v"))
        already_ictk = any(f in extra_args for f in ("-ictk", "--indexer-cache-type-k"))
        if (not already_kv) and ctk and ctv and has_flag("-ctk") and has_flag("-ctv"):
            cmd.extend(["-ctk", ctk, "-ctv", ctv])
            if qwen4:
                kv_est = estimate_kv_cache_gb(ctx_size, gpu.vram_gb, kv_profile=kv_profile, backend=gpu.backend)
                kv_note = f"Perfil KV ({kv_desc}): encolhe o KV das 10 camadas QSA (~{kv_est:.2f} GB total c/ indexer), liberando ClassLRU ou 256k."
            else:
                kv_note = f"Perfil KV ({kv_desc}): reduz uso de VRAM/memoria no contexto longo."
            explanations.append((f"-ctk {ctk} -ctv {ctv}", kv_note))
        if qwen4 and (not already_ictk) and ictk and has_flag("-ictk"):
            cmd.extend(["-ictk", ictk])
            explanations.append(
                (
                    f"-ictk {ictk}",
                    "Quantiza o indexer K-cache do Qwen4 (QSA) de f16 para 8-bit (-188 MiB em 128k, 100% recall em 66k tokens).",
                )
            )

    # Descoberta Roofline: ClassLRU MoE VRAM Cache + cpu-share 0.92 (+70% a +80% no decode sem entupir PCIe 3.0!)
    already_cache = any(f == "--moe-cache-mib" for f in extra_args)
    if qwen4 and (not already_cache) and moe_cache_mib > 0 and has_flag("--moe-cache-mib"):
        cmd.extend(["--moe-cache-mib", str(moe_cache_mib)])
        if has_flag("--moe-cache-policy"):
            cmd.extend(["--moe-cache-policy", "classlru"])
        if has_flag("--moe-cache-cpu-share"):
            cmd.extend(["--moe-cache-cpu-share", MOE_CACHE_CPU_SHARE])
        explanations.append(
            (
                f"--moe-cache-mib {moe_cache_mib} (classlru, cs={MOE_CACHE_CPU_SHARE})",
                "TURBO ROOFLINE: mantem experts mais quentes na GDDR6 (336 GB/s) sem saturar PCIe 3.0.",
            )
        )

    if extra_args:
        cmd.extend(extra_args)
        explanations.append((" ".join(extra_args), "Flags extras informadas manualmente pelo usuario."))

    return cmd, explanations


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launcher seguro com guardrails de VRAM/Engram para ik_llama.cpp e llama.cpp"
    )
    parser.add_argument("--model", default="", help="Caminho do shard principal .gguf (vazio = usa quant do perfil salvo)")
    parser.add_argument("--mode", choices=["server", "cli"], default="server")
    parser.add_argument("--bin", dest="explicit_bin", default=None, help="Caminho explicito do binario")
    parser.add_argument("--engine", choices=["auto", "ik_llama.cpp", "llama.cpp"], default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="0 = usa porta do perfil (padrao 8080) ou proxima livre")
    parser.add_argument("--open-browser", action="store_true", help="Abre a interface Web na porta real assim que o servidor subir")
    parser.add_argument("--ctx", type=int, default=0, help="Sobrescreve contexto salvo no perfil")
    parser.add_argument("--ncmoe", type=int, default=-1, help="Sobrescreve camadas MoE na CPU")
    parser.add_argument("--ngl", type=int, default=-1, help="Sobrescreve camadas na GPU (-ngl); util em modelos genericos grandes")
    parser.add_argument("--threads", type=int, default=0, help="Sobrescreve threads CPU (padrao: nucleos fisicos)")
    parser.add_argument("--safe-vram", action="store_true", help="Modo ultra-conservador de VRAM (evita OOM em uso paralelo)")
    parser.add_argument("--kv-profile", choices=list(KV_PROFILE_CHOICES) + [""], default="", help="Perfil de quantizacao do KV+indexer (vazio = perfil salvo ou auto)")
    parser.add_argument("--moe-cache-mib", type=int, default=-1, help="-1 = automatico (usa VRAM sobrando apos ctx+monitor); 0 = desativado")
    parser.add_argument("--ram-headroom", type=float, default=-1.0, help="Folga minima de RAM livre (GiB; padrao: perfil ou 6.0)")
    parser.add_argument("--no-cgroup", action="store_true", help="Desativa teto rigido via systemd-run cgroup v2")
    parser.add_argument("--extra-args", default="", help="Flags extras opcionais")
    parser.add_argument("--allow-unsafe", action="store_true", help="Permite continuar mesmo com combinacoes bloqueadas")
    parser.add_argument("--dry-run", action="store_true", help="Apenas exibe o plano, guardrails e comando sem executar")
    args = parser.parse_args()

    gpu = detect_gpu()
    cpu = detect_cpu()
    mem = detect_memory(cpu)
    storage = detect_storage(".")

    # Carrega preferencias salvas pelo make setup / make doctor / make config
    profile_file = Path("results/.hardware_profile.json")
    saved_profile: Dict[str, object] = {}
    if profile_file.exists():
        try:
            saved_profile = json.loads(profile_file.read_text(encoding="utf-8"))
        except Exception:
            saved_profile = {}

    # Se nao passou --ctx e ainda nao escolheu um contexto default (e e terminal interativo), pergunta 1x e salva!
    if (
        args.ctx <= 0
        and (not args.dry_run)
        and (not saved_profile.get("configured_by_user"))
        and sys.stdin.isatty()
    ):
        from setup_wizard import ask_choice, build_ctx_options  # noqa: E402
        print("\n[Configuracao inicial rapida] Qual contexto padrao voce quer salvar?")
        ctx_opts, rec_idx = build_ctx_options(
            gpu.vram_free_gb, gpu.detected, backend=gpu.backend, ram_total_gb=mem.ram_total_gb
        )
        chosen_ctx = int(ask_choice("Contexto padrao", ctx_opts, default_idx=rec_idx))
        saved_profile["recommended_ctx"] = chosen_ctx
        saved_profile["configured_by_user"] = True
        profile_file.parent.mkdir(parents=True, exist_ok=True)
        profile_file.write_text(json.dumps(saved_profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[OK] Contexto padrao {chosen_ctx} salvo em {profile_file} (altere depois com `make config` ou `/config`).\n")

    binary, bin_source = find_binary(args.mode, args.explicit_bin)
    supported_flags, detected_engine = inspect_supported_flags(binary)

    if args.engine != "auto":
        engine_kind = args.engine
    elif detected_engine != "unknown":
        engine_kind = detected_engine
    else:
        engine_kind = "llama.cpp" if gpu.backend == "metal" else "ik_llama.cpp"

    if args.model:
        model_path = Path(args.model)
    else:
        q = str(saved_profile.get("recommended_quant", "UD-IQ4_XS") or "UD-IQ4_XS")
        model_path = Path(f"models/{q}/Qwen4-35B-A3B-{q}-00001-of-00002.gguf")
    backbone_gb = quant_backbone_gb(model_path)
    qwen4 = is_qwen4_model(model_path)

    saved_ctx = int(saved_profile.get("recommended_ctx", 0) or 0)
    # Em modelos genericos (nao-Qwen4), nao herda o 128k/256k salvo do Qwen4 (DeltaNet) sem --ctx explicito
    requested_ctx = args.ctx if args.ctx > 0 else (saved_ctx if qwen4 else 0)
    budget = compute_safe_budget(
        gpu, mem, args.safe_vram, backbone_gb=backbone_gb, ctx_hint=requested_ctx, qwen4=qwen4
    )
    ngl = args.ngl if args.ngl >= 0 else int(budget["ngl"])
    n_cpu_moe = args.ncmoe if args.ncmoe >= 0 else int(budget["n_cpu_moe"])
    ctx_size = requested_ctx if requested_ctx > 0 else int(budget["ctx_size"])
    ram_headroom = (
        args.ram_headroom
        if args.ram_headroom >= 0
        else float(saved_profile.get("ram_headroom_gb", DEFAULT_RAM_HEADROOM_GB) or DEFAULT_RAM_HEADROOM_GB)
    )
    threads = args.threads if args.threads > 0 else max(1, cpu.physical_cores)
    extra_list = shlex.split(args.extra_args) if args.extra_args.strip() else []

    saved_kv_profile = str(saved_profile.get("kv_profile", "auto") or "auto")
    kv_profile = args.kv_profile if args.kv_profile else saved_kv_profile

    warnings, errors = check_guardrails(
        gpu, mem, storage, model_path, ctx_size, kv_profile, extra_list, args.allow_unsafe, qwen4=qwen4
    )

    # Resolve porta: perfil/CLI -> se ocupada por outro processo, pega a proxima livre!
    requested_port = args.port if args.port > 0 else int(saved_profile.get("preferred_port", 8080) or 8080)
    effective_port = requested_port
    if args.mode == "server" and (not args.dry_run) and (not is_port_free(requested_port, args.host)):
        effective_port = find_free_port(requested_port + 1, args.host)
        warnings.append(
            f"Porta {requested_port} ja esta em uso por outro servico — alternando automaticamente para porta livre {effective_port}."
        )

    saved_cache_mode = str(saved_profile.get("moe_cache_mode", "auto") or "auto")
    if args.moe_cache_mib >= 0:
        moe_cache_mib = args.moe_cache_mib
    elif saved_cache_mode == "off":
        moe_cache_mib = 0
    else:
        moe_cache_mib = compute_auto_moe_cache_mib(gpu, ctx_size, n_cpu_moe, args.safe_vram, kv_profile=kv_profile)

    binary_display = binary or (
        f"third_party/{engine_kind}/build/bin/{'llama-server' if args.mode == 'server' else 'llama-cli'}"
    )
    cmd, explanations = build_command(
        binary_display=binary_display,
        supported_flags=supported_flags,
        engine_kind=engine_kind,
        model_path=model_path,
        mode=args.mode,
        host=args.host,
        port=effective_port,
        gpu=gpu,
        cpu=cpu,
        ngl=ngl,
        n_cpu_moe=n_cpu_moe,
        ctx_size=ctx_size,
        threads=threads,
        moe_cache_mib=moe_cache_mib,
        kv_profile=kv_profile,
        extra_args=extra_list,
        qwen4=qwen4,
    )

    print("=" * 76)
    print("  qwen4-turing-lab — Safe Launcher & Flag Guardrails")
    print("=" * 76)
    print(f"  Perfil HW  : {budget['profile']}")
    print(f"  Engine     : {engine_kind} ({'binario detectado' if binary else 'simulacao / ainda nao compilado'})")
    if gpu.backend == "metal":
        print(
            f"  GPU / Mem  : {gpu.name} | working set Metal ~{gpu.vram_gb:.1f} GB de {mem.ram_total_gb:.0f} GB "
            f"(orcamento util: ~{budget['usable_vram_gb']} GB | modelo: "
            f"{f'~{backbone_gb:.1f} GB' if backbone_gb > 0 else 'nao baixado'})"
        )
    else:
        print(
            f"  GPU / VRAM : {gpu.name} | {gpu.vram_free_gb:.2f}/{gpu.vram_gb:.2f} GB livres "
            f"(orcamento util: ~{budget['usable_vram_gb']} GB | reserva p/ monitor: ~{DISPLAY_HEADROOM_GB:.2f} GB)"
        )
    print(f"  RAM / Disk : {mem.ram_available_gb:.1f} GB RAM livres | {storage.storage_class}")

    if warnings:
        print("\n[AVISOS DE SEGURANCA]")
        for w in warnings:
            print(f"  ! {w}")

    if errors:
        print("\n[BLOQUEADO PELO GUARDRAIL]")
        for e in errors:
            print(f"  X {e}")
        return 2

    # Protecao de sessao no Linux:
    # 1) choom -n +900: se OOM atuar, mata apenas o LLM
    # 2) systemd-run cgroup v2 MemoryHigh/MemoryMax: teto fisico de RAM deixando --ram-headroom livre!
    exec_cmd = cmd
    if pu.is_linux() and shutil.which("choom"):
        exec_cmd = ["choom", "-n", "+900", "--"] + exec_cmd
        explanations.insert(
            0,
            ("choom -n +900 --", "GUARDRAIL SO: protege seu tmux/terminal/desktop caso o OOM killer precise atuar (mata so o LLM)."),
        )

    ram_cap_gib = int(max(4.0, mem.ram_available_gb - ram_headroom))
    ram_high_gib = max(4, ram_cap_gib - 2)
    if (not args.no_cgroup) and supports_systemd_memory_cap():
        exec_cmd = [
            "systemd-run",
            "--user",
            "--scope",
            "-p",
            f"MemoryHigh={ram_high_gib}G",
            "-p",
            f"MemoryMax={ram_cap_gib}G",
            "-p",
            "MemorySwapMax=0",
            "--",
        ] + exec_cmd
        explanations.insert(
            0,
            (
                f"cgroup MemoryMax={ram_cap_gib}G (Swap=0)",
                f"GUARDRAIL KERNEL: teto rigido de RAM garantindo ~{ram_headroom:.0f} GiB livres pro sistema (zero swap).",
            ),
        )

    print("\n[POR QUE CADA FLAG ESTA AQUI]")
    for flag_str, reason in explanations:
        print(f"  {flag_str:<32} -> {reason}")

    print("\n[COMANDO GERADO]")
    print("  " + " ".join(shlex.quote(tok) for tok in exec_cmd))

    if args.dry_run:
        if not binary:
            print("\n[INFO] Binario ainda nao compilado. Rode: make setup")
        return 0

    if not binary:
        print("\n[ERRO] Binario nao encontrado. Compile primeiro com: make setup")
        return 1

    if not model_path.exists():
        print(f"\n[ERRO] Modelo nao encontrado: {model_path}")
        print("Baixe com: make download (ou veja opcoes em: make download-help)")
        return 1

    if args.open_browser and args.mode == "server":
        url = f"http://{args.host}:{effective_port}"
        opener_cmd = pu.browser_open_cmd()
        if opener_cmd:
            # Dispara helper leve em sessao separada que espera /health na porta real e abre o browser
            wait_open = (
                "import time, urllib.request, subprocess; "
                "op = urllib.request.build_opener(urllib.request.ProxyHandler({})); "
                f"url = {url!r}; "
                "ok = False\n"
                "for _ in range(600):\n"
                "  try:\n"
                "    r = op.open(url + '/health', timeout=1)\n"
                "    if r.status == 200: ok = True; break\n"
                "  except Exception: time.sleep(0.5)\n"
                f"if ok: subprocess.Popen({opener_cmd!r} + [url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            )
            subprocess.Popen(
                [sys.executable, "-c", wait_open],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        else:
            print(f"[INFO] Interface Web disponivel em: {url}")

    print(f"\n[INFO] Iniciando execucao segura em http://{args.host}:{effective_port} (Ctrl+C para encerrar)...", flush=True)
    # Usa os.execvp para substituir o processo Python diretamente pelo comando,
    # garantindo propagacao limpa de Ctrl+C / SIGTERM sem deixar filhos orfaos.
    os.execvp(exec_cmd[0], exec_cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
