#!/usr/bin/env python3
"""
qwen4-turing-lab — Interactive Setup & Config Wizard (TUI)

Guia passo a passo em terminal puro (100% Python stdlib):
  1) Diagnostico automatico de GPU, VRAM livre, CPU, RAM, NVMe e disco
  2) Escolha interativa da quantizacao (com recomendacao)
  3) Escolha interativa do contexto padrao (32k / 64k / 128k com estimativa real de VRAM livre)
  4) Folga minima de RAM mantida livre pro SO (cgroup v2)
  5) Compilacao automatica do ik_llama.cpp (+ patch SM 7.5) e .venv
  6) Download opcional dos shards do modelo escolhido em models/

Modos:
  python3 scripts/setup_wizard.py               # Wizard completo (make setup / make install)
  python3 scripts/setup_wizard.py --config-only # Apenas altera quant/ctx/RAM padrao (make config)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from doctor import (  # noqa: E402
    QUANT_PROFILES,
    build_profile_summary,
    detect_cpu,
    detect_gpu,
    detect_memory,
    detect_storage,
    detect_toolchain,
    estimate_quant,
    save_hardware_profile,
)

C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_CYAN = "\033[36m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_RED = "\033[31m"
C_MAGENTA = "\033[35m"

PROFILE_PATH = Path("results/.hardware_profile.json")


def banner(title: str) -> None:
    w = min(84, max(50, shutil.get_terminal_size((80, 24)).columns - 1))
    print(f"\n{C_DIM}{'─' * w}{C_RESET}")
    print(f"{C_BOLD}{C_CYAN}  {title}{C_RESET}")
    print(f"{C_DIM}{'─' * w}{C_RESET}")


def ask_choice(prompt: str, options: List[Tuple[str, str]], default_idx: int = 0) -> str:
    """Mostra menu numerado e retorna a chave escolhida."""
    for idx, (key, label) in enumerate(options, start=1):
        star = f" {C_GREEN}(Recomendado){C_RESET}" if (idx - 1) == default_idx else ""
        print(f"  {C_BOLD}[{idx}]{C_RESET} {label}{star}")

    while True:
        try:
            raw = input(f"\n{C_BOLD}{C_GREEN}{prompt} [{default_idx + 1}]>{C_RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return options[default_idx][0]
        if not raw:
            return options[default_idx][0]
        if raw.isdigit():
            n = int(raw)
            if 1 <= n <= len(options):
                return options[n - 1][0]
        print(f"{C_YELLOW}Digite um numero entre 1 e {len(options)} (ou Enter para o padrao).{C_RESET}")


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    hint = "S/n" if default else "s/N"
    try:
        raw = input(f"{C_BOLD}{C_GREEN}{prompt} [{hint}]>{C_RESET} ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    if not raw:
        return default
    return raw in ("s", "sim", "y", "yes")


def build_ctx_options(vram_free_gb: float, has_gpu: bool) -> Tuple[List[Tuple[str, str]], int]:
    """Monta opcoes de contexto com estimativa de VRAM restante para o monitor."""
    if not has_gpu or vram_free_gb < 3.0:
        opts = [
            ("4096", "4k   (4096)   — CPU-only leve"),
            ("8192", "8k   (8192)   — CPU-only equilibrado"),
            ("16384", "16k  (16384)  — CPU-only longo"),
        ]
        return opts, 1

    # Base de VRAM do modelo (atencao DeltaNet/QSA + shared experts + compute buffer) ~2.85 GB
    base_gb = 2.85
    candidates = [
        ("32768", "32k  (F16)  ", 0.80, "KV sem compressao; maxima folga pro monitor/jogos"),
        ("65536", "64k  (Q8_0) ", 0.95, "Sweet spot diario; ~2 GB livres em GPU de 6 GB"),
        ("131072", "128k (Q8_0) ", 1.80, "Contexto gigante; ~1 GB livre pro monitor/browser em 6 GB"),
    ]
    if vram_free_gb >= 6.5:
        candidates.append(("196608", "192k (Q8_0) ", 2.65, "Ultra-longo para GPUs 8 GB+ VRAM"))

    opts: List[Tuple[str, str]] = []
    rec_idx = 0
    for idx, (val, tag, kv_gb, note) in enumerate(candidates):
        left = round(vram_free_gb - (base_gb + kv_gb), 2)
        if left >= 1.5:
            status = f"{C_GREEN}~{left:.2f} GB VRAM livres{C_RESET}"
        elif left >= 0.85:
            status = f"{C_YELLOW}~{left:.2f} GB VRAM livres{C_RESET}"
        else:
            status = f"{C_RED}apertado (~{left:.2f} GB livres){C_RESET}"
        opts.append((val, f"{tag} | {status} | {note}"))
        if left >= 0.95:
            rec_idx = idx

    return opts, rec_idx


def run_build_step(cuda_arch: str) -> bool:
    bin_path = Path("third_party/ik_llama.cpp/build/bin/llama-server")
    if bin_path.exists() and os.access(bin_path, os.X_OK):
        print(f"  {C_GREEN}[OK]{C_RESET} ik_llama.cpp ja compilado em {bin_path}")
        if not ask_yes_no("  Recompilar mesmo assim?", default=False):
            return True

    if not shutil.which("cmake"):
        print(f"  {C_RED}[ERRO]{C_RESET} `cmake` nao instalado. Rode no Ubuntu/Debian:")
        print("    sudo apt update && sudo apt install -y cmake ninja-build nvidia-cuda-toolkit libcurl4-openssl-dev")
        return False

    if cuda_arch != "cpu" and not shutil.which("nvcc"):
        print(f"  {C_YELLOW}[AVISO]{C_RESET} `nvcc` (CUDA Toolkit) nao encontrado.")
        print("  Instale `nvidia-cuda-toolkit` ou continue em modo CPU-only.")
        if not ask_yes_no("  Compilar modo CPU-only por enquanto?", default=False):
            return False
        cuda_arch = "cpu"

    Path("third_party").mkdir(parents=True, exist_ok=True)
    repo_dir = Path("third_party/ik_llama.cpp")
    if not repo_dir.exists():
        print("  -> Clonando ik_llama.cpp...")
        if subprocess.call(["git", "clone", "https://github.com/ikawrakow/ik_llama.cpp.git", str(repo_dir)]) != 0:
            return False

    patch = Path("patches/ik_llama_sm75_bf16.patch").resolve()
    if patch.exists():
        chk = subprocess.run(["git", "-C", str(repo_dir), "apply", "--check", str(patch)], stderr=subprocess.DEVNULL)
        if chk.returncode == 0:
            print("  -> Aplicando patch de compatibilidade Turing SM 7.5 (BF16)...")
            subprocess.call(["git", "-C", str(repo_dir), "apply", str(patch)])

    cmake_cmd = [
        "cmake",
        "-B",
        str(repo_dir / "build"),
        "-S",
        str(repo_dir),
        "-DGGML_NATIVE=ON",
        "-DGGML_BLAS=OFF",
    ]
    if cuda_arch == "cpu":
        cmake_cmd.append("-DGGML_CUDA=OFF")
    else:
        cmake_cmd.extend(["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}"])

    print(f"  -> Configurando CMake (CUDA_ARCH={cuda_arch})...")
    if subprocess.call(cmake_cmd) != 0:
        return False

    jobs = str(os.cpu_count() or 4)
    print(f"  -> Compilando com -j{jobs} (pode levar alguns minutos na 1a vez)...")
    rc = subprocess.call(
        [
            "cmake",
            "--build",
            str(repo_dir / "build"),
            "--config",
            "Release",
            f"-j{jobs}",
            "--target",
            "llama-server",
            "llama-cli",
            "llama-bench",
        ]
    )
    if rc != 0:
        return False

    if not Path(".venv/bin/hf").exists():
        print("  -> Criando .venv isolado com huggingface_hub...")
        subprocess.call([sys.executable, "-m", "venv", ".venv"])
        subprocess.call([".venv/bin/pip", "install", "-q", "-U", "huggingface_hub"])

    print(f"  {C_GREEN}[OK]{C_RESET} Build concluido!")
    return True


def run_download_step(quant: str) -> bool:
    shard1 = Path(f"models/{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf")
    shard2 = Path(f"models/{quant}/Qwen4-35B-A3B-{quant}-00002-of-00002.gguf")
    if shard1.exists() and shard2.exists():
        print(f"  {C_GREEN}[OK]{C_RESET} Modelo {quant} (+ Engram) ja baixado em models/{quant}/!")
        return True

    if not Path(".venv/bin/hf").exists():
        print("  -> Preparando .venv com huggingface_hub...")
        subprocess.call([sys.executable, "-m", "venv", ".venv"])
        subprocess.call([".venv/bin/pip", "install", "-q", "-U", "huggingface_hub"])

    print(f"  -> Baixando unsloth/Qwen4-35B-A3B-GGUF ({quant} + Engram) em models/...")
    rc = subprocess.call(
        [
            ".venv/bin/hf",
            "download",
            "unsloth/Qwen4-35B-A3B-GGUF",
            "--include",
            f"{quant}/*",
            "--local-dir",
            "models/",
        ]
    )
    return rc == 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Wizard interativo de setup e configuracao do qwen4-turing-lab")
    parser.add_argument("--config-only", action="store_true", help="Apenas configura quant, contexto e folga de RAM")
    args = parser.parse_args()

    banner("qwen4-turing-lab — Setup & Config Wizard")

    # 1. Diagnostico real da maquina
    gpu = detect_gpu()
    cpu = detect_cpu()
    mem = detect_memory(cpu)
    storage = detect_storage(".")
    tools = detect_toolchain()
    estimates = [estimate_quant(p, gpu, cpu, mem, storage) for p in QUANT_PROFILES]
    base_profile = build_profile_summary(gpu, mem, storage, tools, estimates)

    print(f"\n{C_BOLD}[Passo 1] Hardware detectado{C_RESET}")
    if gpu.detected:
        print(
            f"  GPU   : {gpu.name} | {gpu.vram_free_gb:.2f}/{gpu.vram_gb:.2f} GB VRAM livres | SM {gpu.compute_cap}"
        )
    else:
        print(f"  GPU   : {gpu.name}")
    print(f"  CPU   : {cpu.model} ({cpu.physical_cores} nucleos / {cpu.logical_threads} threads)")
    print(f"  RAM   : {mem.ram_available_gb:.1f}/{mem.ram_total_gb:.1f} GB livres")
    print(f"  Disco : {storage.free_gb:.1f} GB livres ({storage.storage_class})")

    if storage.storage_class == "HDD":
        print(f"\n  {C_YELLOW}[AVISO]{C_RESET} Disco HDD mecanico detectado: streaming do Engram (10.7 GiB) ficara lento.")

    # 2. Escolha da quantizacao
    print(f"\n{C_BOLD}[Passo 2] Escolha a quantizacao padrao do Qwen4-35B-A3B (+ Engram NVMe){C_RESET}")
    quant_opts: List[Tuple[str, str]] = []
    rec_q_idx = 0
    for idx, e in enumerate(estimates):
        q_key = e["quant"].split()[0]
        if q_key == "IQ1_S":
            q_key = "UD-IQ1_S"
        label = f"{q_key:<11} | Disco: {e['disk_needed_gb']:>4.1f} GB | Est.: {e['baseline_tok_s_range']:<15} | {e['quality']}"
        quant_opts.append((q_key, label))
        if e["status"] == "RECOMENDADO":
            rec_q_idx = idx
    chosen_quant = ask_choice("Quantizacao", quant_opts, default_idx=rec_q_idx)

    # 3. Escolha do contexto padrao
    print(f"\n{C_BOLD}[Passo 3] Escolha o contexto padrao (salvo para make cli / web / full){C_RESET}")
    ctx_opts, rec_ctx_idx = build_ctx_options(gpu.vram_free_gb, gpu.detected)
    chosen_ctx = int(ask_choice("Contexto", ctx_opts, default_idx=rec_ctx_idx))

    # 4. Folga obrigatoria de RAM (cgroup v2)
    print(f"\n{C_BOLD}[Passo 4] Folga minima de RAM mantida livre pro sistema (cgroup v2, Swap=0){C_RESET}")
    ram_opts = [
        ("6.0", "6 GB livres — equilibrio seguro (desktop + browser + tmux lisos)"),
        ("4.0", "4 GB livres — mais margem pro cache mmap do modelo"),
        ("8.0", "8 GB livres — conservador para multitarefa pesada"),
    ]
    chosen_ram_headroom = float(ask_choice("Folga RAM", ram_opts, default_idx=0))

    # Salva perfil completo
    profile = dict(base_profile)
    profile["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    profile["recommended_quant"] = chosen_quant
    profile["recommended_ctx"] = chosen_ctx
    profile["ram_headroom_gb"] = chosen_ram_headroom
    profile["configured_by_user"] = True
    save_hardware_profile(profile, PROFILE_PATH)

    print(
        f"\n{C_GREEN}[OK]{C_RESET} Configuracao salva em {PROFILE_PATH}:\n"
        f"     Quant: {C_BOLD}{chosen_quant}{C_RESET} | Contexto: {C_BOLD}{chosen_ctx}{C_RESET} | "
        f"Folga RAM: {C_BOLD}{chosen_ram_headroom:.0f} GB{C_RESET} | CUDA_ARCH: {C_BOLD}{profile['recommended_cuda_arch']}{C_RESET}"
    )

    if args.config_only:
        print(f"\n{C_DIM}Pronto! Rode `make cli`, `make web` ou `make full` para usar a nova configuracao.{C_RESET}")
        return 0

    # 5. Compilar ik_llama.cpp
    print(f"\n{C_BOLD}[Passo 5] Engine de inferencia (ik_llama.cpp + patch Turing SM 7.5){C_RESET}")
    if ask_yes_no("  Preparar/verificar build do ik_llama.cpp agora?", default=True):
        if not run_build_step(profile["recommended_cuda_arch"]):
            print(f"{C_RED}[ERRO] Falha no passo de build. Corrija o pre-requisito acima e rode `make setup` novamente.{C_RESET}")
            return 1

    # 6. Baixar modelo
    print(f"\n{C_BOLD}[Passo 6] Download do modelo ({chosen_quant} + Engram){C_RESET}")
    if ask_yes_no(f"  Verificar/baixar {chosen_quant} em models/ agora?", default=True):
        if not run_download_step(chosen_quant):
            print(f"{C_RED}[ERRO] Download interrompido. Voce pode retomar com `make download`.{C_RESET}")
            return 1

    banner("Tudo pronto! Comandos do dia a dia")
    print(f"  {C_BOLD}make cli{C_RESET}     -> Chat no terminal com telemetria ao vivo (ja usa {chosen_quant} @ {chosen_ctx})")
    print(f"  {C_BOLD}make web{C_RESET}     -> Abre interface Web no navegador")
    print(f"  {C_BOLD}make full{C_RESET}    -> Abre Web + Terminal TUI juntos")
    print(f"  {C_BOLD}make config{C_RESET}  -> Troca contexto / quant / folga de RAM a qualquer momento")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
