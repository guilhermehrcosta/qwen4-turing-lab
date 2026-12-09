#!/usr/bin/env python3
"""
qwen4-turing-lab — Interactive Panel TUI Setup & Config Wizard

Wizard interativo em terminal puro (100% Python stdlib, sem dependencias):
  - Stepper horizontal no topo com painel de bordas arredondadas
  - Seletor com setas ↑/↓ (ou j/k ou 1..9) + Enter estilo Claude Code
  - Detecta configuracao anterior em results/.hardware_profile.json (tag [Atual])
    para voce so ir dando Enter se ja estiver tudo configurado!

Modos:
  python3 scripts/setup_wizard.py               # Wizard completo (make setup / make install)
  python3 scripts/setup_wizard.py --config-only # Apenas altera quant/ctx/RAM (make config)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import shutil
import subprocess
import sys
import termios
import tty
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
C_BG_SEL = "\033[48;5;236m"

ANSI_RE = re.compile(r"\033\[[0-9;?]*[a-zA-Z]")
PROFILE_PATH = Path("results/.hardware_profile.json")


def vlen(text: str) -> int:
    return len(ANSI_RE.sub("", text))


def truncate_ansi(text: str, max_len: int) -> str:
    """Trunca preservando sequencias ANSI para nao quebrar borda do painel."""
    if vlen(text) <= max_len:
        return text
    out: List[str] = []
    vis = 0
    i = 0
    limit = max(1, max_len - 1)
    while i < len(text) and vis < limit:
        if text[i] == "\033":
            m = ANSI_RE.match(text, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
        out.append(text[i])
        vis += 1
        i += 1
    out.append(f"…{C_RESET}")
    return "".join(out)


def term_width() -> int:
    cols = shutil.get_terminal_size((88, 24)).columns
    return max(56, min(96, cols - 2))


def render_panel(title: str, lines: List[str], width: Optional[int] = None, border_color: str = C_CYAN) -> str:
    w = width or term_width()
    inner = w - 2
    title_str = f" {C_BOLD}{title}{C_RESET} " if title else ""
    t_vis = vlen(title_str)
    top_dashes = max(1, inner - t_vis - 1)
    top = f"{border_color}╭─{C_RESET}{title_str}{border_color}{'─' * top_dashes}╮{C_RESET}"
    bot = f"{border_color}╰{'─' * inner}╯{C_RESET}"

    rendered = [top]
    for raw_line in lines:
        clipped = truncate_ansi(raw_line, inner - 2)
        pad = max(0, (inner - 2) - vlen(clipped))
        rendered.append(
            f"{border_color}│{C_RESET} {clipped}{' ' * pad} {border_color}│{C_RESET}"
        )
    rendered.append(bot)
    return "\n".join(rendered)


def render_stepper(steps: List[str], current_idx: int, width: Optional[int] = None) -> str:
    """Desenha barra horizontal de progresso dentro de um painel no topo."""
    w = width or term_width()
    parts: List[str] = []
    for idx, name in enumerate(steps):
        if idx < current_idx:
            parts.append(f"{C_GREEN}✓ {idx + 1}.{name}{C_RESET}")
        elif idx == current_idx:
            parts.append(f"{C_BOLD}{C_CYAN}● {idx + 1}.{name}{C_RESET}")
        else:
            parts.append(f"{C_DIM}○ {idx + 1}.{name}{C_RESET}")

    connector = f" {C_DIM}─{C_RESET} "
    joined = connector.join(parts)
    if vlen(joined) <= (w - 4):
        lines = [joined]
    else:
        # Quebra limpa em 2 linhas se o terminal for estreito
        mid = (len(parts) + 1) // 2
        lines = [connector.join(parts[:mid]), connector.join(parts[mid:])]

    return render_panel("qwen4-turing-lab — Setup Wizard", lines, width=w, border_color=C_CYAN)


def read_key() -> str:
    """Le uma tecla em modo raw (suporta setas ↑/↓/←/→, Enter, Esc puro, Ctrl+C, j/k, 1-9)."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = os.read(fd, 1)
        if ch == b"\x03":
            return "CTRL_C"
        if ch in (b"\r", b"\n"):
            return "ENTER"
        if ch in (b"\x7f", b"\x08"):
            return "BACKSPACE"
        if ch == b"\x1b":
            # Espera ate 30ms por bytes extras de sequencia CSI/SS3 (crucial no tmux/SSH)
            rlist, _, _ = select.select([fd], [], [], 0.03)
            if not rlist:
                return "ESC"
            seq = os.read(fd, 1)
            if seq in (b"[", b"O"):
                r2, _, _ = select.select([fd], [], [], 0.03)
                if r2:
                    code = os.read(fd, 1)
                    if code == b"A":
                        return "UP"
                    if code == b"B":
                        return "DOWN"
                    if code == b"C":
                        return "RIGHT"
                    if code == b"D":
                        return "LEFT"
                    # Drena eventual resto de sequencia (ex: Home/End/PgUp/PgDn \x1b[5~)
                    while select.select([fd], [], [], 0.005)[0]:
                        os.read(fd, 1)
            return "IGNORE"
        return ch.decode("utf-8", errors="ignore")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def clear_screen_if_tty() -> None:
    if sys.stdout.isatty():
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()


def tui_select(
    title: str,
    options: List[Tuple[str, str]],
    default_idx: int = 0,
    subtitle_lines: Optional[List[str]] = None,
    header_block: Optional[str] = None,
    width: Optional[int] = None,
) -> str:
    """
    Seletor interativo estilo Claude Code (setas ↑/↓ + Enter).
    Faz fallback automatico para input numerico se nao houver TTY.
    """
    w = width or term_width()
    sel = max(0, min(default_idx, len(options) - 1))

    # Fallback para execucao nao-interativa / pipe
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        if header_block:
            print(header_block)
        body: List[str] = list(subtitle_lines or [])
        if body:
            body.append("")
        for i, (_, label) in enumerate(options):
            marker = f"{C_GREEN}▸ ●{C_RESET}" if i == sel else f"{C_DIM}  ○{C_RESET}"
            body.append(f"{marker} {label}")
        print(render_panel(title, body, width=w))
        try:
            raw = input(f"{C_BOLD}{C_GREEN}Escolha [{sel + 1}]>{C_RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            return options[sel][0]
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        return options[sel][0]

    def draw(cur: int) -> None:
        if header_block:
            clear_screen_if_tty()
            print(header_block)
            print()
        body: List[str] = list(subtitle_lines or [])
        if body:
            body.append("")
        inner_max = w - 6
        for i, (_, label) in enumerate(options):
            if i == cur:
                row = f"{C_BOLD}{C_CYAN}▸ ● {label}{C_RESET}"
                pad = max(0, inner_max - vlen(row))
                body.append(f"{C_BG_SEL}{truncate_ansi(row, inner_max)}{' ' * pad}{C_RESET}")
            else:
                body.append(f"  {C_DIM}○{C_RESET} {label}")
        body.append("")
        body.append(f"{C_DIM}↑/↓ navegar   1-{len(options)} atalho   Enter confirmar   Esc cancelar{C_RESET}")
        panel = render_panel(title, body, width=w, border_color=C_CYAN)
        if not header_block:
            # Redesenha no lugar quando usado inline (ex: /config dentro do chat)
            sys.stdout.write("\033[2K\r")
        print(panel, flush=True)

    # Modo inline (sem header_block): conta linhas para sobrescrever suavemente
    prev_lines = 0
    sys.stdout.write("\033[?25l")
    sys.stdout.flush()
    try:
        while True:
            if not header_block and prev_lines > 0:
                sys.stdout.write(f"\033[{prev_lines}A\033[J")
                sys.stdout.flush()

            body_preview = len(subtitle_lines or []) + (1 if subtitle_lines else 0) + len(options) + 4
            prev_lines = body_preview
            draw(sel)

            key = read_key()
            if key in ("UP", "k", "K"):
                sel = (sel - 1) % len(options)
            elif key in ("DOWN", "j", "J"):
                sel = (sel + 1) % len(options)
            elif key == "ENTER":
                return options[sel][0]
            elif key in ("CTRL_C", "ESC", "q", "Q"):
                raise KeyboardInterrupt()
            elif key in ("LEFT", "RIGHT", "IGNORE", "BACKSPACE"):
                continue
            elif key.isdigit():
                n = int(key)
                if 1 <= n <= len(options):
                    sel = n - 1
    finally:
        sys.stdout.write("\033[?25h")
        sys.stdout.flush()


# Alias mantido para compatibilidade com scripts que importam ask_choice
def ask_choice(prompt: str, options: List[Tuple[str, str]], default_idx: int = 0) -> str:
    return tui_select(prompt, options, default_idx=default_idx)


def load_existing_profile() -> Dict[str, Any]:
    if PROFILE_PATH.exists():
        try:
            return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def build_ctx_options(
    vram_free_gb: float, has_gpu: bool, current_ctx: Optional[int] = None
) -> Tuple[List[Tuple[str, str]], int]:
    """Monta opcoes de contexto com estimativa de VRAM restante e tag [Atual]."""
    if not has_gpu or vram_free_gb < 3.0:
        raw_opts = [
            ("4096", "4k   (4096)  — CPU-only leve"),
            ("8192", "8k   (8192)  — CPU-only equilibrado"),
            ("16384", "16k  (16384) — CPU-only longo"),
        ]
        rec_idx = 1
        out = []
        for idx, (val, desc) in enumerate(raw_opts):
            tags = []
            if current_ctx and int(val) == current_ctx:
                tags.append(f"{C_YELLOW}Atual{C_RESET}")
                rec_idx = idx
            if idx == 1:
                tags.append(f"{C_GREEN}Rec.{C_RESET}")
            tag_s = f" [{ ' · '.join(tags) }]" if tags else ""
            out.append((val, f"{desc}{tag_s}"))
        return out, rec_idx

    base_gb = 2.85
    candidates = [
        ("32768", "32k  (F16) ", 0.80, "maxima folga pro monitor/jogos"),
        ("65536", "64k  (Q8_0)", 0.95, "sweet spot diario (~2 GB livres)"),
        ("131072", "128k (Q8_0)", 1.80, "contexto gigante (~1 GB livre)"),
    ]
    if vram_free_gb >= 6.5:
        candidates.append(("196608", "192k (Q8_0)", 2.65, "ultra-longo (GPU 8 GB+)"))

    opts: List[Tuple[str, str]] = []
    auto_rec_idx = 0
    for idx, (_, _, kv_gb, _) in enumerate(candidates):
        if (vram_free_gb - (base_gb + kv_gb)) >= 0.95:
            auto_rec_idx = idx

    default_idx = auto_rec_idx
    for idx, (val, tag, kv_gb, note) in enumerate(candidates):
        left = round(vram_free_gb - (base_gb + kv_gb), 2)
        if left >= 1.5:
            status = f"{C_GREEN}~{left:.1f}GB livres{C_RESET}"
        elif left >= 0.70:
            status = f"{C_YELLOW}~{left:.1f}GB livres{C_RESET}"
        else:
            status = f"{C_RED}~{left:.1f}GB livres{C_RESET}"

        tags = []
        if current_ctx and int(val) == current_ctx:
            tags.append(f"{C_YELLOW}Atual{C_RESET}")
            default_idx = idx
        if idx == auto_rec_idx:
            tags.append(f"{C_GREEN}Rec.{C_RESET}")
        tag_s = f" [{ ' · '.join(tags) }]" if tags else ""
        opts.append((val, f"{tag} | {status} | {note}{tag_s}"))

    return opts, default_idx


def is_engine_built() -> bool:
    bin_path = Path("third_party/ik_llama.cpp/build/bin/llama-server")
    return bin_path.exists() and os.access(bin_path, os.X_OK)


def is_model_downloaded(quant: str) -> bool:
    shard1 = Path(f"models/{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf")
    shard2 = Path(f"models/{quant}/Qwen4-35B-A3B-{quant}-00002-of-00002.gguf")
    return shard1.exists() and shard2.exists()


def run_build_step(cuda_arch: str) -> bool:
    if not shutil.which("cmake"):
        print(f"  {C_RED}[ERRO]{C_RESET} `cmake` nao instalado. Rode no Ubuntu/Debian:")
        print("    sudo apt update && sudo apt install -y cmake ninja-build nvidia-cuda-toolkit libcurl4-openssl-dev")
        return False

    if cuda_arch != "cpu" and not shutil.which("nvcc"):
        print(f"  {C_YELLOW}[AVISO]{C_RESET} `nvcc` (CUDA Toolkit) nao encontrado. Instale `nvidia-cuda-toolkit` ou use CPU.")
        return False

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
    print(f"  -> Compilando com -j{jobs}...")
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
    parser = argparse.ArgumentParser(description="Wizard TUI interativo do qwen4-turing-lab")
    parser.add_argument("--config-only", action="store_true", help="Apenas altera quant, contexto e folga de RAM")
    args = parser.parse_args()

    existing = load_existing_profile()
    has_existing = bool(existing.get("configured_by_user"))
    cur_quant = str(existing.get("recommended_quant", "")) if has_existing else None
    cur_ctx = int(existing.get("recommended_ctx", 0)) if has_existing else None
    cur_ram = float(existing.get("ram_headroom_gb", 0.0)) if has_existing else None

    gpu = detect_gpu()
    cpu = detect_cpu()
    mem = detect_memory(cpu)
    storage = detect_storage(".")
    tools = detect_toolchain()
    estimates = [estimate_quant(p, gpu, cpu, mem, storage) for p in QUANT_PROFILES]
    base_profile = build_profile_summary(gpu, mem, storage, tools, estimates)

    steps = ["Hardware", "Quant", "Contexto", "RAM"] if args.config_only else ["Hardware", "Quant", "Contexto", "RAM", "Instalar"]

    try:
        # ── Passo 1: Hardware ──────────────────────────────────────────────
        hw_lines = [
            f"{C_CYAN}GPU  :{C_RESET} {gpu.name} | {gpu.vram_free_gb:.2f}/{gpu.vram_gb:.2f} GB livres | SM {gpu.compute_cap}"
            if gpu.detected
            else f"{C_CYAN}GPU  :{C_RESET} {gpu.name}",
            f"{C_CYAN}CPU  :{C_RESET} {cpu.model} ({cpu.physical_cores}C/{cpu.logical_threads}T)",
            f"{C_CYAN}RAM  :{C_RESET} {mem.ram_available_gb:.1f}/{mem.ram_total_gb:.1f} GB livres",
            f"{C_CYAN}Disco:{C_RESET} {storage.free_gb:.1f} GB livres ({storage.storage_class})",
            f"{C_CYAN}Build:{C_RESET} {f'{C_GREEN}ik_llama.cpp pronto{C_RESET}' if is_engine_built() else f'{C_YELLOW}ainda nao compilado{C_RESET}'}",
        ]
        if has_existing:
            hw_lines.append(
                f"{C_GREEN}Perfil atual:{C_RESET} {cur_quant} @ {cur_ctx} ctx | {cur_ram:.0f} GB RAM livres (aperte Enter para manter)"
            )

        action_hw = tui_select(
            "Passo 1 — Diagnostico do Hardware",
            [
                ("next", f"Continuar para configuracao {f'{C_DIM}(valores atuais pre-selecionados){C_RESET}' if has_existing else ''}"),
                ("exit", "Sair sem alterar nada"),
            ],
            default_idx=0,
            subtitle_lines=hw_lines,
            header_block=render_stepper(steps, 0),
        )
        if action_hw == "exit":
            print("Cancelado sem alteracoes.")
            return 0

        # ── Passo 2: Quantizacao ───────────────────────────────────────────
        quant_opts: List[Tuple[str, str]] = []
        default_q_idx = 0
        for idx, e in enumerate(estimates):
            q_key = e["quant"].split()[0]
            if q_key == "IQ1_S":
                q_key = "UD-IQ1_S"
            tags = []
            if cur_quant and q_key == cur_quant:
                tags.append(f"{C_YELLOW}Atual{C_RESET}")
                default_q_idx = idx
            elif (not cur_quant) and e["status"] == "RECOMENDADO":
                default_q_idx = idx
            if e["status"] == "RECOMENDADO":
                tags.append(f"{C_GREEN}Rec.{C_RESET}")
            if is_model_downloaded(q_key):
                tags.append(f"{C_CYAN}Baixado{C_RESET}")
            tag_s = f" [{ ' · '.join(tags) }]" if tags else ""
            label = f"{q_key:<10} | {e['disk_needed_gb']:>4.1f}GB | {e['baseline_tok_s_range']:<15} | {e['quality'].split(' ')[0]}{tag_s}"
            quant_opts.append((q_key, label))

        chosen_quant = tui_select(
            "Passo 2 — Quantizacao do Qwen4-35B-A3B (+ Engram NVMe)",
            quant_opts,
            default_idx=default_q_idx,
            subtitle_lines=[f"{C_DIM}Todos os quants deixam o Engram (10.7 GiB) no NVMe via -dple.{C_RESET}"],
            header_block=render_stepper(steps, 1),
        )

        # ── Passo 3: Contexto ──────────────────────────────────────────────
        ctx_opts, default_ctx_idx = build_ctx_options(gpu.vram_free_gb, gpu.detected, current_ctx=cur_ctx)
        chosen_ctx = int(
            tui_select(
                "Passo 3 — Contexto padrao (usado em make cli / web / full)",
                ctx_opts,
                default_idx=default_ctx_idx,
                subtitle_lines=[
                    f"{C_DIM}30/40 camadas sao Gated DeltaNet (estado fixo); >= 64k ativa KV Q8_0 automatico.{C_RESET}"
                ],
                header_block=render_stepper(steps, 2),
            )
        )

        # ── Passo 4: Folga de RAM ──────────────────────────────────────────
        ram_raw = [
            ("6.0", "6 GB livres — equilibrio seguro (desktop + browser + tmux lisos)"),
            ("4.0", "4 GB livres — mais margem pro cache mmap dos experts"),
            ("8.0", "8 GB livres — conservador para multitarefa pesada"),
        ]
        ram_opts: List[Tuple[str, str]] = []
        default_ram_idx = 0
        for idx, (val, desc) in enumerate(ram_raw):
            tags = []
            if cur_ram and abs(float(val) - cur_ram) < 0.1:
                tags.append(f"{C_YELLOW}Atual{C_RESET}")
                default_ram_idx = idx
            if idx == 0:
                tags.append(f"{C_GREEN}Rec.{C_RESET}")
            tag_s = f" [{ ' · '.join(tags) }]" if tags else ""
            ram_opts.append((val, f"{desc}{tag_s}"))

        chosen_ram_headroom = float(
            tui_select(
                "Passo 4 — Folga minima de RAM pro SO (cgroup v2, Swap=0)",
                ram_opts,
                default_idx=default_ram_idx,
                subtitle_lines=[
                    f"{C_DIM}O kernel Linux garante fisicamente essa folga e protege seu tmux/desktop.{C_RESET}"
                ],
                header_block=render_stepper(steps, 3),
            )
        )

        # Salva perfil atualizado
        profile = dict(base_profile)
        profile["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        profile["recommended_quant"] = chosen_quant
        profile["recommended_ctx"] = chosen_ctx
        profile["ram_headroom_gb"] = chosen_ram_headroom
        profile["configured_by_user"] = True
        save_hardware_profile(profile, PROFILE_PATH)

        if args.config_only:
            clear_screen_if_tty()
            print(render_stepper(steps, len(steps)))
            print()
            print(
                render_panel(
                    "Configuracao salva!",
                    [
                        f"{C_GREEN}✓{C_RESET} Quant    : {C_BOLD}{chosen_quant}{C_RESET}",
                        f"{C_GREEN}✓{C_RESET} Contexto : {C_BOLD}{chosen_ctx:,}{C_RESET}",
                        f"{C_GREEN}✓{C_RESET} Folga RAM: {C_BOLD}{chosen_ram_headroom:.0f} GB{C_RESET} (cgroup v2, Swap=0)",
                        "",
                        f"{C_DIM}Rode `make cli`, `make web` ou `make full` para usar agora.{C_RESET}",
                    ],
                    border_color=C_GREEN,
                )
            )
            return 0

        # ── Passo 5: Build & Download ──────────────────────────────────────
        built = is_engine_built()
        downloaded = is_model_downloaded(chosen_quant)
        cuda_arch_str = profile["recommended_cuda_arch"]
        built_badge = f"{C_GREEN}✓ Ja compilado{C_RESET}" if built else f"{C_YELLOW}○ Pendente (CUDA_ARCH={cuda_arch_str}){C_RESET}"
        dl_badge = f"{C_GREEN}✓ Ja baixado em models/{chosen_quant}/{C_RESET}" if downloaded else f"{C_YELLOW}○ Pendente de download{C_RESET}"
        sync_status = [
            f"Config salva : {C_BOLD}{chosen_quant}{C_RESET} @ {C_BOLD}{chosen_ctx:,}{C_RESET} ctx | folga {C_BOLD}{chosen_ram_headroom:.0f} GB RAM{C_RESET}",
            f"ik_llama.cpp : {built_badge}",
            f"Modelo {chosen_quant}: {dl_badge}",
        ]

        if built and downloaded:
            sync_opts = [
                ("done", f"Tudo pronto — finalizar agora {C_GREEN}(Nada pendente!){C_RESET}"),
                ("rebuild", "Recompilar ik_llama.cpp mesmo assim"),
            ]
        elif built and not downloaded:
            sync_opts = [
                ("download", f"Baixar {chosen_quant} + Engram agora {C_GREEN}(Rec.){C_RESET}"),
                ("done", "Pular download por enquanto (baixar depois com make download)"),
            ]
        else:
            sync_opts = [
                ("all", f"Compilar ik_llama.cpp + baixar {chosen_quant} agora {C_GREEN}(Rec.){C_RESET}"),
                ("build_only", "Apenas compilar ik_llama.cpp (baixar modelo depois)"),
                ("done", "Apenas salvar configuracao e sair"),
            ]

        sync_choice = tui_select(
            "Passo 5 — Preparar Engine & Modelo",
            sync_opts,
            default_idx=0,
            subtitle_lines=sync_status,
            header_block=render_stepper(steps, 4),
        )

        if sync_choice in ("all", "build_only", "rebuild"):
            print()
            if not run_build_step(profile["recommended_cuda_arch"]):
                return 1
        if sync_choice in ("all", "download"):
            print()
            if not run_download_step(chosen_quant):
                return 1

        clear_screen_if_tty()
        print(render_stepper(steps, len(steps)))
        print()
        print(
            render_panel(
                "Tudo pronto para rodar!",
                [
                    f"{C_GREEN}✓{C_RESET} Perfil : {C_BOLD}{chosen_quant}{C_RESET} @ {C_BOLD}{chosen_ctx:,} ctx{C_RESET} | folga {C_BOLD}{chosen_ram_headroom:.0f} GB RAM{C_RESET}",
                    "",
                    f"  {C_BOLD}{C_CYAN}make cli{C_RESET}     Chat no terminal com telemetria ao vivo (/config troca contexto)",
                    f"  {C_BOLD}{C_CYAN}make web{C_RESET}     Interface Web no navegador",
                    f"  {C_BOLD}{C_CYAN}make full{C_RESET}    Web + Terminal TUI juntos",
                    f"  {C_BOLD}{C_CYAN}make config{C_RESET}  Alterar contexto / quant / folga de RAM depois",
                ],
                border_color=C_GREEN,
            )
        )
        return 0

    except KeyboardInterrupt:
        print(f"\n{C_DIM}Wizard encerrado.{C_RESET}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
