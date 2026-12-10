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
import platform_utils as pu  # noqa: E402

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
        if ch == b"\t":
            return "TAB"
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


def tui_tabbed_menu(
    title: str,
    tabs: List[Dict[str, Any]],
    width: Optional[int] = None,
) -> Optional[Dict[str, str]]:
    """
    Painel unico com tabs horizontais (←/→ ou Tab troca aba; ↑/↓ escolhe opcao;
    Enter aplica e salva todas as abas; Esc cancela).
    Cada tab: {"id": str, "label": str, "options": [(key, text), ...], "selected": int, "hint": str}
    """
    w = width or term_width()
    cur_tab = 0
    selections = [max(0, min(int(t.get("selected", 0)), len(t["options"]) - 1)) for t in tabs]

    # Fallback simples para ambiente sem TTY
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return {t["id"]: t["options"][selections[i]][0] for i, t in enumerate(tabs)}

    def build_panel_lines() -> List[str]:
        tab_chips = []
        for idx, t in enumerate(tabs):
            if idx == cur_tab:
                tab_chips.append(f"{C_BOLD}{C_CYAN}[● {t['label']}]{C_RESET}")
            else:
                tab_chips.append(f"{C_DIM}  {t['label']} {C_RESET}")
        tab_bar = "  ".join(tab_chips)
        divider = f"{C_DIM}{'─' * (w - 6)}{C_RESET}"

        active = tabs[cur_tab]
        sel_idx = selections[cur_tab]
        lines = [tab_bar, divider]
        if active.get("hint"):
            lines.append(f"{C_DIM}{active['hint']}{C_RESET}")
            lines.append("")

        inner_max = w - 6
        for i, (_, label) in enumerate(active["options"]):
            if i == sel_idx:
                row = f"{C_BOLD}{C_CYAN}▸ ● {label}{C_RESET}"
                pad = max(0, inner_max - vlen(row))
                lines.append(f"{C_BG_SEL}{truncate_ansi(row, inner_max)}{' ' * pad}{C_RESET}")
            else:
                lines.append(f"  {C_DIM}○{C_RESET} {label}")

        lines.append("")
        lines.append(
            f"{C_DIM}←/→/Tab trocar aba   ↑/↓ opcao   Enter salvar & aplicar   Esc cancelar{C_RESET}"
        )
        return lines

    prev_height = 0
    sys.stdout.write("\033[?25l")
    sys.stdout.flush()
    try:
        while True:
            if prev_height > 0:
                sys.stdout.write(f"\033[{prev_height}A\033[J")
                sys.stdout.flush()

            lines = build_panel_lines()
            panel = render_panel(title, lines, width=w, border_color=C_CYAN)
            prev_height = panel.count("\n") + 1
            print(panel, flush=True)

            key = read_key()
            if key in ("RIGHT", "TAB"):
                cur_tab = (cur_tab + 1) % len(tabs)
            elif key == "LEFT":
                cur_tab = (cur_tab - 1) % len(tabs)
            elif key in ("UP", "k", "K"):
                opts = tabs[cur_tab]["options"]
                selections[cur_tab] = (selections[cur_tab] - 1) % len(opts)
            elif key in ("DOWN", "j", "J"):
                opts = tabs[cur_tab]["options"]
                selections[cur_tab] = (selections[cur_tab] + 1) % len(opts)
            elif key == "ENTER":
                return {t["id"]: t["options"][selections[i]][0] for i, t in enumerate(tabs)}
            elif key in ("CTRL_C", "ESC", "q", "Q"):
                return None
            elif key.isdigit():
                n = int(key)
                if 1 <= n <= len(tabs[cur_tab]["options"]):
                    selections[cur_tab] = n - 1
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


def build_metal_ctx_options(
    ram_total_gb: float, current_ctx: Optional[int] = None
) -> Tuple[List[Tuple[str, str]], int]:
    """Opcoes de contexto para Apple Silicon (KV cache disputa a memoria unificada com o modelo)."""
    candidates = [
        ("8192", "8k   (F16) ", 0.26, "minimo de memoria — recomendado em Macs de 16 GB"),
        ("16384", "16k  (F16) ", 0.44, "equilibrio para 24 GB"),
        ("32768", "32k  (Q8_0)", 0.52, "contexto longo (32 GB+)"),
        ("65536", "64k  (Q8_0)", 0.96, "contexto gigante (48 GB+)"),
    ]
    if ram_total_gb >= 48:
        rec_idx = 3
    elif ram_total_gb >= 30:
        rec_idx = 2
    elif ram_total_gb >= 22:
        rec_idx = 1
    else:
        rec_idx = 0
    default_idx = rec_idx
    opts: List[Tuple[str, str]] = []
    for idx, (val, tag, kv_gb, note) in enumerate(candidates):
        tags = []
        if current_ctx and int(val) == current_ctx:
            tags.append(f"{C_YELLOW}Atual{C_RESET}")
            default_idx = idx
        if idx == rec_idx:
            tags.append(f"{C_GREEN}Rec.{C_RESET}")
        tag_s = f" [{ ' · '.join(tags) }]" if tags else ""
        color = C_GREEN if idx <= rec_idx else (C_YELLOW if idx == rec_idx + 1 else C_RED)
        opts.append((val, f"{tag} | {color}KV ~{kv_gb:.2f}GB{C_RESET} | {note}{tag_s}"))
    return opts, default_idx


def build_ctx_options(
    vram_free_gb: float,
    has_gpu: bool,
    current_ctx: Optional[int] = None,
    backend: str = "cuda",
    ram_total_gb: float = 0.0,
) -> Tuple[List[Tuple[str, str]], int]:
    """Monta opcoes de contexto com estimativa de VRAM restante e tag [Atual]."""
    if backend == "metal":
        return build_metal_ctx_options(ram_total_gb, current_ctx)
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

    base_gb = 2.60
    candidates = [
        ("16384", "16k  (F16)   ", 0.44, "+1.4GB ClassLRU cache (~40-42 tok/s!)"),
        ("32768", "32k  (F16+i8)", 0.78, "+1.0GB ClassLRU cache (~38-40 tok/s)"),
        ("65536", "64k  (Q8+i8) ", 0.83, "+1.0GB ClassLRU cache (~38-39 tok/s)"),
        ("131072", "128k (IQ4+i8)", 0.97, "+0.9GB ClassLRU (~37-39 tok/s!) | sweet spot"),
        ("262144", "256k (IQ4+i8)", 1.88, "contexto ultra-longo na VRAM (~31.5 tok/s)"),
    ]

    opts: List[Tuple[str, str]] = []
    auto_rec_idx = 3 if vram_free_gb >= 4.7 else 0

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


def engine_name() -> str:
    """macOS -> llama.cpp mainline (Metal); Linux -> ik_llama.cpp (CUDA/CPU, patch SM 7.5)."""
    return "llama.cpp" if pu.is_macos() else "ik_llama.cpp"


def is_engine_built() -> bool:
    bin_path = Path(f"third_party/{engine_name()}/build/bin/llama-server")
    return bin_path.exists() and os.access(bin_path, os.X_OK)


def is_model_downloaded(quant: str) -> bool:
    shard1 = Path(f"models/{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf")
    shard2 = Path(f"models/{quant}/Qwen4-35B-A3B-{quant}-00002-of-00002.gguf")
    return shard1.exists() and shard2.exists()


def render_progress_bar(pct: int, width: int = 32) -> str:
    pct = max(0, min(100, pct))
    filled = int((pct / 100.0) * width)
    return f"{C_GREEN}{'█' * filled}{C_DIM}{'░' * (width - filled)}{C_RESET} {C_BOLD}{pct:>3d}%{C_RESET}"


def format_apt_missing(gpu_detected: bool, tools: Dict[str, bool]) -> Tuple[List[str], List[str]]:
    """Retorna (checklist_str_list, apt_packages_faltando)."""
    checks: List[str] = []
    apt_pkgs: List[str] = []

    def badge(name: str, ok: bool, pkg: Optional[str] = None) -> str:
        if not ok and pkg:
            apt_pkgs.append(pkg)
        return f"{C_GREEN}✓ {name}{C_RESET}" if ok else f"{C_RED}✗ {name}{C_RESET}"

    if pu.is_macos():
        # Xcode Command Line Tools trazem git + clang + Metal SDK; cmake vem do Homebrew
        checks.append(badge("git", tools.get("git", False), "xcode-clt"))
        checks.append(badge("clang", tools.get("clang", False), "xcode-clt"))
        checks.append(badge("cmake", tools.get("cmake", False), "cmake"))
        checks.append(badge("brew", tools.get("brew", False)))
        return checks, apt_pkgs

    checks.append(badge("git", tools.get("git", False), "git"))
    checks.append(badge("g++", tools.get("g++", False), "build-essential"))
    checks.append(badge("cmake", tools.get("cmake", False), "cmake"))
    checks.append(badge("ninja", tools.get("ninja", False), "ninja-build"))
    if gpu_detected:
        checks.append(badge("nvcc(CUDA)", tools.get("nvcc", False), "nvidia-cuda-toolkit"))
    return checks, apt_pkgs


def run_build_step(cuda_arch: str, stepper_block: str = "") -> bool:
    if not shutil.which("cmake"):
        print(
            render_panel(
                "Pre-requisito ausente: cmake",
                [
                    f"{C_RED}✗ `cmake` nao foi encontrado no PATH.{C_RESET}",
                    "",
                    "Instale no macOS:" if pu.is_macos() else "Instale no Ubuntu/Debian:",
                    f"  {C_BOLD}xcode-select --install && brew install cmake{C_RESET}"
                    if pu.is_macos()
                    else f"  {C_BOLD}sudo apt update && sudo apt install -y cmake ninja-build nvidia-cuda-toolkit libcurl4-openssl-dev{C_RESET}",
                ],
                border_color=C_RED,
            )
        )
        return False

    is_metal = cuda_arch == "metal" or pu.is_macos()
    if is_metal and not (shutil.which("clang") or shutil.which("xcrun")):
        print(
            render_panel(
                "Pre-requisito ausente: Xcode Command Line Tools",
                [
                    f"{C_RED}✗ Compilador clang / SDK Metal nao encontrados.{C_RESET}",
                    "",
                    "Instale com:",
                    f"  {C_BOLD}xcode-select --install{C_RESET}",
                ],
                border_color=C_RED,
            )
        )
        return False

    if (not is_metal) and cuda_arch != "cpu" and not shutil.which("nvcc"):
        print(
            render_panel(
                "Pre-requisito ausente: CUDA Toolkit (nvcc)",
                [
                    f"{C_YELLOW}! GPU NVIDIA detectada, mas `nvcc` nao esta instalado.{C_RESET}",
                    "",
                    "Instale no Ubuntu/Debian:",
                    f"  {C_BOLD}sudo apt update && sudo apt install -y nvidia-cuda-toolkit{C_RESET}",
                ],
                border_color=C_YELLOW,
            )
        )
        return False

    Path("third_party").mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(parents=True, exist_ok=True)
    build_log_path = Path("results/_build.log")
    engine = "llama.cpp" if is_metal else "ik_llama.cpp"
    repo_dir = Path(f"third_party/{engine}")
    repo_url = (
        "https://github.com/ggml-org/llama.cpp.git" if is_metal else "https://github.com/ikawrakow/ik_llama.cpp.git"
    )

    def draw_build_panel(stage: str, pct: int, detail: str) -> None:
        if sys.stdout.isatty():
            clear_screen_if_tty()
            if stepper_block:
                print(stepper_block)
                print()
        print(
            render_panel(
                f"Passo 5 — Compilando {engine}" + (" (Metal)" if is_metal else ""),
                [
                    f"{C_CYAN}Etapa  :{C_RESET} {stage}",
                    f"{C_CYAN}Progres:{C_RESET} {render_progress_bar(pct)}",
                    f"{C_DIM}{detail}{C_RESET}",
                    f"{C_DIM}Log completo em: {build_log_path}{C_RESET}",
                ],
                border_color=C_CYAN,
            ),
            flush=True,
        )

    def show_build_error(stage: str, tail_lines: List[str]) -> None:
        lines = [
            f"{C_RED}✗ Falha durante: {stage}{C_RESET}",
            f"{C_DIM}Ultimas linhas do log ({build_log_path}):{C_RESET}",
            "",
        ] + [f"  {l}" for l in tail_lines[-10:]]
        print(render_panel("Erro no Build", lines, border_color=C_RED))

    with open(build_log_path, "w", encoding="utf-8") as logf:
        if not repo_dir.exists():
            draw_build_panel(f"Clonando repositorio {engine}", 2, f"git clone {repo_url}")
            p = subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, str(repo_dir)],
                stdout=logf,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if p.returncode != 0:
                show_build_error("git clone", build_log_path.read_text(errors="replace").splitlines())
                return False

        patch = Path("patches/ik_llama_sm75_bf16.patch").resolve()
        if (not is_metal) and patch.exists():
            chk = subprocess.run(["git", "-C", str(repo_dir), "apply", "--check", str(patch)], stderr=subprocess.DEVNULL)
            if chk.returncode == 0:
                draw_build_panel("Aplicando patch Turing SM 7.5 (BF16)", 5, "patches/ik_llama_sm75_bf16.patch")
                subprocess.run(["git", "-C", str(repo_dir), "apply", str(patch)], stdout=logf, stderr=subprocess.STDOUT)

        cmake_cmd = [
            "cmake",
            "-B",
            str(repo_dir / "build"),
            "-S",
            str(repo_dir),
            "-DGGML_NATIVE=ON",
            "-DGGML_BLAS=OFF",
        ]
        if is_metal:
            # Guia Unsloth Qwen4: Metal ja vem ligado no Apple Silicon; binarios estaticos
            cmake_cmd.extend(["-DGGML_METAL=ON", "-DGGML_CUDA=OFF", "-DBUILD_SHARED_LIBS=OFF"])
        elif cuda_arch == "cpu":
            cmake_cmd.append("-DGGML_CUDA=OFF")
        else:
            cmake_cmd.extend(["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}"])

        draw_build_panel(
            "Configurando CMake (Metal)" if is_metal else f"Configurando CMake (CUDA_ARCH={cuda_arch})", 8, " ".join(cmake_cmd[:6]) + " ...")
        p = subprocess.run(cmake_cmd, stdout=logf, stderr=subprocess.STDOUT, text=True)
        if p.returncode != 0:
            show_build_error("cmake configure", build_log_path.read_text(errors="replace").splitlines())
            return False

        jobs = str(os.cpu_count() or 4)
        build_cmd = [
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
        draw_build_panel(f"Compilando binarios (-j{jobs})", 10, "Aguardando clang/Metal..." if is_metal else "Aguardando nvcc/g++...")
        proc = subprocess.Popen(build_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        last_pct = 10
        pct_re = re.compile(r"\[\s*(\d+)%\]\s*(.+)")
        recent_lines: List[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            logf.write(line)
            clean = line.strip()
            if clean:
                recent_lines.append(clean)
                recent_lines = recent_lines[-20:]
            m = pct_re.search(clean)
            if m:
                raw_pct = int(m.group(1))
                mapped = 10 + int(raw_pct * 0.85)
                if mapped >= last_pct:
                    last_pct = mapped
                    draw_build_panel(f"Compilando binarios (-j{jobs})", last_pct, m.group(2))
        rc = proc.wait()
        if rc != 0:
            show_build_error("cmake --build", recent_lines)
            return False

        if not Path(".venv/bin/hf").exists():
            draw_build_panel("Criando .venv isolado (huggingface_hub)", 96, "python3 -m venv .venv && pip install huggingface_hub")
            subprocess.run([sys.executable, "-m", "venv", ".venv"], stdout=logf, stderr=subprocess.STDOUT)
            subprocess.run([".venv/bin/pip", "install", "-q", "-U", "huggingface_hub"], stdout=logf, stderr=subprocess.STDOUT)

    draw_build_panel("Build concluido!", 100, "llama-server, llama-cli e llama-bench prontos.")
    return True


def run_download_step(quant: str, stepper_block: str = "") -> bool:
    if not Path(".venv/bin/hf").exists():
        print(f"  {C_DIM}Preparando .venv isolado com huggingface_hub...{C_RESET}")
        subprocess.call([sys.executable, "-m", "venv", ".venv"])
        subprocess.call([".venv/bin/pip", "install", "-q", "-U", "huggingface_hub"])

    if sys.stdout.isatty():
        clear_screen_if_tty()
        if stepper_block:
            print(stepper_block)
            print()

    print(
        render_panel(
            f"Passo 5 — Baixando {quant} + Engram (Hugging Face)",
            [
                f"{C_CYAN}Origem :{C_RESET} unsloth/Qwen4-35B-A3B-GGUF ({quant}/*)",
                f"{C_CYAN}Destino:{C_RESET} models/{quant}/ (ignorado pelo Git)",
                f"{C_DIM}A barra de progresso nativa do Hugging Face aparecera abaixo (pode retomar se interromper).{C_RESET}",
            ],
            border_color=C_CYAN,
        ),
        flush=True,
    )
    print()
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
    if rc != 0:
        print(
            render_panel(
                "Erro no Download",
                [
                    f"{C_RED}✗ O download foi interrompido (codigo {rc}).{C_RESET}",
                    f"{C_DIM}Verifique conexao / espaco em disco e retome de onde parou com: make download{C_RESET}",
                ],
                border_color=C_RED,
            )
        )
        return False
    return True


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
        dep_badges, missing_apt = format_apt_missing(gpu.detected, tools)
        hw_lines = [
            f"{C_CYAN}GPU  :{C_RESET} {gpu.name} | {gpu.vram_free_gb:.2f}/{gpu.vram_gb:.2f} GB livres | SM {gpu.compute_cap}"
            if gpu.detected
            else f"{C_CYAN}GPU  :{C_RESET} {gpu.name}",
            f"{C_CYAN}CPU  :{C_RESET} {cpu.model} ({cpu.physical_cores}C/{cpu.logical_threads}T)",
            f"{C_CYAN}RAM  :{C_RESET} {mem.ram_available_gb:.1f}/{mem.ram_total_gb:.1f} GB livres",
            f"{C_CYAN}Disco:{C_RESET} {storage.free_gb:.1f} GB livres ({storage.storage_class})",
            f"{C_CYAN}Deps :{C_RESET} {'  '.join(dep_badges)}",
            f"{C_CYAN}Build:{C_RESET} {f'{C_GREEN}✓ {engine_name()} pronto{C_RESET}' if is_engine_built() else f'{C_YELLOW}○ {engine_name()} ainda nao compilado{C_RESET}'}",
        ]
        if missing_apt and not is_engine_built():
            hw_lines.append(f"{C_YELLOW}Instale:{C_RESET} {pu.install_hint(missing_apt)}")
        if has_existing:
            hw_lines.append(
                f"{C_GREEN}Perfil atual:{C_RESET} {cur_quant} @ {cur_ctx} ctx | {cur_ram:.0f} GB RAM livres (Enter mantem)"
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
        # Sem nenhum "RECOMENDADO" (ex.: Mac 16 GB), usa o quant viavel indicado pelo doctor
        has_rec_status = any(e["status"] == "RECOMENDADO" for e in estimates)
        fallback_rec = str(base_profile.get("recommended_quant", ""))
        for idx, e in enumerate(estimates):
            q_key = e["quant"].split()[0]
            if q_key == "IQ1_S":
                q_key = "UD-IQ1_S"
            tags = []
            if cur_quant and q_key == cur_quant:
                tags.append(f"{C_YELLOW}Atual{C_RESET}")
                default_q_idx = idx
            is_rec = (e["status"] == "RECOMENDADO") or ((not has_rec_status) and q_key == fallback_rec)
            if (not cur_quant) and is_rec:
                default_q_idx = idx
            if is_rec:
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
            subtitle_lines=[
                f"{C_DIM}Todos os quants deixam o Engram (10.7 GiB) no SSD via "
                + ("--load-mode mmap --lazy-mode on" if gpu.backend == "metal" else "-dple")
                + f".{C_RESET}"
            ],
            header_block=render_stepper(steps, 1),
        )

        # ── Passo 3: Contexto ──────────────────────────────────────────────
        ctx_opts, default_ctx_idx = build_ctx_options(
            gpu.vram_free_gb, gpu.detected, current_ctx=cur_ctx, backend=gpu.backend, ram_total_gb=mem.ram_total_gb
        )
        chosen_ctx = int(
            tui_select(
                "Passo 3 — Contexto padrao (usado em make cli / web / full)",
                ctx_opts,
                default_idx=default_ctx_idx,
                subtitle_lines=[
                    f"{C_DIM}30/40 camadas sao DeltaNet (fixo); >=128k usa IQ4_NL + -ictk q8_0 (100% em 66k tokens!).{C_RESET}"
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
                "Passo 4 — Folga minima de RAM pro SO" + ("" if pu.is_macos() else " (cgroup v2, Swap=0)"),
                ram_opts,
                default_idx=default_ram_idx,
                subtitle_lines=[
                    f"{C_DIM}O kernel Linux garante fisicamente essa folga e protege seu tmux/desktop.{C_RESET}"
                    if pu.is_linux()
                    else f"{C_DIM}macOS nao tem cgroup: a folga e usada como referencia nos avisos (sem teto rigido).{C_RESET}"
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
                        f"{C_GREEN}✓{C_RESET} Folga RAM: {C_BOLD}{chosen_ram_headroom:.0f} GB{C_RESET}"
                        + ("" if pu.is_macos() else " (cgroup v2, Swap=0)"),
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
        eng = engine_name()
        built_badge = (
            f"{C_GREEN}✓ Ja compilado{C_RESET}"
            if built
            else f"{C_YELLOW}○ Pendente ({'Metal' if cuda_arch_str == 'metal' else f'CUDA_ARCH={cuda_arch_str}'}){C_RESET}"
        )
        dl_badge = f"{C_GREEN}✓ Ja baixado em models/{chosen_quant}/{C_RESET}" if downloaded else f"{C_YELLOW}○ Pendente de download{C_RESET}"
        sync_status = [
            f"Config salva : {C_BOLD}{chosen_quant}{C_RESET} @ {C_BOLD}{chosen_ctx:,}{C_RESET} ctx | folga {C_BOLD}{chosen_ram_headroom:.0f} GB RAM{C_RESET}",
            f"{eng:<12} : {built_badge}",
            f"Modelo {chosen_quant}: {dl_badge}",
        ]

        if built and downloaded:
            sync_opts = [
                ("done", f"Tudo pronto — finalizar agora {C_GREEN}(Nada pendente!){C_RESET}"),
                ("rebuild", f"Recompilar {eng} mesmo assim"),
            ]
        elif built and not downloaded:
            sync_opts = [
                ("download", f"Baixar {chosen_quant} + Engram agora {C_GREEN}(Rec.){C_RESET}"),
                ("done", "Pular download por enquanto (baixar depois com make download)"),
            ]
        else:
            sync_opts = [
                ("all", f"Compilar {eng} + baixar {chosen_quant} agora {C_GREEN}(Rec.){C_RESET}"),
                ("build_only", f"Apenas compilar {eng} (baixar modelo depois)"),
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
            if not run_build_step(profile["recommended_cuda_arch"], stepper_block=render_stepper(steps, 4)):
                return 1
        if sync_choice in ("all", "download"):
            if not run_download_step(chosen_quant, stepper_block=render_stepper(steps, 4)):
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
