#!/usr/bin/env python3
"""
qwen4-turing-lab — Pure Terminal Chat TUI with Live Telemetry

Interface leve de terminal (100% Python stdlib, sem dependencias externas)
para conversar com o servidor local (`make run` / `make run-128k`) exibindo
em tempo real:
  - Prefill tok/s & Decode tok/s (do servidor + streaming ao vivo)
  - Uso de contexto (tokens usados / limite do slot em %)
  - VRAM usada e livre (nvidia-smi) — ou memoria unificada no Apple Silicon
  - RAM livre (Linux /proc/meminfo ou macOS vm_stat)

Comandos no chat:
  /think on|off   Ativa ou desativa modo de raciocinio (<think>) do Qwen4
  /stats          Mostra telemetria completa atual de VRAM, RAM e contexto
  /clear          Limpa o historico da conversa (zera contexto)
  /help           Lista comandos
  /quit           Encerra o chat (o servidor continua no ar)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from doctor import detect_gpu  # noqa: E402
import platform_utils as pu  # noqa: E402
from run_safe import find_free_port, is_port_free  # noqa: E402
from setup_wizard import PROFILE_PATH, ask_choice, build_ctx_options, tui_tabbed_menu  # noqa: E402


# Cores ANSI basicas (funcionam bem em qualquer terminal / tmux)
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_CYAN = "\033[36m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_RED = "\033[31m"
C_MAGENTA = "\033[35m"


def make_opener(base_url: str) -> urllib.request.OpenerDirector:
    if "127.0.0.1" in base_url or "localhost" in base_url:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def get_vram_stats() -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Retorna (used_gb, free_gb, total_gb) via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None, None, None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).decode("utf-8").strip()
        parts = [float(x.strip()) / 1024.0 for x in out.splitlines()[0].split(",")]
        return round(parts[0], 2), round(parts[1], 2), round(parts[2], 2)
    except Exception:
        return None, None, None


def get_ram_stats() -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Retorna (used_gb, avail_gb, total_gb) no mesmo formato do `free` (Linux ou macOS)."""
    try:
        total, avail = pu.memory_gb()
        if total <= 0:
            return None, None, None
        return round(max(0.0, total - avail), 1), round(avail, 1), round(total, 1)
    except Exception:
        return None, None, None


def get_llm_process_mem() -> Tuple[Optional[float], Optional[float]]:
    """Retorna (rss_anon_gb, rss_file_mmap_gb) do llama-server local (macOS: RSS total, mmap=None)."""
    try:
        pid = pu.find_pid("llama-server")
        if pid is None:
            return None, None
        return pu.process_mem_split_gb(pid)
    except Exception:
        return None, None


def fetch_server_info(opener: urllib.request.OpenerDirector, base_url: str) -> Tuple[str, int]:
    """Descobre nome do modelo e tamanho real do contexto (n_ctx) no servidor."""
    model_name = "qwen4-35b-a3b"
    n_ctx = 0

    try:
        with opener.open(f"{base_url}/v1/models", timeout=3) as r:
            data = json.loads(r.read().decode("utf-8"))
        items = data.get("data", [])
        if items:
            model_name = Path(items[0].get("id", model_name)).name
    except Exception:
        pass

    # Tenta ler n_ctx real de /props ou /slots (suportado por llama-server / ik_llama)
    for ep in ("/props", "/slots"):
        try:
            with opener.open(f"{base_url}{ep}", timeout=2) as r:
                info = json.loads(r.read().decode("utf-8"))
            if isinstance(info, dict):
                ctx_val = (
                    info.get("default_generation_settings", {}).get("n_ctx")
                    or info.get("n_ctx")
                )
                if ctx_val:
                    n_ctx = int(ctx_val)
                    break
            elif isinstance(info, list) and info:
                ctx_val = info[0].get("n_ctx")
                if ctx_val:
                    n_ctx = int(ctx_val)
                    break
        except Exception:
            pass

    return model_name, n_ctx


_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"[-_.](?:UD-)?(?:I?Q\d[A-Z0-9_]*|F16|F32|BF16|MXFP4[A-Z0-9_]*)$", re.IGNORECASE
)


def prompt_label(model_name: str) -> str:
    """Rotulo curto do prompt do chat a partir do arquivo GGUF (ex.: 'qwen3.5-9b')."""
    label = Path(model_name or "").name
    if label.lower().endswith(".gguf"):
        label = label[:-5]
    label = _SHARD_RE.sub("", label)
    label = _QUANT_RE.sub("", label)
    return label.lower() or "modelo"


ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def visible_len(text: str) -> int:
    return len(ANSI_RE.sub("", text))


def pack_blocks(blocks: List[str], max_width: int, sep: str = f"  {C_DIM}|{C_RESET}  ") -> List[str]:
    """Agrupa bloquinhos inteiros por linha sem nunca quebrar um bloco no meio."""
    sep_len = visible_len(sep)
    lines: List[str] = []
    current = ""
    current_len = 0

    for blk in blocks:
        blk_len = visible_len(blk)
        if not current:
            current = blk
            current_len = blk_len
        elif current_len + sep_len + blk_len <= max_width:
            current += sep + blk
            current_len += sep_len + blk_len
        else:
            lines.append(current)
            current = blk
            current_len = blk_len

    if current:
        lines.append(current)
    return lines


def render_telemetry_bar(
    ctx_used: int,
    ctx_total: int,
    prefill_tps: Optional[float],
    decode_tps: Optional[float],
    think_on: bool,
    term_width: Optional[int] = None,
) -> str:
    v_used, v_free, v_tot = get_vram_stats()
    r_used, r_avail, r_tot = get_ram_stats()
    llm_anon, llm_mmap = get_llm_process_mem()

    if ctx_total > 0:
        pct = (ctx_used / ctx_total) * 100.0
        ctx_str = f"{ctx_used:,}/{ctx_total:,} ({pct:.1f}%)"
    else:
        ctx_str = f"{ctx_used:,} tok"

    pp_str = f"{prefill_tps:.1f}" if prefill_tps is not None else "-"
    tg_str = f"{decode_tps:.1f}" if decode_tps is not None else "-"

    vram_str = f"{v_used:.2f}/{v_tot:.1f}GB ({v_free:.2f}GB free)" if v_tot else "N/A"
    unified = pu.is_apple_silicon()
    ram_str = f"{r_used:.1f}/{r_tot:.1f}GB ({r_avail:.1f}GB free)" if r_tot else "N/A"
    think_str = f"{C_YELLOW}ON{C_RESET}" if think_on else f"{C_DIM}OFF{C_RESET}"

    cols = term_width or shutil.get_terminal_size((80, 24)).columns
    width = max(40, min(100, cols - 1))
    sep = C_DIM + ("─" * width) + C_RESET

    perf_blocks = [
        f"{C_BOLD}{C_CYAN}Decode:{C_RESET} {C_GREEN}{tg_str} tok/s{C_RESET}",
        f"{C_CYAN}Prefill:{C_RESET} {pp_str} tok/s",
        f"{C_CYAN}Ctx:{C_RESET} {ctx_str}",
        f"{C_CYAN}Think:{C_RESET} {think_str}",
    ]
    if unified:
        # Apple Silicon: GPU e CPU dividem o mesmo pool — mostra so a memoria unificada
        hw_blocks = [f"{C_MAGENTA}Mem (unificada):{C_RESET} {ram_str}"]
    else:
        hw_blocks = [
            f"{C_MAGENTA}VRAM:{C_RESET} {vram_str}",
            f"{C_MAGENTA}RAM:{C_RESET} {ram_str}",
        ]
    if llm_anon is not None and llm_mmap is not None:
        hw_blocks.append(f"{C_MAGENTA}LLM:{C_RESET} {llm_anon:.1f}GB + {llm_mmap:.1f}GB mmap")
    elif llm_anon is not None:
        hw_blocks.append(f"{C_MAGENTA}LLM (RSS):{C_RESET} {llm_anon:.1f}GB")

    body_lines = pack_blocks(perf_blocks, width) + pack_blocks(hw_blocks, width)
    return "\n".join([sep, *body_lines, sep])


def stream_chat_completion(
    opener: urllib.request.OpenerDirector,
    base_url: str,
    messages: List[Dict[str, str]],
    think_on: bool,
    temperature: float,
    max_tokens: int,
) -> Tuple[str, Optional[float], Optional[float], int]:
    payload: Dict[str, Any] = {
        "model": "local",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": think_on},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    content_parts: List[str] = []
    in_think = False
    t_start = time.perf_counter()
    t_first_tok: Optional[float] = None
    stream_tokens = 0
    prefill_tps: Optional[float] = None
    decode_tps: Optional[float] = None
    total_ctx_tokens = 0

    with opener.open(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if "timings" in chunk and isinstance(chunk["timings"], dict):
                t = chunk["timings"]
                if t.get("prompt_per_second"):
                    prefill_tps = float(t["prompt_per_second"])
                if t.get("predicted_per_second"):
                    decode_tps = float(t["predicted_per_second"])

            if "usage" in chunk and isinstance(chunk["usage"], dict):
                u = chunk["usage"]
                if u.get("total_tokens"):
                    total_ctx_tokens = int(u["total_tokens"])

            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}

            reasoning_piece = delta.get("reasoning_content")
            if reasoning_piece:
                if t_first_tok is None:
                    t_first_tok = time.perf_counter()
                stream_tokens += 1
                if not in_think:
                    sys.stdout.write(f"{C_DIM}[pensando] ")
                    in_think = True
                sys.stdout.write(reasoning_piece)
                sys.stdout.flush()

            content_piece = delta.get("content")
            if content_piece:
                if t_first_tok is None:
                    t_first_tok = time.perf_counter()
                stream_tokens += 1
                if in_think:
                    sys.stdout.write(f"\n{C_RESET}")
                    in_think = False
                sys.stdout.write(content_piece)
                sys.stdout.flush()
                content_parts.append(content_piece)

    if in_think:
        sys.stdout.write(C_RESET)
    sys.stdout.write("\n")
    sys.stdout.flush()

    dt_gen = (time.perf_counter() - t_first_tok) if t_first_tok else (time.perf_counter() - t_start)
    if decode_tps is None and stream_tokens > 1 and dt_gen > 0:
        decode_tps = stream_tokens / dt_gen

    full_content = "".join(content_parts).strip()
    # Limpa eventuais blocos <think> inline para nao poluir o historico enviado no proximo turno
    clean_content = re.sub(r"<think>.*?</think>\s*", "", full_content, flags=re.DOTALL).strip()
    return clean_content, prefill_tps, decode_tps, total_ctx_tokens


def is_our_llama_server(opener: urllib.request.OpenerDirector, base_url: str) -> bool:
    """Confirma que o servico respondendo na porta e um llama-server (nao Spring/Node/etc)."""
    try:
        with opener.open(f"{base_url}/health", timeout=1.0) as r:
            if r.status != 200:
                return False
            body = json.loads(r.read().decode("utf-8", errors="replace"))
            return isinstance(body, dict) and ("slots_idle" in body or body.get("status") in ("ok", "loading model"))
    except Exception:
        return False


def wait_for_health(opener: urllib.request.OpenerDirector, base_url: str, timeout_s: float = 45.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if is_our_llama_server(opener, base_url):
            return True
        time.sleep(0.4)
    return False


def open_in_browser(url: str) -> None:
    if not pu.open_url(url):
        print(f"{C_DIM}[INFO] Abra no navegador: {url}{C_RESET}")


def load_saved_profile() -> Dict[str, Any]:
    if PROFILE_PATH.exists():
        try:
            return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_profile_fields(updates: Dict[str, Any]) -> Dict[str, Any]:
    prof = load_saved_profile()
    prof.update(updates)
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text(json.dumps(prof, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return prof


def start_managed_server(model: str, port: int, ctx: int, kv_profile: str = "") -> subprocess.Popen:
    log_path = Path("results/_tui_server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    srv_cmd = [
        sys.executable,
        str(SCRIPT_DIR / "run_safe.py"),
        "--port",
        str(port),
    ]
    if model:
        srv_cmd.extend(["--model", model])
    if ctx > 0:
        srv_cmd.extend(["--ctx", str(ctx)])
    if kv_profile:
        srv_cmd.extend(["--kv-profile", kv_profile])
    return subprocess.Popen(srv_cmd, stdout=log_file, stderr=subprocess.STDOUT)


def stop_managed_server(proc: Optional[subprocess.Popen], port: Optional[int] = None) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except KeyboardInterrupt:
        # Segundo Ctrl+C forca encerramento imediato sem despejar traceback
        proc.kill()
        try:
            proc.wait(timeout=2)
        except BaseException:
            pass
    except Exception:
        proc.kill()
        try:
            proc.wait(timeout=2)
        except BaseException:
            pass
    # Garante que a porta realmente foi liberada antes de subir nova instancia
    if port:
        deadline = time.time() + 5.0
        try:
            while time.time() < deadline and (not is_port_free(port)):
                time.sleep(0.15)
        except KeyboardInterrupt:
            pass


def interactive_config_menu(
    current_ctx: int, current_think: bool, current_port: int, server_running: bool = True
) -> Optional[Dict[str, Any]]:
    """Painel unico com tabs horizontais (←/→/Tab) para alterar contexto, RAM, thinking e porta."""
    gpu = detect_gpu()
    prof = load_saved_profile()
    cur_ram = float(prof.get("ram_headroom_gb", 6.0) or 6.0)
    cur_cache = str(prof.get("moe_cache_mode", "auto") or "auto")

    # Quando o proprio llama-server ja esta ocupando VRAM, considera a VRAM que
    # ficara livre apos reiniciar o servidor (evita cair em falso modo CPU-only!).
    effective_vram_free = gpu.vram_free_gb
    if gpu.detected and server_running:
        effective_vram_free = max(gpu.vram_free_gb, round(gpu.vram_gb - 0.65, 2))

    _ram_total, _ = pu.memory_gb()
    ctx_opts, ctx_idx = build_ctx_options(
        effective_vram_free, gpu.detected, current_ctx=current_ctx, backend=gpu.backend, ram_total_gb=_ram_total
    )

    ram_raw = [
        ("6.0", "6 GB livres — equilibrio seguro"),
        ("4.0", "4 GB livres — mais cache mmap"),
        ("8.0", "8 GB livres — multitarefa pesada"),
    ]
    ram_opts = []
    ram_idx = 0
    for idx, (val, desc) in enumerate(ram_raw):
        tag = f" [{C_YELLOW}Atual{C_RESET}]" if abs(float(val) - cur_ram) < 0.1 else ""
        if tag:
            ram_idx = idx
        ram_opts.append((val, f"{desc}{tag}"))

    think_opts = [
        ("off", f"OFF — resposta direta e rapida{f' [{C_YELLOW}Atual{C_RESET}]' if not current_think else ''}"),
        ("on", f"ON  — mostra raciocinio <think>{f' [{C_YELLOW}Atual{C_RESET}]' if current_think else ''}"),
    ]
    think_idx = 1 if current_think else 0

    port_raw = [("8080", "8080 (padrao)"), ("8088", "8088 (alternativa dev)"), ("11435", "11435 (estilo Ollama)")]
    port_opts = []
    port_idx = 0
    for idx, (val, desc) in enumerate(port_raw):
        tag = f" [{C_YELLOW}Atual{C_RESET}]" if int(val) == current_port else ""
        if tag:
            port_idx = idx
        port_opts.append((val, f"{desc}{tag}"))

    cache_opts = [
        ("auto", f"AUTO — ClassLRU (cs=0.92) usando VRAM livre apos ctx+monitor{f' [{C_YELLOW}Atual{C_RESET}]' if cur_cache == 'auto' else ''} [{C_GREEN}Rec.{C_RESET}]"),
        ("off", f"OFF  — desativa cache MoE na VRAM (maxima folga pro monitor){f' [{C_YELLOW}Atual{C_RESET}]' if cur_cache == 'off' else ''}"),
    ]
    cache_idx = 1 if cur_cache == "off" else 0

    tabs = [
        {
            "id": "ctx",
            "label": "Contexto",
            "options": ctx_opts,
            "selected": ctx_idx,
            "hint": "Contextos menores deixam mais memoria unificada para os experts (menos leitura do SSD)."
            if gpu.backend == "metal"
            else "Cada contexto ja aplica seu melhor combo validado de KV + Indexer + ClassLRU.",
        },
        {
            "id": "cache",
            "label": "MoE Cache",
            "options": cache_opts,
            "selected": cache_idx,
            "hint": "Descoberta Roofline: ClassLRU + cpu-share 0.92 mantem experts quentes na GDDR6.",
        },
        {
            "id": "ram",
            "label": "Folga RAM",
            "options": ram_opts,
            "selected": ram_idx,
            "hint": "Teto fisico via cgroup v2 (Swap=0) mantendo essa folga livre pro SO."
            if pu.is_linux()
            else "macOS nao tem cgroup: folga usada so como referencia nos avisos.",
        },
        {
            "id": "think",
            "label": "Thinking",
            "options": think_opts,
            "selected": think_idx,
            "hint": "Aplica imediatamente no proximo turno sem reiniciar o servidor.",
        },
        {
            "id": "port",
            "label": "Porta",
            "options": port_opts,
            "selected": port_idx,
            "hint": "Se a porta estiver ocupada por outro servico, pula para a proxima livre.",
        },
    ]

    if gpu.backend != "cuda":
        # ClassLRU (--moe-cache-mib) so existe no ik_llama.cpp com CUDA
        tabs = [t for t in tabs if t["id"] != "cache"]

    result = tui_tabbed_menu("Configuracao (←/→ ou Tab entre abas)", tabs)
    if result is None:
        print(f"{C_DIM}[Cancelado]{C_RESET}")
        return None

    new_ctx = int(result["ctx"])
    new_cache = result.get("cache", cur_cache)
    new_ram = float(result["ram"])
    new_think = result["think"] == "on"
    new_port = int(result["port"])

    save_profile_fields(
        {
            "recommended_ctx": new_ctx,
            "kv_profile": "auto",
            "moe_cache_mode": new_cache,
            "ram_headroom_gb": new_ram,
            "preferred_port": new_port,
            "configured_by_user": True,
        }
    )
    print(
        f"{C_GREEN}[OK] Salvo:{C_RESET} ctx={new_ctx:,} (KV+LRU auto) | MoE Cache={new_cache.upper()} | "
        f"RAM livre={new_ram:.0f}GB | Think={'ON' if new_think else 'OFF'} | Porta={new_port}"
    )
    return {
        "ctx": new_ctx,
        "cache": new_cache,
        "prev_cache": cur_cache,
        "ram": new_ram,
        "think": new_think,
        "port": new_port,
        "prev_ram": cur_ram,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat TUI puro de terminal com telemetria ao vivo")
    parser.add_argument("--url", default="", help="Base URL explicita (vazio = auto 127.0.0.1:<porta>)")
    parser.add_argument("--temp", type=float, default=0.6, help="Temperatura de geracao (padrao: 0.6)")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Maximo de tokens por resposta")
    parser.add_argument("--think", action="store_true", help="Inicia com modo de raciocinio (<think>) ligado")
    parser.add_argument("--ensure-server", action="store_true", help="Sobe o servidor seguro automaticamente se nao estiver no ar")
    parser.add_argument("--open-browser", action="store_true", help="Abre tambem a interface web no navegador")
    parser.add_argument("--model", default="", help="Vazio = usa quant salvo no perfil")
    parser.add_argument("--ctx", type=int, default=0, help="0 = usa o contexto salvo no perfil")
    parser.add_argument("--kv-profile", default="", help="Vazio = usa o perfil KV salvo ou auto")
    parser.add_argument("--port", type=int, default=0, help="0 = porta do perfil (8080) ou proxima livre")
    args = parser.parse_args()

    saved_prof = load_saved_profile()
    active_port = args.port if args.port > 0 else int(saved_prof.get("preferred_port", 8080) or 8080)
    base_url = args.url.rstrip("/") if args.url else f"http://127.0.0.1:{active_port}"
    opener = make_opener(base_url)
    spawned_proc: Optional[subprocess.Popen] = None
    effective_ctx = args.ctx

    # Verifica se ja existe um llama-server NOSSO na porta; se a porta estiver ocupada por
    # outro app (ex: Docker/Node/Java na 8080), pula automaticamente para a proxima porta livre!
    server_up = is_our_llama_server(opener, base_url)
    if not server_up and args.ensure_server:
        if (not args.url) and (not is_port_free(active_port)):
            new_port = find_free_port(active_port + 1)
            print(f"{C_YELLOW}[INFO] Porta {active_port} ocupada por outro servico — usando porta livre {new_port}.{C_RESET}")
            active_port = new_port
            base_url = f"http://127.0.0.1:{active_port}"
            opener = make_opener(base_url)

        # Se o usuario ainda nao definiu um contexto padrao e nao passou CTX=, pergunta 1x e salva!
        if effective_ctx <= 0 and (not saved_prof.get("configured_by_user")) and sys.stdin.isatty():
            gpu = detect_gpu()
            print(f"\n{C_BOLD}{C_CYAN}[Primeira execucao]{C_RESET} Escolha seu contexto padrao (pode mudar depois com /config):")
            _ram_total, _ = pu.memory_gb()
            ctx_opts, rec_idx = build_ctx_options(
                gpu.vram_free_gb, gpu.detected, backend=gpu.backend, ram_total_gb=_ram_total
            )
            effective_ctx = int(ask_choice("Contexto padrao", ctx_opts, default_idx=rec_idx))
            save_profile_fields({"recommended_ctx": effective_ctx, "configured_by_user": True})
            print(f"{C_GREEN}[OK] Contexto padrao {effective_ctx} salvo.{C_RESET}")

        ctx_label = str(effective_ctx) if effective_ctx > 0 else str(saved_prof.get("recommended_ctx", "auto"))
        print(f"{C_DIM}[INFO] Subindo servidor seguro (ctx={ctx_label}) em {base_url}...{C_RESET}")
        spawned_proc = start_managed_server(args.model, active_port, effective_ctx, kv_profile=args.kv_profile)
        # Modelos grandes via mmap (ex.: Mac 16 GB lendo do SSD) podem levar minutos para carregar
        server_up = wait_for_health(opener, base_url, timeout_s=300.0 if pu.is_macos() else 90.0)
        if not server_up:
            print(f"{C_RED}[ERRO] O servidor nao respondeu a tempo. Veja results/_tui_server.log.{C_RESET}")
            stop_managed_server(spawned_proc)
            return 1
    elif not server_up:
        print(f"{C_RED}[ERRO] Servidor local nao encontrado em {base_url}.{C_RESET}")
        print("Suba com `make server` ou rode direto `make cli` / `make full` (sobe sozinho).")
        return 1

    if args.open_browser:
        open_in_browser(base_url)

    model_name, ctx_total = fetch_server_info(opener, base_url)
    think_on = args.think
    messages: List[Dict[str, str]] = []
    ctx_used = 0
    last_pp: Optional[float] = None
    last_tg: Optional[float] = None

    cols = shutil.get_terminal_size((80, 24)).columns
    header_w = max(40, min(100, cols - 1))
    print(f"\n{C_BOLD}{C_CYAN}qwen4-turing-lab — Terminal Chat TUI{C_RESET}")
    for hline in pack_blocks(
        [f"{C_DIM}Modelo: {model_name}{C_RESET}", f"{C_DIM}Endpoint: {base_url}{C_RESET}", f"{C_DIM}/config  /think on|off  /stats  /clear  /quit{C_RESET}"],
        header_w,
    ):
        print(hline)
    print(render_telemetry_bar(ctx_used, ctx_total, last_pp, last_tg, think_on))

    try:
        while True:
            try:
                user_input = input(f"\n{C_BOLD}{C_GREEN}>{C_RESET} ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user_input:
                continue

            low = user_input.lower()
            if low in ("/quit", "/exit", "exit", "quit"):
                break
            if low == "/clear":
                messages.clear()
                ctx_used = 0
                print(f"{C_YELLOW}[INFO] Historico e contexto da conversa zerados.{C_RESET}")
                print(render_telemetry_bar(ctx_used, ctx_total, last_pp, last_tg, think_on))
                continue
            if low == "/stats":
                print(render_telemetry_bar(ctx_used, ctx_total, last_pp, last_tg, think_on))
                continue
            if low in ("/think on", "/think off"):
                think_on = low.endswith("on")
                print(f"{C_YELLOW}[INFO] Modo thinking (<think>): {'ON' if think_on else 'OFF'}.{C_RESET}")
                continue
            if low in ("/config", "/ctx"):
                cfg = interactive_config_menu(ctx_total, think_on, active_port, server_running=True)
                if cfg is not None:
                    think_on = cfg["think"]
                    needs_restart = (
                        cfg["ctx"] != ctx_total
                        or cfg["cache"] != cfg["prev_cache"]
                        or abs(cfg["ram"] - cfg["prev_ram"]) > 0.05
                        or cfg["port"] != active_port
                    )
                    if needs_restart:
                        if spawned_proc is not None:
                            target_port = cfg["port"]
                            print(f"{C_DIM}[INFO] Reiniciando servidor (ctx={cfg['ctx']:,}, porta={target_port})...{C_RESET}")
                            stop_managed_server(spawned_proc, port=active_port)
                            if not is_port_free(target_port):
                                target_port = find_free_port(target_port + 1)
                            active_port = target_port
                            base_url = f"http://127.0.0.1:{active_port}"
                            opener = make_opener(base_url)
                            spawned_proc = start_managed_server(args.model, active_port, cfg["ctx"])
                            try:
                                ok = wait_for_health(opener, base_url, timeout_s=45.0)
                            except KeyboardInterrupt:
                                ok = False
                            if ok:
                                model_name, ctx_total = fetch_server_info(opener, base_url)
                                messages.clear()
                                ctx_used = 0
                                print(f"{C_GREEN}[OK] Servidor recarregado em {base_url} (ctx={ctx_total:,})!{C_RESET}")
                            else:
                                print(f"{C_RED}[ERRO] Servidor nao respondeu no restart. Veja results/_tui_server.log.{C_RESET}")
                        else:
                            print(f"{C_YELLOW}[INFO] Config salva. Reinicie o servidor externo para aplicar ctx/RAM/porta.{C_RESET}")
                print(render_telemetry_bar(ctx_used, ctx_total, last_pp, last_tg, think_on))
                continue
            if low == "/help":
                print(f"{C_DIM}Comandos: /config (ou /ctx) | /think on | /think off | /stats | /clear | /quit{C_RESET}")
                continue

            messages.append({"role": "user", "content": user_input})
            print(f"\n{C_BOLD}{C_CYAN}{prompt_label(model_name)}>{C_RESET} ", end="", flush=True)
            try:
                reply, pp, tg, tot_tok = stream_chat_completion(
                    opener, base_url, messages, think_on, args.temp, args.max_tokens
                )
                messages.append({"role": "assistant", "content": reply})
                if pp is not None:
                    last_pp = pp
                if tg is not None:
                    last_tg = tg
                if tot_tok > 0:
                    ctx_used = tot_tok
                else:
                    ctx_used += max(1, (len(user_input) + len(reply)) // 4)
            except KeyboardInterrupt:
                print(f"\n{C_YELLOW}[Interrompido]{C_RESET}")
                messages.pop()
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
                print(f"\n{C_RED}[ERRO HTTP {exc.code}] {err_body}{C_RESET}")
                messages.pop()
            except Exception as exc:
                print(f"\n{C_RED}[ERRO] {exc}{C_RESET}")
                messages.pop()

            print(render_telemetry_bar(ctx_used, ctx_total, last_pp, last_tg, think_on))
    finally:
        if spawned_proc is not None:
            print(f"{C_DIM}Encerrando servidor local iniciado por esta sessao...{C_RESET}")
            stop_managed_server(spawned_proc, port=active_port)
        else:
            print(f"{C_DIM}Ate mais! (O servidor em {base_url} continua ativo.){C_RESET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
