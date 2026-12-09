#!/usr/bin/env python3
"""
qwen4-turing-lab — Safe Baseline Benchmark Runner (ik_llama.cpp / llama.cpp)

IMPORTANTE (licao real de engenharia):
  O `llama-bench` nao suporta `-dple` / `-dexp`, o que faz modelos com tabela
  Engram gigante (10.7+ GiB) tentarem carregar 30+ GB na RAM e disparar o OOM
  killer em PCs de 32 GB RAM.

Por isso, este script usa `llama-cli` com `-dple -dexp -ot per_layer_token_embd=CPU`
e `choom -n +900` (protegendo tmux/desktop) no Linux; no macOS (llama.cpp mainline +
Metal) usa `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, medindo:
  - Prefill (prompt eval tokens/sec)
  - Decode  (eval tokens/sec)
  - Pico real de VRAM (MiB)
  - Pico real de RAM do processo (VmHWM / RSS em GiB)

Salva um JSON sanitizado em `results/` (sem hostname, username ou paths absolutos).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import platform_utils as pu  # noqa: E402


class ResourceMonitor:
    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.peak_vram_mib: float = 0.0
        self.peak_ram_gib: float = 0.0
        self.pid: Optional[int] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            # Monitora VRAM
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    timeout=1.5,
                ).decode("utf-8").strip()
                if out:
                    val = float(out.splitlines()[0].strip())
                    if val > self.peak_vram_mib:
                        self.peak_vram_mib = val
            except Exception:
                pass

            # Monitora RSS do processo filho (Linux /proc/<pid>/status, macOS ps)
            if self.pid:
                rss_gib = pu.process_rss_gb(self.pid)
                if rss_gib is not None and rss_gib > self.peak_ram_gib:
                    self.peak_ram_gib = rss_gib

            self._stop.wait(self.interval_s)

    def start(self, pid: Optional[int] = None) -> None:
        self.pid = pid
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> Tuple[float, float]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        return round(self.peak_vram_mib, 1), round(self.peak_ram_gib, 2)


def get_gpu_label() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode("utf-8").strip()
        return out.splitlines()[0] if out else "CPU-only"
    except Exception:
        if pu.is_apple_silicon():
            total, _ = pu.memory_gb()
            return f"{pu.mac_chip_name()} GPU (Metal), {total:.0f} GB unificada"
        return "CPU-only"


def get_available_ram_gib() -> float:
    try:
        return round(pu.memory_gb()[1], 2)
    except Exception:
        return 0.0


def find_cli_binary(requested: str) -> Tuple[Optional[str], str]:
    if requested != "auto":
        p = shutil.which(requested) or (requested if Path(requested).exists() else None)
        return p, "custom"
    local = [
        (Path("third_party/ik_llama.cpp/build/bin/llama-cli"), "ik_llama.cpp"),
        (Path("third_party/llama.cpp/build/bin/llama-cli"), "llama.cpp"),
    ]
    if pu.is_macos():
        local.reverse()
    for candidate, name in local:
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate), name
    found = shutil.which("llama-cli")
    return found, "llama.cpp"


def parse_timings(stderr_text: str) -> Tuple[Optional[float], Optional[float], Optional[int], Optional[int]]:
    """Extrai prompt eval (prefill) e eval (decode) tok/s do log padrao do ik_llama/llama-cli."""
    pp_tps = None
    tg_tps = None
    pp_tokens = None
    tg_tokens = None

    m_pp = re.search(
        r"prompt eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*(?:tokens|runs).*?([\d.]+)\s*tokens per second",
        stderr_text,
    )
    if m_pp:
        pp_tokens = int(m_pp.group(1))
        pp_tps = round(float(m_pp.group(2)), 2)

    m_tg = re.search(
        r"(?<!prompt )eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*(?:tokens|runs).*?([\d.]+)\s*tokens per second",
        stderr_text,
    )
    if m_tg:
        tg_tokens = int(m_tg.group(1))
        tg_tps = round(float(m_tg.group(2)), 2)

    return pp_tps, tg_tps, pp_tokens, tg_tokens


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark seguro com -dple -dexp e protecao OOM (choom) via llama-cli"
    )
    parser.add_argument("--model", required=True, help="Caminho para o shard principal .gguf")
    parser.add_argument("--label", default="baseline-ik-llama", help="Nome da execucao para salvar em results/")
    parser.add_argument("--llama-cli", default="auto", help="Binario do llama-cli (ou 'auto')")
    parser.add_argument("--ngl", type=int, default=99, help="Camadas GPU (-ngl)")
    parser.add_argument("--ncmoe", type=int, default=40, help="Camadas MoE na CPU (--n-cpu-moe)")
    parser.add_argument("--ctx", type=int, default=4096, help="Contexto seguro para benchmark")
    parser.add_argument("--threads", type=int, default=0, help="Threads CPU (0 = nucleos fisicos / de performance)")
    parser.add_argument("--tg", type=int, default=128, help="Tokens gerados no decode (-n)")
    parser.add_argument("--reps", type=int, default=1, help="Repeticoes para media")
    parser.add_argument("--ram-headroom", type=float, default=6.0, help="Folga obrigatoria de RAM livre (GiB, padrao: 6.0)")
    parser.add_argument("--extra-args", default="", help="Flags extras opcionais")
    args = parser.parse_args()

    if args.threads <= 0:
        from doctor import detect_cpu  # noqa: E402

        args.threads = max(1, detect_cpu().physical_cores)

    cli_bin, engine_name = find_cli_binary(args.llama_cli)
    if not cli_bin:
        print("[ERRO] Binario 'llama-cli' nao encontrado. Compile com: make setup")
        return 1

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[ERRO] Arquivo de modelo nao encontrado: {model_path.name}")
        return 1

    # Inspeciona flags suportadas
    try:
        help_proc = subprocess.run([cli_bin, "--help"], capture_output=True, text=True, timeout=5)
        help_text = (help_proc.stdout or "") + "\n" + (help_proc.stderr or "")
    except Exception:
        help_text = ""

    # Guardrail critico de RAM antes de executar!
    avail_ram = get_available_ram_gib()
    has_dple = "-dple" in help_text
    ram_cap_gib = int(max(4.0, avail_ram - args.ram_headroom)) if avail_ram > 0 else 0
    ram_high_gib = max(4, ram_cap_gib - 2) if ram_cap_gib > 0 else 0
    if pu.is_macos() and avail_ram > 0 and ram_cap_gib < 12:
        # Sem cgroup no macOS: nao ha teto rigido a aplicar, entao so avisamos
        print(
            f"[AVISO] Apenas {avail_ram:.1f} GiB livres agora. No macOS nao ha teto de RAM (cgroup); "
            "feche apps pesados — experts que nao couberem serao lidos do SSD (mais lento)."
        )
    elif avail_ram > 0 and ram_cap_gib < 12:
        print(
            f"[BLOQUEADO PELO GUARDRAIL DE RAM] Com {args.ram_headroom:.1f} GiB de folga, "
            f"sobram apenas {ram_cap_gib} GiB para o modelo (RAM livre: {avail_ram:.1f} GiB)."
        )
        print("Feche apps pesados ou reduza --ram-headroom para rodar com seguranca.")
        return 2

    # Prompt tecnico padronizado (~180-220 tokens) para medir prefill + decode reais
    bench_prompt = (
        "Explique em topicos objetivos como uma arquitetura Mixture-of-Experts (MoE) com "
        "Gated DeltaNet e uma tabela Engram esparsa em SSD NVMe consegue rodar em uma GPU "
        "de 6 GB de VRAM combinada com 32 GB de RAM DDR4. Inclua um resumo dos gargalos "
        "de largura de banda no prefill e no decode, e de um exemplo curto em pseudocodigo."
    )

    cmd: List[str] = [
        cli_bin,
        "-m",
        str(model_path),
        "-ngl",
        str(args.ngl),
        "-t",
        str(args.threads),
        "-c",
        str(args.ctx),
        "-n",
        str(args.tg),
        "--temp",
        "0",
        "--no-display-prompt",
        "-p",
        bench_prompt,
    ]
    # Flags de Engram/MoE so fazem sentido no Qwen4; outros GGUFs rodam em modo generico
    qwen4 = "qwen4" in model_path.name.lower()
    if not qwen4:
        has_dple = False
    if qwen4 and "-ot" in help_text:
        cmd.extend(["-ot", "per_layer_token_embd=CPU"])
    if has_dple:
        cmd.append("-dple")
    elif qwen4 and "--load-mode" in help_text:
        # llama.cpp mainline (guia Unsloth Qwen4): Engram lido sob demanda do SSD
        cmd.extend(["--load-mode", "mmap"])
        if "--lazy-mode" in help_text:
            cmd.extend(["--lazy-mode", "on"])
    # llama-cli mainline entra em modo conversa por padrao; benchmark precisa de 1 turno so
    if "-no-cnv" in help_text:
        cmd.append("-no-cnv")
    elif "--single-turn" in help_text:
        cmd.append("--single-turn")
    if qwen4 and "-dexp" in help_text:
        cmd.append("-dexp")
    if qwen4 and args.ncmoe > 0:
        if "--n-cpu-moe" in help_text:
            cmd.extend(["--n-cpu-moe", str(args.ncmoe)])
        elif "-ncmoe" in help_text:
            cmd.extend(["-ncmoe", str(args.ncmoe)])
    if "-fa" in help_text:
        cmd.extend(["-fa", "on"])
    if args.extra_args.strip():
        cmd.extend(args.extra_args.strip().split())

    exec_cmd = ["choom", "-n", "+900", "--"] + cmd if shutil.which("choom") else cmd
    cgroup_on = False
    if ram_cap_gib > 0 and shutil.which("systemd-run"):
        try:
            chk = subprocess.run(
                ["systemd-run", "--user", "--scope", "-p", "MemoryMax=1G", "true"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4,
            )
            if chk.returncode == 0:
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
                cgroup_on = True
        except Exception:
            pass

    print(f"[INFO] Benchmark seguro '{args.label}' em {model_path.name}")
    print(
        f"[INFO] RAM livre antes: {avail_ram:.1f} GiB | Teto cgroup: "
        f"{f'{ram_high_gib}G/{ram_cap_gib}G (folga {args.ram_headroom:.0f}G, Swap=0)' if cgroup_on else 'OFF'} "
        f"| dple={has_dple} | choom={'ON' if shutil.which('choom') else 'OFF'}"
    )

    pp_runs: List[float] = []
    tg_runs: List[float] = []
    peak_vram_max = 0.0
    peak_ram_max = 0.0
    t_total = 0.0
    last_pp_tok = None
    last_tg_tok = None

    for rep in range(1, args.reps + 1):
        print(f"  -> Rodada {rep}/{args.reps}...")
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            exec_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        monitor = ResourceMonitor()
        monitor.start(pid=proc.pid)
        stdout_txt, stderr_txt = proc.communicate()
        dt = round(time.perf_counter() - t0, 2)
        pvram, pram = monitor.stop()
        t_total += dt
        peak_vram_max = max(peak_vram_max, pvram)
        peak_ram_max = max(peak_ram_max, pram)

        if proc.returncode != 0:
            print(f"[ERRO] llama-cli saiu com codigo {proc.returncode}:")
            print((stderr_txt or stdout_txt)[-1200:])
            return proc.returncode

        pp_tps, tg_tps, pp_tok, tg_tok = parse_timings(stderr_txt)
        if pp_tps is not None:
            pp_runs.append(pp_tps)
        if tg_tps is not None:
            tg_runs.append(tg_tps)
        last_pp_tok = pp_tok
        last_tg_tok = tg_tok
        print(f"     Prefill: {pp_tps} tok/s | Decode: {tg_tps} tok/s | Pico VRAM: {pvram} MiB | Pico RAM: {pram} GiB | {dt}s")

    pp_avg = round(sum(pp_runs) / len(pp_runs), 2) if pp_runs else None
    tg_avg = round(sum(tg_runs) / len(tg_runs), 2) if tg_runs else None

    summary = {
        "label": args.label,
        "engine": engine_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": get_gpu_label(),
        "model_file": model_path.name,
        "config": {
            "ngl": args.ngl,
            "ncmoe": args.ncmoe,
            "ctx": args.ctx,
            "threads": args.threads,
            "dple": has_dple,
            "platform": pu.system(),
            "dexp": ("-dexp" in help_text),
            "pp_tokens": last_pp_tok,
            "tg_tokens": last_tg_tok or args.tg,
            "reps": args.reps,
        },
        "metrics": {
            "prefill_tok_s": pp_avg,
            "decode_tok_s": tg_avg,
            "peak_vram_mib": peak_vram_max,
            "peak_ram_gib": peak_ram_max,
            "wall_time_s": round(t_total, 2),
        },
    }

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.label}.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n--- RESULTADO SANITIZADO ---")
    print(f"  Prefill         : {pp_avg} tok/s ({last_pp_tok} tokens)")
    print(f"  Decode          : {tg_avg} tok/s ({last_tg_tok or args.tg} tokens)")
    print(f"  Pico VRAM       : {peak_vram_max} MiB")
    print(f"  Pico RAM (proc) : {peak_ram_max} GiB")
    print(f"  Salvo em        : {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
