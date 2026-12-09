#!/usr/bin/env python3
"""
qwen4-turing-lab — Benchmark Comparator

Compara 2 ou mais arquivos JSON gerados por `bench_baseline.py` (ou engine custom)
em `results/` e imprime uma tabela Markdown pronta para documentacao.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def fmt_delta(base: Optional[float], cur: Optional[float], higher_is_better: bool = True) -> str:
    if base is None or cur is None or base == 0:
        return "-"
    pct = ((cur - base) / base) * 100.0
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}%"


def load_runs(paths: List[Path]) -> List[Dict[str, Any]]:
    runs = []
    for p in paths:
        if not p.exists():
            print(f"[AVISO] Arquivo nao encontrado: {p}")
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if "metrics" in data:
            runs.append(data)
    return runs


def main() -> int:
    if len(sys.argv) >= 2:
        paths = [Path(arg) for arg in sys.argv[1:]]
    else:
        paths = sorted(Path("results").glob("*.json"))

    runs = load_runs(paths)
    if not runs:
        print("Nenhum JSON de benchmark encontrado em results/.")
        print("Rode primeiro: make bench-baseline MODEL=models/<seu-modelo>.gguf")
        return 0

    base = runs[0]["metrics"]
    print("| Execucao | Engine | Modelo | Prefill (tok/s) | Decode (tok/s) | Delta Decode | Pico VRAM (MiB) |")
    print("| :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
    for idx, run in enumerate(runs):
        m = run["metrics"]
        delta = "baseline" if idx == 0 else fmt_delta(base.get("decode_tok_s"), m.get("decode_tok_s"))
        print(
            f"| {run.get('label', '-')} "
            f"| {run.get('engine', '-')} "
            f"| {run.get('model_file', '-')} "
            f"| {m.get('prefill_tok_s', '-')} "
            f"| {m.get('decode_tok_s', '-')} "
            f"| {delta} "
            f"| {m.get('peak_vram_mib', '-')} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
