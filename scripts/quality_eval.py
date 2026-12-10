#!/usr/bin/env python3
"""
qwen4-turing-lab — Quality & Long-Context Degradation Evaluation Suite

Roda prompts deterministicos (temperature=0) contra qualquer endpoint OpenAI-compatible
(como `llama-server`) para medir degradacao de qualidade entre quantizacoes de modelo,
quantizacoes de KV cache (-ctk/-ctv) e indexer (-ictk).

Modos disponiveis:
  --mode short : 8 prompts rapidos de sanidade (eval/prompts.json)
  --mode long  : 5 sondas de contexto longo (~16k-64k+ tokens) desenhadas para
                 estressar recall profundo, precisao de K (distratores quase identicos),
                 rastreamento temporal, multi-hop numerico (V) e debug cross-file
  --mode all   : executa short + long na mesma rodada
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from long_context_suite import build_long_context_cases  # noqa: E402


def call_chat_api(
    api_url: str,
    prompt: str,
    max_tokens: int,
    model: str,
    no_think: bool = True,
    timeout_s: int = 600,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "cache_prompt": True,
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    # Ignora HTTP_PROXY do ambiente quando fala com localhost/127.0.0.1
    if "127.0.0.1" in api_url or "localhost" in api_url:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        resp_ctx = opener.open(req, timeout=timeout_s)
    else:
        resp_ctx = urllib.request.urlopen(req, timeout=timeout_s)
    with resp_ctx as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    # Remove eventuais tags <think>...</think> se o template nao suportar enable_thinking=False
    content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()

    usage = body.get("usage", {}) or {}
    timings = body.get("timings", {}) or {}

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    cached_tokens = timings.get("cache_n")
    prefill_tps = timings.get("prompt_per_second")
    decode_tps = timings.get("predicted_per_second")

    return {
        "content": content,
        "latency_s": dt,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "prefill_tok_s": round(float(prefill_tps), 2) if prefill_tps is not None else None,
        "decode_tok_s": round(float(decode_tps), 2) if decode_tps is not None else None,
    }


def evaluate_response(case: Dict[str, Any], response: str) -> Tuple[bool, str]:
    checks = case.get("checks", {})
    text = response.strip()

    if checks.get("must_be_valid_json"):
        # Permite bloco markdown ```json ... ``` ou JSON puro
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            return False, f"JSON invalido: {exc}"
        for req_key in checks.get("json_keys", []):
            if not isinstance(parsed, dict) or req_key not in parsed:
                return False, f"Chave JSON ausente: '{req_key}'"

    for expected in checks.get("must_contain_all", []):
        if expected.lower() not in text.lower():
            return False, f"Faltou termo esperado: '{expected}'"

    any_list = checks.get("must_contain_any", [])
    if any_list and not any(item.lower() in text.lower() for item in any_list):
        return False, f"Nao conteve nenhuma das opcoes esperadas: {any_list}"

    for forbidden in checks.get("must_not_contain", []):
        if forbidden.lower() in text.lower():
            return False, f"Conteve termo proibido: '{forbidden}'"

    max_words = checks.get("max_words")
    if max_words and len(text.split()) > max_words:
        return False, f"Excedeu limite de {max_words} palavras ({len(text.split())})"

    return True, "OK"


def main() -> int:
    parser = argparse.ArgumentParser(description="Avalia qualidade e degradacao de contexto longo do modelo local")
    parser.add_argument("--api-url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--suite", default="eval/prompts.json")
    parser.add_argument("--mode", choices=["short", "long", "all"], default="short")
    parser.add_argument(
        "--long-tokens",
        type=int,
        default=16384,
        help="Tamanho alvo (~tokens) do dossie de contexto longo (padrao: 16384)",
    )
    parser.add_argument("--timeout", type=int, default=600, help="Timeout HTTP por prompt em segundos")
    parser.add_argument("--label", default="quality-baseline")
    args = parser.parse_args()

    cases: List[Dict[str, Any]] = []
    if args.mode in ("short", "all"):
        suite_path = Path(args.suite)
        if not suite_path.exists():
            print(f"[ERRO] Suite nao encontrada: {suite_path}")
            return 1
        cases.extend(json.loads(suite_path.read_text(encoding="utf-8")))

    if args.mode in ("long", "all"):
        cases.extend(build_long_context_cases(target_tokens=args.long_tokens))

    results = []
    passed = 0
    total_tokens = 0
    total_time = 0.0
    decode_rates: List[float] = []
    prefill_rates: List[float] = []

    mode_desc = f"mode={args.mode}" + (f", long_tokens~{args.long_tokens}" if args.mode != "short" else "")
    print(f"[INFO] Rodando {len(cases)} testes de qualidade ({mode_desc}) em {args.api_url}...\n")
    for case in cases:
        cid = case["id"]
        category = case["category"]
        try:
            call_res = call_chat_api(
                args.api_url,
                case["prompt"],
                case.get("max_tokens", 256),
                args.model,
                timeout_s=args.timeout,
            )
        except urllib.error.HTTPError as exc:
            body_err = exc.read().decode("utf-8", errors="replace")[:500]
            print(f"[ERRO] HTTP {exc.code} em {args.api_url}: {body_err}")
            return 1
        except urllib.error.URLError as exc:
            print(f"[ERRO] Nao foi possivel conectar em {args.api_url}: {exc.reason}")
            print("Suba primeiro o servidor local (ex: make server).")
            return 1

        resp = call_res["content"]
        dt = call_res["latency_s"]
        n_tok = call_res["completion_tokens"]
        p_tok = call_res["prompt_tokens"]
        cached = call_res["cached_tokens"]
        pp_tps = call_res["prefill_tok_s"]
        tg_tps = call_res["decode_tok_s"]

        ok, reason = evaluate_response(case, resp)
        if ok:
            passed += 1
        if n_tok:
            total_tokens += n_tok
            total_time += dt
        if tg_tps is not None:
            decode_rates.append(tg_tps)
        if pp_tps is not None:
            prefill_rates.append(pp_tps)

        eff_tps = tg_tps if tg_tps is not None else (round(n_tok / dt, 1) if (n_tok and dt > 0) else None)
        status_str = "PASS" if ok else "FAIL"
        ctx_info = f"p={p_tok}" if p_tok is not None else ""
        if cached:
            ctx_info += f"(cache={cached})"
        pp_info = f"pp={pp_tps:.0f}" if pp_tps is not None else ""
        tg_info = f"tg={eff_tps:.1f}" if eff_tps is not None else "tg=-"
        print(
            f"  [{status_str}] {cid:<20} ({category:<15}) | {ctx_info:<18} | {dt:>5.1f}s | "
            f"{pp_info:<8} {tg_info:<9} | {reason}"
        )
        if not ok:
            snippet = resp.replace("\n", " ")[:220]
            print(f"         ↳ resposta: {snippet}")

        results.append(
            {
                "id": cid,
                "category": category,
                "passed": ok,
                "reason": reason,
                "prompt_tokens": p_tok,
                "cached_tokens": cached,
                "latency_s": round(dt, 2),
                "completion_tokens": n_tok,
                "prefill_tok_s": pp_tps,
                "decode_tok_s": eff_tps,
                "response_snippet": resp[:300] if not ok else None,
            }
        )

    score_pct = round((passed / len(cases)) * 100.0, 1) if cases else 0.0
    avg_decode = (
        round(sum(decode_rates) / len(decode_rates), 2)
        if decode_rates
        else (round(total_tokens / total_time, 2) if total_time > 0 else None)
    )
    avg_prefill = round(sum(prefill_rates) / len(prefill_rates), 2) if prefill_rates else None

    report = {
        "label": args.label,
        "mode": args.mode,
        "long_tokens_target": args.long_tokens if args.mode != "short" else None,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "score_passed": passed,
        "score_total": len(cases),
        "score_pct": score_pct,
        "avg_prefill_tok_s": avg_prefill,
        "avg_decode_tok_s": avg_decode,
        "cases": results,
    }

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.label}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n--- RESUMO QUALIDADE ---")
    print(f"  Modo        : {mode_desc}")
    print(f"  Pontuacao   : {passed}/{len(cases)} ({score_pct}%)")
    if avg_prefill is not None:
        print(f"  Prefill med : {avg_prefill} tok/s")
    print(f"  Decode med  : {avg_decode or 'N/A'} tok/s")
    print(f"  Salvo em    : {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
