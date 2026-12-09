#!/usr/bin/env python3
"""
qwen4-turing-lab — Quality & Sanity Evaluation Suite

Roda prompts determinísticos (temperature=0) contra qualquer endpoint OpenAI-compatible
(como `llama-server` ou a futura engine custom) para medir degradacao de qualidade
entre quantizacoes ou engines — velocidade sem fidelidade nao conta!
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


def call_chat_api(api_url: str, prompt: str, max_tokens: int, model: str, no_think: bool = True) -> Tuple[str, float, Optional[int]]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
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
        resp_ctx = opener.open(req, timeout=180)
    else:
        resp_ctx = urllib.request.urlopen(req, timeout=180)
    with resp_ctx as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    # Remove eventuais tags <think>...</think> se o template nao suportar enable_thinking=False
    content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL).strip()
    completion_tokens = body.get("usage", {}).get("completion_tokens")
    return content, dt, completion_tokens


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
    parser = argparse.ArgumentParser(description="Avalia qualidade e coerencia do modelo local")
    parser.add_argument("--api-url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--suite", default="eval/prompts.json")
    parser.add_argument("--label", default="quality-baseline")
    args = parser.parse_args()

    suite_path = Path(args.suite)
    if not suite_path.exists():
        print(f"[ERRO] Suite nao encontrada: {suite_path}")
        return 1

    cases: List[Dict[str, Any]] = json.loads(suite_path.read_text(encoding="utf-8"))
    results = []
    passed = 0
    total_tokens = 0
    total_time = 0.0

    print(f"[INFO] Rodando {len(cases)} testes de qualidade em {args.api_url}...\n")
    for case in cases:
        cid = case["id"]
        category = case["category"]
        try:
            resp, dt, n_tok = call_chat_api(
                args.api_url,
                case["prompt"],
                case.get("max_tokens", 256),
                args.model,
            )
        except urllib.error.HTTPError as exc:
            body_err = exc.read().decode("utf-8", errors="replace")[:500]
            print(f"[ERRO] HTTP {exc.code} em {args.api_url}: {body_err}")
            return 1
        except urllib.error.URLError as exc:
            print(f"[ERRO] Nao foi possivel conectar em {args.api_url}: {exc.reason}")
            print("Suba primeiro o servidor local (ex: make run).")
            return 1

        ok, reason = evaluate_response(case, resp)
        if ok:
            passed += 1
        if n_tok:
            total_tokens += n_tok
            total_time += dt

        tok_s = round(n_tok / dt, 1) if (n_tok and dt > 0) else None
        status_str = "PASS" if ok else "FAIL"
        print(f"  [{status_str}] {cid:<20} ({category:<14}) | {dt:>5.1f}s | {tok_s or '-'} tok/s | {reason}")
        results.append(
            {
                "id": cid,
                "category": category,
                "passed": ok,
                "reason": reason,
                "latency_s": round(dt, 2),
                "completion_tokens": n_tok,
                "tok_s": tok_s,
            }
        )

    score_pct = round((passed / len(cases)) * 100.0, 1) if cases else 0.0
    avg_tps = round(total_tokens / total_time, 2) if total_time > 0 else None

    report = {
        "label": args.label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "score_passed": passed,
        "score_total": len(cases),
        "score_pct": score_pct,
        "avg_decode_tok_s": avg_tps,
        "cases": results,
    }

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.label}.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n--- RESUMO QUALIDADE ---")
    print(f"  Pontuacao   : {passed}/{len(cases)} ({score_pct}%)")
    print(f"  Media tok/s : {avg_tps or 'N/A'}")
    print(f"  Salvo em    : {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
