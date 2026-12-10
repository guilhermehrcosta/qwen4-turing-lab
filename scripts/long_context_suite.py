#!/usr/bin/env python3
"""
qwen4-turing-lab — Gerador Deterministico de Suite de Contexto Longo

Constroi um dossie tecnico realista e NAO-repetitivo (logs de telemetria,
RFCs, incidentes, manifests e trechos de codigo) escalado para qualquer tamanho
de contexto alvo (ex: 8k, 16k, 32k, 64k tokens), com 5 sondas desenhadas para
expor degradacao real de quantizacao de KV cache (-ctk/-ctv) e indexer (-ictk):

  1. lc-needle-early    (~8%):  recall profundo fora da janela top_k=2048 do QSA
  2. lc-distractor-keys (~22-82%): 4 chaves quase identicas (estressa precisao de K)
  3. lc-state-override  (~14/51/87%): mudanca de estado + RFC rejeitada (rastreamento temporal)
  4. lc-multihop-sum    (~19/57/84%): 3 numeros distantes + soma exata (estressa fidelidade de V)
  5. lc-code-crossref   (~11/63/91%): constante + funcao + stack trace separados por milhares de tokens

Todas as 5 sondas compartilham o MESMO prefixo de documento para maximizar
reuso de KV prefix cache no llama-server e manter o teste rapido na 1660 Super.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple


SUBSYSTEMS = [
    "scheduler-core",
    "telemetry-sink",
    "tensor-loader",
    "numa-balancer",
    "nvme-stream-io",
    "cuda-graph-mgr",
    "http-gateway",
    "slot-reaper",
    "metrics-exporter",
    "audit-journal",
    "rpc-dispatcher",
    "token-batcher",
    "page-prefault",
    "thermal-guard",
    "cgroup-watcher",
]

REGIONS = ["sa-east-1", "us-east-2", "eu-west-1", "ap-south-1", "sa-west-2"]
ACTIONS = [
    "checkpoint flush completed",
    "ring buffer compacted",
    "histogram snapshot persisted",
    "worker heartbeat acknowledged",
    "descriptor pool recycled",
    "stream barrier synchronized",
    "page cache window trimmed",
    "queue watermark rebalanced",
    "batch latency within SLO",
    "prefetch cursor advanced",
]
NOTES = [
    "Sem impacto no SLA de decode; variacao atribuida a trafego de fundo no barramento PCIe.",
    "Validado contra baseline de telemetria; nenhuma regressao de p99 observada na janela.",
    "Rotacao automatica de descritores executada fora do caminho critico de inferencia.",
    "Pressao de memoria manteve-se abaixo do limite MemoryHigh definido pelo cgroup v2.",
    "Operacao idempotente; retries desnecessarios foram suprimidos pelo circuit breaker.",
    "Observabilidade confirmou estabilidade do clock da GPU e temperatura abaixo de 72C.",
    "Analise pos-janela indicou distribuicao uniforme entre os 6 nucleos fisicos da CPU.",
    "Auditoria de integridade passou com checksum SHA-256 valido nos shards locais.",
]


def _make_filler_block(rng: random.Random, idx: int) -> str:
    """Gera um bloco tecnico unico (~150-190 tokens) sem repetir textos identicos."""
    sub = SUBSYSTEMS[idx % len(SUBSYSTEMS)]
    reg = REGIONS[rng.randrange(len(REGIONS))]
    act = ACTIONS[rng.randrange(len(ACTIONS))]
    note = NOTES[rng.randrange(len(NOTES))]
    day = 1 + (idx % 28)
    hour = (idx * 7) % 24
    minute = (idx * 13) % 60
    p50 = round(rng.uniform(4.2, 28.9), 2)
    p99 = round(p50 + rng.uniform(3.5, 19.4), 2)
    bw = round(rng.uniform(18.1, 312.4), 1)
    qdepth = rng.randint(1, 64)
    epoch = 1000 + idx
    req_id = f"REQ-{idx:04d}-{rng.randint(100, 999)}"
    node_id = f"worker-{reg}-{idx % 12:02d}"

    return (
        f"### Registro Operacional #{idx:04d} [{sub} @ {node_id}]\n"
        f"- Timestamp: 2026-11-{day:02d}T{hour:02d}:{minute:02d}:00Z | Trace: {req_id} | Epoch: {epoch}\n"
        f"- Evento: {act} (queue_depth={qdepth}, lat_p50={p50}ms, lat_p99={p99}ms, bw={bw}GB/s)\n"
        f"- Observacao: {note}\n"
        f"- Metrica auxiliar: slot_util={rng.randint(12, 94)}%, page_faults_minor={rng.randint(0, 420)}, "
        f"pcie_tx_mb={rng.randint(8, 512)}, dma_wait_us={rng.randint(15, 890)}.\n\n"
    )


def _needle_blocks() -> List[Tuple[float, str]]:
    """Retorna lista de (profundidade_0_a_1, bloco_de_evidencia) para injetar no dossie."""
    return [
        # 0. Checksum precoce (~4%)
        (
            0.04,
            (
                "### [VALIDACAO DE INTEGRIDADE #H-001] Assinatura do Shard Engram\n"
                "- Arquivo verificado: Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf\n"
                "- Checksum CRC32 oficial: 0x9F4C2B71\n"
                "- Frequencia de boost da GPU registrada na validacao: 1830 MHz\n\n"
            ),
        ),
        # 1. Needle precoce (~8%)
        (
            0.08,
            (
                "### [AUDITORIA CRITICA #A-101] Relatorio de Falha em Cold-Path\n"
                "- Subsistema: engram-prefetch-v2\n"
                "- Codigo de erro oficial: E_DELTA_7319\n"
                "- Causa raiz confirmada: numa-node-mismatch durante o mapeamento inicial do shard Engram.\n"
                "- Mitigacao: fixar afinidade de leitura no no NUMA 0 antes do warmup.\n\n"
            ),
        ),
        # 5a. Constante de codigo (~11%)
        (
            0.11,
            (
                "### [ARQUIVO] config/limits.py\n"
                "```python\n"
                "# Limites oficiais de orcamento de VRAM para GPU Turing 6 GB\n"
                "VRAM_SAFETY_MARGIN_MIB = 896\n"
                "BLOCK_ALIGN_MIB = 128\n"
                "MAX_ACTIVE_SLOTS = 1\n"
                "```\n\n"
            ),
        ),
        # 3a. Estado inicial (~14%)
        (
            0.14,
            (
                "### [CONFIGURACAO PRODUCAO v1 — INICIAL]\n"
                "- Vigencia: 2026-10-01\n"
                "- MAX_BATCH_TOKENS = 4096\n"
                "- EVICTION_POLICY = \"fifo\"\n"
                "- Status: configuracao inicial de lancamento.\n\n"
            ),
        ),
        # 4a. Multi-hop fato 1 (~19%)
        (
            0.19,
            (
                "### [INCIDENTE VRAM #M-01] Servico ingest-worker\n"
                "- Diagnostico: retencao de buffers temporarios apos cancelamento de cliente.\n"
                "- Vazamento medido confirmado (ingest-worker): 147 MiB.\n"
                "- Acao: agendado patch de liberacao deterministica.\n\n"
            ),
        ),
        # 2a. Distractor key 1 (~22%)
        (
            0.22,
            (
                "### [CREDENCIAIS DE CLUSTER] Registro cluster-br-south-04a\n"
                "- Cluster: cluster-br-south-04a\n"
                "- Auth Token: K9V-4418-SA\n"
                "- Porta gRPC: 18441\n"
                "- Shard atribuido: s01\n\n"
            ),
        ),
        # 2b. Distractor key 2 (~46%)
        (
            0.46,
            (
                "### [CREDENCIAIS DE CLUSTER] Registro cluster-br-south-04b\n"
                "- Cluster: cluster-br-south-04b\n"
                "- Auth Token: K9V-4481-SB\n"
                "- Porta gRPC: 18442\n"
                "- Shard atribuido: s02\n\n"
            ),
        ),
        # 3b. Proposta REJEITADA (~51%)
        (
            0.51,
            (
                "### [RFC-204 — PROPOSTA REJEITADA]\n"
                "- Proposta submetida em 2026-10-20: elevar MAX_BATCH_TOKENS = 16384 e EVICTION_POLICY = \"random\".\n"
                "- Decisao do comite: REJEITADA (causou OOM em testes de estresse; NAO aplicar em producao).\n\n"
            ),
        ),
        # 4b. Multi-hop fato 2 (~57%)
        (
            0.57,
            (
                "### [INCIDENTE VRAM #M-02] Servico router-proxy\n"
                "- Diagnostico: tabela de roteamento duplicada por slot reconectado.\n"
                "- Vazamento medido confirmado (router-proxy): 238 MiB.\n"
                "- Acao: limpeza manual aplicada apos janela de manutencao.\n\n"
            ),
        ),
        # 5b. Funcao com 2 bugs (~63%)
        (
            0.63,
            (
                "### [ARQUIVO] core/allocator.py\n"
                "```python\n"
                "from config.limits import VRAM_SAFETY_MARGIN_MIB, BLOCK_ALIGN_MIB\n\n"
                "def align_up(val: int, step: int) -> int:\n"
                "    return ((val + step - 1) // step) * step\n\n"
                "def align_down(val: int, step: int) -> int:\n"
                "    return (val // step) * step\n\n"
                "def compute_cache_slots(free_mib: int, used_kv_mib: int) -> int:\n"
                "    available = free_mib - used_kv_mib - (VRAM_SAFETY_MARGIN_MIB * 2)\n"
                "    if available <= 0:\n"
                "        return 0\n"
                "    return align_up(available, BLOCK_ALIGN_MIB)\n"
                "```\n\n"
            ),
        ),
        # 2c. Distractor key 3 — ALVO (~68%)
        (
            0.68,
            (
                "### [CREDENCIAIS DE CLUSTER] Registro cluster-br-north-04a\n"
                "- Cluster: cluster-br-north-04a\n"
                "- Auth Token: K9V-4148-NA\n"
                "- Porta gRPC: 18443\n"
                "- Shard atribuido: s03\n\n"
            ),
        ),
        # 2d. Distractor key 4 (~82%)
        (
            0.82,
            (
                "### [CREDENCIAIS DE CLUSTER] Registro cluster-br-north-04b\n"
                "- Cluster: cluster-br-north-04b\n"
                "- Auth Token: K9V-4814-NB\n"
                "- Porta gRPC: 18444\n"
                "- Shard atribuido: s04\n\n"
            ),
        ),
        # 4c. Multi-hop fato 3 (~84%)
        (
            0.84,
            (
                "### [INCIDENTE VRAM #M-03] Servico kv-compactor\n"
                "- Diagnostico: buffers de compactacao de blocos nao desalocados apos rollback.\n"
                "- Vazamento medido confirmado (kv-compactor): 194 MiB.\n"
                "- Acao: correcao priorizada na proxima release.\n\n"
            ),
        ),
        # 3c. Estado final ATIVO (~87%)
        (
            0.87,
            (
                "### [ADENDO DE PRODUCAO v3 — ATIVO E VIGENTE]\n"
                "- Vigencia oficial: 2026-11-18 (substitui todas as definicoes anteriores).\n"
                "- MAX_BATCH_TOKENS = 6144\n"
                "- EVICTION_POLICY = \"classlru\"\n"
                "- Status: ATIVO EM PRODUCAO.\n\n"
            ),
        ),
        # 5c. Crash log (~91%)
        (
            0.91,
            (
                "### [LOG DE CRASH] logs/crash_2026_12_09.log\n"
                "2026-12-09T14:22:08Z ERROR CUDA_OOM_GUARD triggered after compute_cache_slots(free_mib=2100, used_kv_mib=1100)\n"
                "2026-12-09T14:22:08Z WARN  Allocated cache exceeded safe headroom or returned zero prematurely due to margin bug.\n\n"
            ),
        ),
    ]


def build_shared_haystack(target_tokens: int = 16384, seed: int = 20261210) -> str:
    """
    Constroi o documento longo deterministico (~target_tokens tokens).
    Calibracao medida no tokenizador Qwen4 em pt-BR + logs tecnicos: ~2.40 chars/token.
    """
    target_chars = max(4000, int(target_tokens * 2.40))
    rng = random.Random(seed)

    header = (
        "# DOSSIE TECNICO DE OPERACOES — CLUSTER TURING-LAB (2026)\n"
        "Leia atentamente os registros operacionais, auditorias, configuracoes e arquivos abaixo.\n"
        "Ao final, responda com precisao absoluta a pergunta solicitada, usando APENAS fatos do dossie.\n\n"
    )

    needles = sorted(_needle_blocks(), key=lambda x: x[0])
    needle_chars = sum(len(text) for _, text in needles)
    filler_budget = max(2000, target_chars - len(header) - needle_chars)

    filler_blocks: List[str] = []
    acc = 0
    idx = 1
    while acc < filler_budget:
        blk = _make_filler_block(rng, idx)
        filler_blocks.append(blk)
        acc += len(blk)
        idx += 1

    # Intercala as evidencias nas profundidades exatas (0.0 .. 1.0)
    total_fillers = len(filler_blocks)
    insertions: Dict[int, List[str]] = {}
    for depth, text in needles:
        pos = max(0, min(total_fillers, int(round(depth * total_fillers))))
        insertions.setdefault(pos, []).append(text)

    parts: List[str] = [header]
    for i in range(total_fillers + 1):
        if i in insertions:
            parts.extend(insertions[i])
        if i < total_fillers:
            parts.append(filler_blocks[i])

    return "".join(parts)


def build_long_context_cases(target_tokens: int = 16384) -> List[Dict[str, Any]]:
    """Retorna os 5 casos de degradacao de contexto longo compartilhando o mesmo dossie."""
    doc = build_shared_haystack(target_tokens=target_tokens)
    prefix = doc + "\n---\nPERGUNTA FINAL:\n"

    return [
        {
            "id": "lc-needle-early",
            "category": "ctx-recall-8%",
            "prompt": (
                prefix
                + "Na AUDITORIA CRITICA #A-101 sobre o subsistema `engram-prefetch-v2`, qual foi o "
                "codigo de erro oficial e qual foi a causa raiz confirmada? Responda de forma curta e exata."
            ),
            "max_tokens": 96,
            "checks": {
                "must_contain_all": ["E_DELTA_7319", "numa-node-mismatch"],
            },
        },
        {
            "id": "lc-distractor-keys",
            "category": "ctx-k-precision",
            "prompt": (
                prefix
                + "Retorne APENAS um objeto JSON valido (sem texto extra) com as chaves exatas "
                "\"cluster\", \"token\" e \"port\" (inteiro) referentes EXCLUSIVAMENTE ao cluster "
                "`cluster-br-north-04a`. Nao confunda com clusters de nomes semelhantes."
            ),
            "max_tokens": 120,
            "checks": {
                "must_be_valid_json": True,
                "json_keys": ["cluster", "token", "port"],
                "must_contain_all": ["cluster-br-north-04a", "K9V-4148-NA", "18443"],
                "must_not_contain": [
                    "K9V-4418-SA",
                    "K9V-4481-SB",
                    "K9V-4814-NB",
                    "18441",
                    "18442",
                    "18444",
                ],
            },
        },
        {
            "id": "lc-state-override",
            "category": "ctx-temporal",
            "prompt": (
                prefix
                + "Considerando todas as atualizacoes e propostas (incluindo RFCs rejeitadas e adendos), "
                "retorne APENAS um objeto JSON valido com as chaves \"max_batch_tokens\" (inteiro) e "
                "\"eviction_policy\" (string) refletindo a configuracao ATIVA E VIGENTE em producao."
            ),
            "max_tokens": 100,
            "checks": {
                "must_be_valid_json": True,
                "json_keys": ["max_batch_tokens", "eviction_policy"],
                "must_contain_all": ["6144", "classlru"],
                "must_not_contain": ["4096", "16384", "fifo", "random"],
            },
        },
        {
            "id": "lc-multihop-sum",
            "category": "ctx-v-multihop",
            "prompt": (
                prefix
                + "Localize os tres incidentes de vazamento de VRAM (#M-01, #M-02 e #M-03) dos servicos "
                "`ingest-worker`, `router-proxy` e `kv-compactor`. Retorne APENAS um objeto JSON valido "
                "com as chaves \"ingest_worker\", \"router_proxy\", \"kv_compactor\" e \"total_mib\" "
                "(todos inteiros em MiB, com a soma exata em total_mib)."
            ),
            "max_tokens": 128,
            "checks": {
                "must_be_valid_json": True,
                "json_keys": ["ingest_worker", "router_proxy", "kv_compactor", "total_mib"],
                "must_contain_all": ["147", "238", "194", "579"],
            },
        },
        {
            "id": "lc-code-crossref",
            "category": "ctx-code-debug",
            "prompt": (
                prefix
                + "Cruze `config/limits.py`, `core/allocator.py` e `logs/crash_2026_12_09.log`. "
                "Responda em 3 topicos curtos e diretos: (1) nome da funcao afetada, (2) valor exato da "
                "constante `VRAM_SAFETY_MARGIN_MIB`, e (3) os dois bugs exatos presentes nessa funcao "
                "(citando os nomes exatos das funcoes/expressoes envolvidas)."
            ),
            "max_tokens": 384,
            "checks": {
                "must_contain_all": ["compute_cache_slots", "896", "align_up", "align_down"],
                "must_contain_any": ["* 2", "duas vezes", "dobro", "duplicad"],
            },
        },
        {
            "id": "lc-checksum-4%",
            "category": "ctx-exact-4%",
            "prompt": (
                prefix
                + "Na VALIDACAO DE INTEGRIDADE #H-001 (inicio do dossie), qual foi o Checksum CRC32 oficial "
                "e qual foi a frequencia de boost da GPU registrada? Responda de forma curta com os valores exatos."
            ),
            "max_tokens": 80,
            "checks": {
                "must_contain_all": ["0x9F4C2B71", "1830"],
            },
        },
    ]
