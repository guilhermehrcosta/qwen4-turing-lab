# qwen4-turing-lab

> **Experimento aberto:** rodar um modelo de **~56B parâmetros totais (`Qwen4-35B-A3B` + `20.5B Engram`)** em hardware modesto (**GPU de 6 GB VRAM + RAM + NVMe**), medir tudo de forma reproduzível e testar na prática se uma **engine customizada em C/CUDA** realmente bate o `llama.cpp` — e **por quê**.

---

## Por que este projeto existe?

Recentemente viralizou a ideia de escrever uma **engine de inferência sob medida** (1 modelo × 1 chip) em vez de depender só de runtimes genéricos — como o experimento que rodou `Qwen4-35B-A3B` num celular de 12 GB usando a NPU Hexagon v81 e streaming da tabela Engram direto do flash UFS.

Em vez de ficar só no hype, este repositório transforma isso num **laboratório aberto, simples e reproduzível para qualquer dev**:

1. **Diagnóstico automático (`make doctor`):** lê sua GPU, VRAM, CPU, RAM e NVMe/SSD e te diz *na hora* o que cabe, qual quantização usar, qual `tok/s` teórico esperar e onde está seu gargalo.
2. **Fase 1 — Baseline otimizado (`ik_llama.cpp` / `llama.cpp`) com Guardrails (`make run`):** usa o `ik_llama.cpp` (fork focado em offload híbrido MoE) com um launcher seguro que inspeciona o binário e calcula automaticamente as flags para evitar CUDA OOM, impedir que o Engram de 11.5 GB tente subir para a VRAM e bloquear armadilhas conhecidas (como `-rtr` com CUDA híbrido).
3. **Fase 2 — Engine custom C/CUDA (`engine/`):** constrói uma engine dedicada ao `Qwen4-35B-A3B` focada em GPUs de 6 GB (especialmente **Turing SM 7.5 / GTX 1660 Super**, sem Tensor Cores) e compara **lado a lado** contra a Fase 1.
4. **Guia de replicação:** mostra como adaptar a metodologia para **o seu hardware** e **o modelo que você quiser**.

---

## Como o Qwen4-35B-A3B consegue rodar em hardware enxuto?

Em linguagem simples para devs, ele combina **3 truques de arquitetura** que mudam a matemática de memória:

| Bloco | Tamanho | O que faz na prática | Onde fica melhor no seu PC |
| :--- | :---: | :--- | :--- |
| **Backbone MoE (256 experts)** | ~35B totais (**~3B ativos/token**) | A cada token, só ativa **8 experts + 1 shared**. Menos leitura de memória = muito mais rápido que um 35B denso. | Atenção + camadas quentes na **VRAM**; experts restantes na **RAM**. |
| **Gated DeltaNet + QSA** | 3:1 a cada 4 camadas | 75% das camadas usam atenção linear/recorrente com **estado fixo** (sem KV cache explodindo em contextos longos). | **VRAM** (leve e rápido). |
| **Tabela Engram (N-grams)** | ~20.5B (**~11.5 GB em IQ4_NL**) | É uma tabela de *lookup* de bigramas/trigramas — lê só ~16 linhas por token (poucos KB), não faz multiplicação gigante de matrizes. | **NVMe SSD** via `mmap` / `pread` (quase zero impacto de RAM/VRAM!). |

Quer ir mais fundo e entender **por que uma engine customizada pode ser mais rápida**? Leia [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Início rápido

```bash
# 1. Diagnóstico do seu hardware + estimativa de viabilidade e tok/s (não baixa nada)
make doctor

# 2. Compila ik_llama.cpp (auto-detecta sua GPU CUDA + aplica patch Turing SM 7.5) e cria .venv
make setup

# 3. Baixa Qwen4-35B-A3B + Engram em models/ (padrão: UD-IQ4_XS; ou QUANT=UD-IQ2_XXS)
make download

# 4. Conversa no terminal com telemetria ao vivo (ou use `make web` / `make full`)
make cli
# Quer 128k de contexto?
make full CTX=131072
```

> **Privacidade:** `make doctor` só lê informações locais para imprimir no seu terminal. Ele **não** envia dados para fora e **não** grava caminhos pessoais ou identificadores sensíveis no repositório.

---

## Comandos principais (`Makefile`)

| Comando | O que faz |
| :--- | :--- |
| `make doctor` | Inspeciona GPU, VRAM livre, Compute Capability, CPU (AVX2/AVX-512), RAM, NVMe e disco; estima viabilidade e `tok/s`. |
| `make estimate` | Matriz de quantizações (`UD-IQ4_XS`, `UD-IQ3_XXS`, `UD-IQ2_XXS`, `IQ1`) com espaço em disco, RAM/VRAM, velocidade e qualidade. |
| `make setup` *(ou `make install`)* | Clona `ik_llama.cpp`, aplica o patch SM 7.5 se necessário, compila detectando sua GPU automaticamente e cria `.venv`. |
| `make download` | Baixa os shards do `Qwen4-35B-A3B` + Engram em `models/` (`QUANT=UD-IQ4_XS` padrão, ou `QUANT=UD-IQ2_XXS`). |
| `make dry` | Simula as flags seguras pro seu hardware e **explica cada flag** (`CTX=65536` ou `CTX=131072`). |
| `make cli` *(ou `make chat`)* | Abre **Chat TUI no terminal** com telemetria ao vivo (`tok/s`, `Ctx`, `VRAM`, `RAM`, `LLM mmap`) — sobe o servidor sozinho se precisar. |
| `make web` | Sobe o servidor seguro (cgroup v2 + `choom` + `-dple -dexp`) e abre a interface Web no navegador. |
| `make full` | Sobe o servidor + abre a **interface Web no navegador** + abre o **Chat TUI no terminal** ao mesmo tempo. |
| `make server` | Sobe apenas a API local OpenAI-compatible (`127.0.0.1:8080`) em foreground. |
| `make bench` | Executa benchmark reproduzível protegido (`prefill`, `decode`, VRAM e RAM) e salva JSON sanitizado em `results/`. |
| `make quality` | Roda a bateria de 8 prompts (`eval/prompts.json`) para checar código, raciocínio, JSON e factualidade (Engram). |
| `make compare` | Gera tabela comparativa lado a lado entre resultados em `results/`. |
| `make privacy-check` | Garante que nenhum path pessoal ou segredo está nos arquivos rastreados antes do `git push`. |

---

## Resultados Reais da Fase 1 (`ik_llama.cpp` SM 7.5 + Guardrails)

Medido em uma máquina consumer de entrada/intermediária (**GTX 1660 SUPER 6 GB VRAM com monitor ativo + Ryzen 5 5600X + 32 GB DDR4 + NVMe**), rodando **`Qwen4-35B-A3B-UD-IQ4_XS` (~56B totais com Engram `IQ4_NL` de 10.7 GiB em NVMe)**:

| Config (`ik_llama.cpp` + `-dple -dexp`) | Contexto | Prefill | Decode | Pico VRAM | Pico RAM (proc) | Qualidade (`eval/prompts.json`) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **`--n-cpu-moe 40` (Recomendado)** | **4k** | **121.27 tok/s** | **31.41 tok/s** | **2.93 GB** *(~3.0 GB livres)* | **11.24 GiB** | — |
| **`--n-cpu-moe 36`** | **4k** | 111.66 tok/s | 31.60 tok/s *(pico 33.1)* | 4.55 GB *(~1.3 GB livres)* | 10.37 GiB | — |
| **`--n-cpu-moe 40` (`llama-server`)** | **32k** (`F16`) | — | **23.97 tok/s** *(ponta-a-ponta)* | **3.54 GB** *(~2.1 GB livres)* | **< 12 GiB** | **8/8 (100%)** |
| **`--n-cpu-moe 40` (`llama-server`)** | **64k** (`Q8_0`) | — | **~31 tok/s** | **3.67 GB** *(~1.94 GB livres)* | **< 12 GiB** | — |
| **`--n-cpu-moe 40` (`llama-server`)** | **128k** (`Q8_0`) | **186.50 tok/s** *(4.2k ctx)* | **31.88 tok/s** *(curto)* / **29.96 tok/s** *(4.2k ctx)* | **4.56 GB** *(~1.06 GB livres)* | **< 12 GiB** | — |

### Lições reais já resolvidas automaticamente neste repo
1. **Patch Turing SM 7.5 (`patches/ik_llama_sm75_bf16.patch`):** corrige erro de compilação do `ik_llama.cpp` com `__bfloat1622float2` em GPUs pré-Ampere (GTX 16xx / RTX 20xx).
2. **Proteção anti-OOM real (`-dple -dexp` + cgroup v2 `MemoryMax` + `choom -n +900`):** o `llama-bench` padrão não suporta `-dple` e tenta puxar 30 GB de uma vez pra RAM; nossos scripts usam `-dple -dexp` (Engram no NVMe) + teto físico de RAM via `systemd-run --user --scope` mantendo **6 GiB livres** e **zero swap**.
3. **32k de contexto em 6 GB VRAM:** graças às 30/40 camadas Gated DeltaNet de estado fixo, `32768` tokens ocuparam apenas **808.88 MiB** de KV cache (sobrando >2 GB de VRAM livres pro monitor).
4. **Template Jinja (`--jinja`):** habilitado por padrão no `make run` para suportar corretamente o modo `<think>` / `--reasoning off` do Qwen4.

---

## Status do Laboratório

- [x] **Estrutura open-source & ferramentas de diagnóstico** (`make doctor`, `make estimate`, `make run-dry`, suite de qualidade e comparador)
- [x] **Fase 1 — Baseline real no `ik_llama.cpp` (SM 7.5)** (**31.4 tok/s** decode em 4-bit, **32k ctx** em 3.54 GB VRAM, **8/8 qualidade**)
- [ ] **Fase 2 — Engine custom C/CUDA (SM 7.5)** (Gated DeltaNet em shared memory + cache LRU dinâmico de experts nos ~2 GB livres de VRAM + Engram streaming direto do NVMe)
- [ ] **Veredito técnico** (comparação honesta de `tok/s`, latência e qualidade entre Fase 1 e Fase 2)

---

## Quer replicar para o SEU hardware ou outro modelo?

Veja o passo a passo completo em [docs/REPLICATE_GUIDE.md](docs/REPLICATE_GUIDE.md), cobrindo:
- GPUs de 4 GB, 6 GB, 8 GB, 12 GB, 16 GB e 24 GB+ VRAM
- Máquinas só com CPU + RAM alta / Apple Silicon
- Como adaptar a mesma metodologia para outros modelos MoE ou híbridos (Qwen, DeepSeek, Mixtral, etc.)
- Limitações físicas reais (onde otimização de software **não** faz milagre).

---

## Estrutura do repositório

```text
qwen4-turing-lab/
├── Makefile                 # Atalhos simples para diagnóstico, benchmark e avaliação
├── docs/
│   ├── ARCHITECTURE.md      # Arquitetura Qwen4 + por que engine customizada ganha performance
│   └── REPLICATE_GUIDE.md   # Guia para adaptar a qualquer hardware/modelo
├── scripts/
│   ├── doctor.py            # Diagnóstico de hardware + estimativa de viabilidade e tok/s
│   ├── run_safe.py          # Launcher seguro (ik_llama.cpp / llama.cpp) com guardrails de VRAM/RAM
│   ├── chat_tui.py          # Chat TUI puro de terminal com telemetria ao vivo
│   ├── bench_baseline.py    # Benchmark reproduzível protegido (cgroup + -dple -dexp)
│   ├── quality_eval.py      # Avaliação prática de qualidade (prompts curados)
│   └── compare_runs.py      # Comparador de resultados (Baseline vs Custom)
├── patches/
│   └── ik_llama_sm75_bf16.patch  # Fix de compilação Turing SM 7.5 no ik_llama.cpp
├── eval/
│   └── prompts.json         # Suite leve de sanidade e qualidade
├── engine/
│   └── README.md            # Especificação e roadmap da Fase 2 (C/CUDA custom)
├── models/                  # Pesos .gguf (ignorado pelo Git)
└── results/                 # Saídas locais de benchmark (ignorado pelo Git)
```

---

## Licença

MIT — use, adapte, faça fork e compartilhe seus benchmarks!
