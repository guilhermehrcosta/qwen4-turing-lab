# qwen4-turing-lab

**Run a 56B-parameter MoE model (`Qwen4-35B-A3B` + `20.5B Engram`) at up to 41.8 tok/s (and up to 256K context) on a 6 GB GTX 1660 SUPER + 32 GB RAM + NVMe — with auto-budgeted ClassLRU VRAM expert caching, kernel-level OOM protection, Turing SM 7.5 patches, and a zero-dependency terminal TUI.**

---

## Quick Start

```bash
git clone https://github.com/luisfelrib/qwen4-turing-lab.git
cd qwen4-turing-lab
make setup   # wizard: hardware check, quant/context picker, SM 7.5 build, model download (~30 GB)
make chat    # terminal chat — starts and stops the local server for you
```

![make chat answering a question at 128K context on a GTX 1660 SUPER](docs/assets/make-chat-128k.gif)

*Real `make chat` session at 128K context on the 6 GB GTX 1660 SUPER (warm page cache; model-load wait trimmed, token streaming is real time).*

The same commands work on **Linux (NVIDIA/CUDA or CPU-only)** and **macOS (Apple Silicon/Metal)** — the scripts detect the platform and pick the right engine and flags.

Prerequisites — Ubuntu/Debian: `sudo apt install -y cmake ninja-build nvidia-cuda-toolkit libcurl4-openssl-dev`; macOS: `xcode-select --install && brew install cmake`. Prefer a browser? `make web` opens the built-in Web UI, `make full` runs both.

**Lighter models (no 30 GB download):** if Qwen4-35B is too heavy for your machine (e.g. a 16 GB Mac or a small GPU), run any smaller GGUF from Hugging Face with the same launcher. A Qwen3.5 9B in `Q4_K_M` is a ~5.7 GB download:

```bash
make download REPO=unsloth/Qwen3.5-9B-GGUF FILE=Qwen3.5-9B-Q4_K_M.gguf
make cli MODEL=models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf CTX=16384
```

Need disk space? `make list-models` shows what is downloaded, and `make clean-models NAME=UD-IQ4_XS` frees the ~30 GB Qwen4 quant (asks for confirmation first). See [Running other GGUF models](#running-other-gguf-models-eg-a-9b-that-fits-a-16-gb-mac) for how the generic mode works.

---

## Latest Updates

- **KV `IQ4_NL` + QSA Indexer `Q8_0` (`-ictk q8_0`)** — 128K + ClassLRU (**37.9–39.3 tok/s**), **256K in 6 GB VRAM (31.5 tok/s)**, 6/6 pass at 66.1K tokens (`make big-ctx` / `make quality-long`) · [docs/KV_CACHE_EXPLORATION.md](docs/KV_CACHE_EXPLORATION.md)
- **Phase 2 Roofline & ClassLRU MoE Cache** — SM 7.5 roofline (`make roofline`) + `classlru` (`cpu-share 0.92`) unlocking **41.8 tok/s (+79.9%)** · [docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)

---

## Why This Project Exists

Inspired by bare-metal edge experiments running `Qwen4-35B-A3B` on phones (e.g., streaming the 11.5 GB Engram table directly from flash storage), this repository is an **open, reproducible engineering lab** for modest desktop hardware:

1. **Zero guesswork (`make setup`):** An interactive step-by-step TUI wizard diagnoses your GPU (live free VRAM with display headroom), CPU ISA, RAM, and NVMe/SSD, lets you pick quantization, context length, and RAM headroom, compiles `ik_llama.cpp` with our **Turing SM 7.5 patch**, and downloads the right GGUF shards.
2. **Real safety guardrails:** Prevents CUDA OOM (display freeze) and Linux OOM killer crashes (tmux/session death) using `-dple -dexp`, `-ot per_layer_token_embd=CPU`, `choom -n +900`, and **rootless cgroup v2 `MemoryMax` + `MemorySwapMax=0`**.
3. **Honest measurements (`make bench` + `make quality`):** Always pairs throughput (`tok/s`) with deterministic quality checks (`eval/prompts.json`) — fast gibberish does not count.
4. **Phase 2 Verdict ([docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)):** Before writing a custom C/CUDA engine from scratch, we wrote a bare-metal SM 7.5 roofline PoC (`make roofline`), discovered why custom C/CUDA is *not* worth it on x86+NVIDIA (unlike ARM/mobile NPUs!), and unlocked **+79.9% decode speedup (`23.2 → 41.8 tok/s`)** via PCIe-balanced ClassLRU VRAM expert caching!

---

## Memory & Execution Architecture (How 56B Fits in 6 GB VRAM)

`Qwen4-35B-A3B` splits cleanly across three memory tiers according to each component's access pattern:

```mermaid
flowchart LR
    subgraph NVMe["NVMe SSD (Cold / Sparse Lookup)"]
        E["20.5B Engram Table<br/>(10.7 GiB IQ4_NL)<br/>~16 rows/token via -dple<br/>0 GiB pinned in RAM"]
    end

    subgraph RAM["System RAM — 32 GB DDR4 (cgroup v2 capped, Swap=0)"]
        M["MoE Routed Experts<br/>(40/40 layers via --n-cpu-moe 40)<br/>~17.9 GiB discardable mmap + ~2.1 GiB anon<br/>Only Top-8 experts active/token (~3B)"]
    end

    subgraph GPU["GTX 1660 SUPER — 6 GB GDDR6 (336 GB/s, SM 7.5)"]
        A["30× Gated DeltaNet (O(1) fixed state)<br/>10× QSA Sparse Attention + Shared Experts<br/>KV Cache (F16 @ 32K or Q8_0 @ 64K–128K)<br/>~3.5–4.6 GB used | 1.0–2.1 GB free for Display"]
    end

    E -->|"sparse pread/mmap (~KB/tok)"| A
    M <-->|"Top-8 active experts (AVX2/FMA)"| A
```

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  TIER 1 — GTX 1660 SUPER (6 GB VRAM @ 336 GB/s)                            │
│  ├─ 30× Gated DeltaNet layers  -> fixed-size recurrent state (no KV bloat) │
│  ├─ 10× QSA sparse attention   -> compact KV cache (809 MiB @ 32K F16;     │
│  │                                947 MiB @ 64K Q8_0; 1827 MiB @ 128K Q8_0)│
│  ├─ Routers, norms, shared exp -> always GPU-resident                      │
│  └─ Display headroom           -> 1.0 to 2.1 GB kept FREE for monitor/UI   │
├────────────────────────────────────────────────────────────────────────────┤
│  TIER 2 — System RAM (32 GB DDR4, protected by cgroup v2 MemoryMax)        │
│  ├─ 256 MoE routed experts     -> loaded lazily via mmap (-dexp)           │
│  ├─ Top-8 active per token     -> ~1.6 GB read/token -> ~31 tok/s decode   │
│  └─ OS Safety Guardrail        -> 6 GB guaranteed free, Swap=0, choom +900 │
├────────────────────────────────────────────────────────────────────────────┤
│  TIER 3 — NVMe SSD                                                         │
│  └─ 20.5B Engram N-gram table  -> 10.7 GiB stays on disk (-dple), streamed │
│                                   on demand (~16 rows/token = few KB)      │
└────────────────────────────────────────────────────────────────────────────┘
```

Deep dive into the math and why a custom engine can push this further: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Want to adapt this setup to your own GPU (4 GB–24 GB+), Apple Silicon, or CPU-only rig? See [docs/REPLICATE_GUIDE.md](docs/REPLICATE_GUIDE.md).

---

## Real Benchmarks (`ik_llama.cpp` SM 7.5 + Roofline ClassLRU Discovery)

Measured on a consumer desktop (**NVIDIA GTX 1660 SUPER 6 GB VRAM driving a desktop display + AMD Ryzen 5 5600X + 32 GB DDR4 + NVMe**), running **`unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS` + `Engram IQ4_NL`)**:

### A. Context Scaling vs. Display Headroom (`--n-cpu-moe 40`, `-dple -dexp -fa on`)

| Context | KV Cache | Prefill | Decode | Peak VRAM | Free VRAM (Display) | Quality (`eval/prompts.json`) |
| :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **32K** | F16 | — | 23.97 tok/s *(e2e)* | 3.54 GB | **~2.07 GB** | **8/8 (100%)** |
| **64K** | `Q8_0` | — | ~31 tok/s | 3.67 GB | **~1.94 GB** | — |
| **128K** | `Q8_0` | **186.50 tok/s** *(4.2K prompt)* | **31.88 tok/s** *(short)* / **29.96 tok/s** *(4.2K)* | 4.56 GB | **~1.00 GB** *(with browser open)* | — |
| 192K | `Q8_0` | — | — | 5.40 GB | 0.22 GB *(tight)* | — |

### B. ClassLRU VRAM Expert Cache Breakthrough (Fair Warm 512-Token Run)

Using spare GDDR6 VRAM (`336 GB/s`) as a dynamic ClassLRU cache for hot MoE experts across all 40 layers — paired with **`--moe-cache-cpu-share 0.92`** so misses stay on DDR4 (`24.4 GB/s`) instead of choking PCIe 3.0 (`~12 GB/s`):

| Configuration (512 tokens, warm) | VRAM Hit-Rate | Prefill | **Decode** | **Speedup** | PCIe Uploads |
| :--- | :---: | ---: | ---: | :---: | ---: |
| `nocache` (`--moe-cache-mib 0`) | `0.0%` | `65.97 tok/s` | `23.24 tok/s` | baseline | `0 GB` |
| `classlru 2048 MiB`, `cpu-share 0.00` *(naive)* | `70.48%` | `91.66 tok/s` | `29.15 tok/s` | +25.4% | `82.2 GB` *(PCIe bottleneck)* |
| **`classlru 1536 MiB`, `cpu-share 0.92`** | **`62.30%`** | **`92.50 tok/s`** | **`39.41 tok/s`** | **+69.6%** | `9.9 GB` |
| **`classlru 2048 MiB`, `cpu-share 0.92`** | **`69.02%`** | **`92.17 tok/s`** | **`41.81 tok/s`** | **+79.9%** | `8.9 GB` |

> **Auto-enabled in `make cli` / `make web` / `make full`:** [scripts/run_safe.py](scripts/run_safe.py) automatically calculates spare VRAM after your chosen context + display headroom and enables `--moe-cache-mib <auto> --moe-cache-policy classlru --moe-cache-cpu-share 0.92`.

### The 6 GB VRAM Budget: Speed + Thinking vs. Long Context

On a 6 GB GPU driving a desktop monitor (`~5.4 GB` usable free VRAM), the math is dead simple:

```text
~5.40 GB free VRAM
 ├─ ~2.85 GB  Fixed model core (30× DeltaNet + 10× QSA + shared experts + compute)
 ├─ ~1.00 GB  Display & browser headroom (never freeze your desktop)
 └─ ~1.55 GB  YOUR FLEXIBLE BUDGET — spend it on speed OR context:
      ├─ Turbo + Thinking (16K–32K):  puts ~0.7–1.5 GB into ClassLRU -> ~36–42 tok/s
      │                               (fast enough to keep <think> mode ON comfortably!)
      └─ Long Context (64K–128K Q8):  puts ~0.9–1.8 GB into KV cache -> ~30–35 tok/s
                                      (paste huge files/logs, switch modes anytime via /config)
```

### Why We Didn't Build a Custom C/CUDA Engine From Scratch (Phase 2 Verdict)

Our bare-metal SM 7.5 roofline (`make roofline`, full report in [docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)) measured our DDR4 ceiling at **`24.4 GB/s`** (`21.9 ms/tok` for `510 MiB` of active experts). `ik_llama.cpp` already achieves **~96% of DDR4 bandwidth** without caching, and **~72% of the absolute silicon ceiling (`41.8 tok/s` vs `~55–60 tok/s`)** once ClassLRU + `cpu-share 0.92` is enabled — making a 15k-line standalone C/CUDA rewrite poor ROI on **x86 + NVIDIA**.

**Crucial caveat for ARM / Mobile NPUs (e.g., Qualcomm Hexagon v81):** On mobile NPUs, `llama.cpp` cannot target the NPU and vendor SDKs add heavy overhead without DeltaNet/UFS-Engram fusion — leaving a **5×–10× gap** where bare-metal custom C *is* the decisive breakthrough.

### Real-World Engineering Lessons Baked Into This Repo

1. **Turing SM 7.5 build fix ([patches/ik_llama_sm75_bf16.patch](patches/ik_llama_sm75_bf16.patch)):** Guards `__bfloat1622float2` (Ampere+ only) in `mm-f8-lt.cuh` and `ggml-cuda.cu` so `ik_llama.cpp` compiles cleanly on GTX 16xx / RTX 20xx GPUs with CUDA 12.
2. **Kernel-enforced OOM protection:** Standard `llama-bench` lacks `-dple`, causing a 30 GB RAM spike on 32 GB machines. Our scripts use `-dple -dexp` + rootless `systemd-run --user --scope -p MemoryMax=... -p MemorySwapMax=0` + `choom -n +900`, guaranteeing free RAM for your desktop/tmux.
3. **PCIe-aware ClassLRU VRAM caching:** Automatically turns unused VRAM (in 16K/32K/64K modes) into a high-hit-rate GDDR6 expert cache with `cpu-share 0.92`, while turning off cleanly in 128K mode to protect display headroom.
4. **Automatic port conflict avoidance:** Detects if `8080` is occupied by another dev service (Docker, Node, Spring, etc.) and automatically falls back to the next free port (`8081`, `8082`, ...).

---

## TUI Preview

### 1. Interactive Step-by-Step Setup Wizard (`make setup`)

```text
╭─ qwen4-turing-lab — Setup Wizard ──────────────────────────────────────────────────╮
│ ✓ 1.Hardware ─ ✓ 2.Quant ─ ● 3.Contexto ─ ○ 4.RAM ─ ○ 5.Instalar                   │
╰────────────────────────────────────────────────────────────────────────────────────╯
╭─ Passo 3 — Contexto padrao (usado em make cli / web / full) ───────────────────────╮
│ 30/40 camadas sao Gated DeltaNet (estado fixo); >= 64k ativa KV Q8_0 automatico.   │
│                                                                                    │
│   ○ 32k  (F16)  | ~1.7GB livres | maxima folga pro monitor/jogos                   │
│   ○ 64k  (Q8_0) | ~1.6GB livres | sweet spot diario (~2 GB livres) [Rec.]          │
│ ▸ ● 128k (Q8_0) | ~0.7GB livres | contexto gigante (~1 GB livre) [Atual]           │
│                                                                                    │
│ ↑/↓ navegar   1-3 atalho   Enter confirmar   Esc cancelar                          │
╰────────────────────────────────────────────────────────────────────────────────────╯
```

### 2. Terminal Chat TUI with Live Telemetry & Tabbed `/config` (`make cli`)

```text
qwen4-turing-lab — Terminal Chat TUI
Modelo: Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf  |  Endpoint: http://127.0.0.1:8080
/config  /think on|off  /stats  /clear  /quit
──────────────────────────────────────────────────────────────────────────────────────────
Decode: 31.5 tok/s  |  Prefill: 186.5 tok/s  |  Ctx: 109/131,072 (0.1%)  |  Think: OFF
VRAM: 4.56/6.0GB (1.06GB free)  |  RAM: 5.3/31.2GB (25.9GB free)  |  LLM: 2.1GB + 17.9GB mmap
──────────────────────────────────────────────────────────────────────────────────────────

> /config
╭─ Configuracao (←/→ ou Tab entre abas) ─────────────────────────────────────╮
│ [● Contexto]    Folga RAM     Thinking     Porta                           │
│ ────────────────────────────────────────────────────────────────────────   │
│ 30/40 camadas sao DeltaNet (estado fixo); >= 64k usa KV Q8_0 automatico.   │
│                                                                            │
│   ○ 32k  (F16)  | ~1.7GB livres | maxima folga pro monitor/jogos           │
│   ○ 64k  (Q8_0) | ~1.6GB livres | sweet spot diario (~2 GB livres) [Rec.]  │
│ ▸ ● 128k (Q8_0) | ~0.7GB livres | contexto gigante (~1 GB livre) [Atual]   │
│                                                                            │
│ ←/→/Tab trocar aba   ↑/↓ opcao   Enter salvar & aplicar   Esc cancelar     │
╰────────────────────────────────────────────────────────────────────────────╯
```

---

## macOS (Apple Silicon) Support

On a Mac, `make setup` builds **mainline `llama.cpp` with Metal** (`third_party/llama.cpp`) instead of `ik_llama.cpp` — Qwen4 support landed in mainline, and the Turing SM 7.5 patch / ClassLRU cache are CUDA-only. Everything else (`make doctor`, `make dry`, `make cli`, `make web`, `make full`, `make bench`, `make quality`) works unchanged.

What changes under the hood ([scripts/platform_utils.py](scripts/platform_utils.py)):

| Topic | Linux (CUDA) | macOS (Apple Silicon) |
| :--- | :--- | :--- |
| Engine | `ik_llama.cpp` + SM 7.5 patch | mainline `llama.cpp`, Metal on by default |
| Engram on SSD | `-dple -dexp -ot per_layer_token_embd=CPU` | `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` (Unsloth Qwen4 guide) |
| GPU memory budget | free VRAM via `nvidia-smi` | Metal working set (~2/3 of unified RAM, or `iogpu.wired_limit_mb`) |
| Expert split | `--n-cpu-moe` from VRAM tiers | `--n-cpu-moe` computed from working set − core − KV cache |
| ClassLRU VRAM cache | auto (`--moe-cache-mib`) | disabled (CUDA-only) |
| KV cache Q8_0 | ≥ 64K on ≤ 8 GB GPUs | ≥ 32K on ≤ 24 GB working set |
| OOM protection | cgroup v2 `MemoryMax` + `choom` | not available on macOS → explicit warnings instead |
| Telemetry | `nvidia-smi`, `/proc` | `sysctl`, `vm_stat`, `ps` (unified memory) |

**Realistic expectations by Mac memory** (`make doctor` prints a per-machine estimate):

| Unified memory | Quant | Notes |
| :--- | :--- | :--- |
| **16 GB** | `UD-IQ2_XXS` | Tight: backbone (~13.8 GB) exceeds usable RAM, so some experts are paged from the SSD every token. Expect single-digit to low-teens tok/s, visible quality loss on code/JSON, and high memory pressure — close heavy apps and keep context at 8K. **Measured on an M1 16 GB with `UD-IQ4_XS` (19.1 GB backbone): ~3.3–4.0 tok/s decode, ~4–5 tok/s prefill** — it runs, but IQ4 is too big for daily use here. |
| **24 GB** | `UD-IQ3_XXS` | Usable; 16K context. |
| **32 GB+** | `UD-IQ4_XS` / `UD-Q4_K_XL` | Comfortable; 32K context with Q8_0 KV cache. |

### Running other GGUF models (e.g. a 9B that fits a 16 GB Mac)

Any GGUF works with the same launcher. When the file name doesn't contain `qwen4`, the scripts switch to a **generic mode**: no Engram/MoE flags (`-ot per_layer_token_embd=CPU`, `-dple`, `--load-mode/--lazy-mode`, `--n-cpu-moe`, ClassLRU), memory budget from the real file size, and `-ngl 99` when it fits.

```bash
make download REPO=unsloth/Qwen3.5-9B-GGUF FILE=Qwen3.5-9B-Q4_K_M.gguf
make cli MODEL=models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf CTX=16384
```

`make dry MODEL=...` shows whether the model fits entirely on the GPU; for models that don't, pass `--ngl` to `scripts/run_safe.py` or pick a smaller quant.

> Tip: on 16–24 GB Macs you can let the GPU use more of the unified memory with `sudo sysctl iogpu.wired_limit_mb=<MB>` (resets on reboot). `make doctor` picks the new limit up automatically. Leave at least ~4 GB for macOS.

---

## Make Commands Reference

| Command | Description |
| :--- | :--- |
| `make setup` *(alias `make install`)* | Interactive TUI wizard: checks hardware & `apt`/`brew` deps, picks quant/context/RAM headroom, compiles `ik_llama.cpp` (+ SM 7.5 patch) on Linux or `llama.cpp` with Metal on macOS, and downloads GGUF shards. |
| `make config` | Quick interactive config switcher (quant, context, RAM headroom) without rebuilding. |
| `make cli` *(alias `make chat`)* | Pure-stdlib terminal chat TUI with live `tok/s`, context `%`, VRAM, RAM, `LLM mmap`, and live `/config` tabbed panel. |
| `make big-ctx` / `make fast-ctx` | One-command chat shortcuts: **256K** in VRAM (`iq4_nl + -ictk q8_0`, ~31.5 tok/s) or **32K** with max ClassLRU (~40–41 tok/s). |
| `make web` | Starts the guardrail-protected server (auto-avoiding busy ports) and opens the Web UI. |
| `make full` | Launches both the browser Web UI and the terminal TUI against the same local server. |
| `make server` | Runs only the OpenAI-compatible local API (`127.0.0.1:8080`) in the foreground. |
| `make download` | Downloads the configured Qwen4 quant, or any GGUF with `REPO=<org/repo> FILE=<file.gguf>`. |
| `make list-models` | Lists the models downloaded in `models/` and their disk usage. |
| `make clean-models` | Deletes every model in `models/`, or just one with `NAME=<folder>`. Asks `[s/N]` first (`YES=1` skips). |
| `make doctor` / `make estimate` | Non-interactive hardware diagnostics and quantization feasibility table. |
| `make dry` | Prints the exact safe command and explains every flag without launching anything. |
| `make bench` | Runs the cgroup-protected reproducible benchmark (`prefill`, `decode`, VRAM, RAM). |
| `make quality` / `make quality-long` | Runs the 8-prompt fast suite (`eval/prompts.json`) or the 6-probe long-context degradation suite (`LONG_TOKENS=16384\|65536`). |
| `make roofline` | Compiles and runs the SM 7.5 CUDA/DDR4/NVMe roofline micro-benchmark ([engine/poc/roofline_bench.cu](engine/poc/roofline_bench.cu)). Linux + NVIDIA only. |
| `make compare` | Prints a Markdown comparison table across benchmark JSON runs in `results/`. |
| `make privacy-check` | Scans all tracked files for accidental local user paths or secrets before pushing. |

---

## Repository Structure

```text
qwen4-turing-lab/
├── Makefile                        # Single-word entrypoints (setup, cli, web, full, bench, quality)
├── patches/
│   └── ik_llama_sm75_bf16.patch    # Turing SM 7.5 BF16 intrinsic compatibility patch
├── scripts/
│   ├── platform_utils.py           # Linux/macOS helpers (sysctl, vm_stat, Metal working set, /proc, browser)
│   ├── setup_wizard.py             # Horizontal stepper panel wizard + arrow-key/tabbed selectors
│   ├── doctor.py                   # Live VRAM/RAM/CPU/NVMe diagnostics & tok/s estimator
│   ├── run_safe.py                 # Safe launcher (cgroup v2, choom, -dple/-dexp, port auto-fallback)
│   ├── chat_tui.py                 # Zero-dependency streaming terminal TUI + live telemetry + /config
│   ├── bench_baseline.py           # Reproducible protected benchmark runner
│   ├── quality_eval.py             # Deterministic 8-prompt quality evaluator
│   └── compare_runs.py             # Markdown benchmark comparison generator
├── eval/
│   └── prompts.json                # Curated reasoning, JSON, TypeScript, debug, and Engram tests
├── docs/
│   ├── ARCHITECTURE.md             # Qwen4 MoE + DeltaNet + Engram deep dive & memory hierarchy
│   ├── KV_CACHE_EXPLORATION.md     # KV IQ4_NL + QSA indexer Q8_0: 128K+ClassLRU (~39 tok/s) & 256K in 6 GB VRAM
│   ├── PHASE2_VERDICT.md           # Bare-metal roofline report: why ClassLRU wins on x86 vs custom C on ARM NPUs
│   └── REPLICATE_GUIDE.md          # Adapting to 4 GB–24 GB+ GPUs, Apple Silicon, or other models
├── engine/
│   ├── README.md                   # Phase 2 PoC summary & roofline instructions
│   └── poc/roofline_bench.cu       # Reproducible CUDA SM 7.5 + DDR4 + NVMe roofline benchmark
├── models/                         # GGUF weights (git-ignored)
└── results/                        # Local profiles & benchmark JSONs (git-ignored)
```

---

## Roadmap

- [x] **Phase 0:** Diagnostics, feasibility estimator, privacy checks, and zero-dependency terminal TUI
- [x] **Phase 1:** Reproducible `ik_llama.cpp` baseline on GTX 1660 SUPER 6 GB (**31.4 tok/s** decode, **128K context**, **8/8 quality**, Turing SM 7.5 patch + kernel OOM guardrails)
- [x] **Phase 2:** Bare-metal SM 7.5 roofline PoC (`make roofline`), empirical verdict on custom C/CUDA vs. ARM NPUs ([docs/PHASE2_VERDICT.md](docs/PHASE2_VERDICT.md)), and auto-budgeted **ClassLRU VRAM Expert Cache (`cpu-share 0.92`)** unlocking **41.81 tok/s (+79.9%)**
- [x] **Phase 3 (KV & QSA Indexer):** Auto `iq4_nl` KV + `-ictk q8_0` indexer ([docs/KV_CACHE_EXPLORATION.md](docs/KV_CACHE_EXPLORATION.md)) — cuts 128K KV from **1827 → 997 MiB**, re-enabling ClassLRU at 128K (**37.9–39.3 tok/s**), unlocking **256K in 6 GB VRAM (31.5 tok/s)**, validated **6/6 (100%)** at **66.1K tokens** (`make quality-long`)
- [x] **Cross-platform & Generic GGUFs:** macOS Apple Silicon support (mainline `llama.cpp` + Metal, unified-memory budgeting, SSD Engram via `--load-mode mmap --lazy-mode on`), generic GGUF launcher (`make download REPO=... FILE=...`), and `make list-models` / `make clean-models`
- [ ] **Future Experiments:** Async NVMe Engram prefetch (`io_uring`) & speculative drafting (`DFlash2` / MTP head) evaluation on Turing SM 7.5

---

## License

MIT — fork it, run `make doctor` + `make bench`, and share your hardware numbers!
