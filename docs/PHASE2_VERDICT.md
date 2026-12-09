# Phase 2 Verdict: Why We Didn't Build a Custom C/CUDA Engine From Scratch (and When You Should)

Before writing thousands of lines of custom C/CUDA code for Phase 2, we measured the **physical hardware roofline** of our target machine (**GTX 1660 SUPER 6 GB SM 7.5 + Ryzen 5 5600X + 32 GB DDR4 + NVMe**) directly against the real tensor layout of `Qwen4-35B-A3B-UD-IQ4_XS`.

You can reproduce this exact measurement on your own machine with:

```bash
make roofline
```

---

## 1. Exact Model Anatomy (Extracted from the GGUF Shards)

| Component | Exact Shape / Precision | Size | Active per Token |
| :--- | :--- | ---: | ---: |
| **1 MoE Expert (`gate + up + down`)** | `3 × (2048 × 512)` in `IQ4_XS` (`4.25 bpw`) | `1.59 MiB` | — |
| **Active Routed Experts** | `40 layers × top-8` = `320 experts/token` | `16.25 GiB` total | **`510.0 MiB/tok`** |
| **Gated DeltaNet State** | `30 layers × 32 heads × (128 × 128)` FP16 | `30 MiB` (`32 KB/head`) | Fits inside 1 SM's 64 KB SRAM |
| **Engram Table (`per_layer_token_embd`)** | `128 × 160,003,584` in `IQ4_NL` (`72 B/row`) | `10.73 GiB` on NVMe | **`1.15 KB/tok`** (`16 rows`) |

---

## 2. Bare-Metal Roofline Measurements (`engine/poc/roofline_bench.cu`)

Compiled with `nvcc -arch=sm_75 -O3 -Xcompiler "-O3 -march=native -fopenmp"`:

| Hardware Component (per token) | Measured Time | Measured Bandwidth / Notes |
| :--- | ---: | :--- |
| **[1] CPU DDR4 pure read (`510 MiB`, 6 threads)** | **`21.92 ms`** | **`24.4 GB/s`** *(physical RAM ceiling!)* |
| **[2] GPU SM 7.5 `IQ4_XS` GEMV (`320 experts` on GDDR6)** | **`4.73 ms`** | **`113.0 GB/s`** *(4.6× faster than DDR4 even in a v1 kernel)* |
| **[3] GPU SM 7.5 fused Gated DeltaNet (`30 layers`)** | **`0.76 ms`** | `0.03 ms/layer` *(already negligible)* |
| **[4] Real NVMe Engram (`16 random pread()` on 10.73 GiB)** | **`2.71 ms`** | Hideable with async prefetch |
| **[5] 80× PCIe 3.0 GPU↔CPU syncs (`8 KB/layer`)** | **`0.44 ms`** | Negligible |

### Theoretical Ceiling vs. Baseline (`ik_llama.cpp` without MoE cache)
* Adding the fixed costs (`21.92 ms` DDR4 read + `0.76 ms` DeltaNet + `2.71 ms` Engram + `0.44 ms` PCIe + `~1.5 ms` QSA/routers/shared) yields a **0%-cache physical ceiling of `~30.6 ms/tok` (`~32.7 tok/s`)**.
* Our `ik_llama.cpp` baseline (`--n-cpu-moe 40`, no MoE cache) already hit **`31.41 tok/s` (`31.84 ms`)** on short warm runs — **~96% of the DDR4 physical ceiling**!
* **Conclusion #1:** Writing a bare-metal C/CUDA engine from scratch while keeping routed experts on DDR4 **cannot beat `ik_llama.cpp`** — the bottleneck is silicon RAM bandwidth (`24.4 GB/s`), not framework overhead.

---

## 3. The Breakthrough: Dynamic VRAM Expert Caching + PCIe 3.0 Balance

The roofline revealed the **only** physical lever left on a 6 GB GPU: using the **spare 1–2 GB of GDDR6 VRAM (336 GB/s)** as a **dynamic LRU/ClassLRU cache of hot experts** across all 40 layers, instead of statically pinning 4 full layers (`--n-cpu-moe 36`, which only gained `+0.6%`).

It turned out **`ik_llama.cpp` already ships a dynamic VRAM MoE cache** (`--moe-cache-mib`, `--moe-cache-policy classlru`, `--moe-cache-cpu-share`) — disabled by default (`0`).

When we benchmarked it on a **fair warm 512-token generation** (`Qwen4-35B-A3B-UD-IQ4_XS`):

| Configuration (512 tokens, warm) | VRAM Cache Hit-Rate | Prefill | **Decode** | **Speedup** | PCIe 3.0 Uploads |
| :--- | :---: | ---: | ---: | :---: | ---: |
| `nocache` (`--moe-cache-mib 0`) | `0.0%` | `65.97 tok/s` | **`23.24 tok/s`** | baseline | `0 GB` |
| `classlru 2048 MiB`, `cpu-share 0.00` *(naive default)* | `70.48%` | `91.66 tok/s` | `29.15 tok/s` | +25.4% | `82.2 GB` *(chokes PCIe 3.0!)* |
| **`classlru 1536 MiB`, `cpu-share 0.92`** | **`62.30%`** | **`92.50 tok/s`** | **`39.41 tok/s`** | **+69.6%** | `9.9 GB` |
| **`classlru 2048 MiB`, `cpu-share 0.92`** | **`69.02%`** | **`92.17 tok/s`** | **`41.81 tok/s`** | **+79.9%** | `8.9 GB` |

### Why `--moe-cache-cpu-share 0.92` Unlocked +80% Speed
* **The trap:** PCIe 3.0 x16 (~12 GB/s) is **2× slower than DDR4 (24.4 GB/s)**. With `cpu-share 0.0`, every cache miss uploads the expert over PCIe (`82.2 GB` over 512 tokens!), throttling the GPU.
* **The fix:** Setting `--moe-cache-cpu-share 0.92` executes **92% of cache misses directly on DDR4** while using only 8% of misses (`8.9 GB` — **9.2× less PCIe traffic**) to promote hot experts into the **ClassLRU GDDR6 cache**.
* **Result:** **69% of expert calls hit 336 GB/s GDDR6** and decode jumps to **`41.81 tok/s`** — **~72% of the absolute silicon ceiling (`~55–60 tok/s`)**, with zero quality loss, full Jinja/thinking support, Web UI, and TUI.

### Verdict for x86 + NVIDIA Desktops
Writing and maintaining a 15,000-line single-model C/CUDA engine from scratch to chase the remaining `~10–15 tok/s` (mainly hiding `2.7 ms` of NVMe Engram reads and avoiding CUDA Graph disablement during dynamic cache hits) is **not worth the maintenance cost** when tuning `ik_llama.cpp` already delivers **`41.81 tok/s` (+80%)** out of the box.

Instead, `qwen4-turing-lab` now **auto-budgets `--moe-cache-mib` + `classlru` + `cpu-share 0.92`** inside [scripts/run_safe.py](../scripts/run_safe.py) using whatever free VRAM remains after your chosen context window and display headroom!

---

## 4. Important Caveat: When Bare-Metal Custom C *IS* Game-Changing (ARM / Mobile NPUs)

Why did Paolo Rosson's bare-metal C engine on a **Galaxy Z Fold 8 (Qualcomm Hexagon v81 NPU)** achieve a massive breakthrough where we concluded a custom engine isn't worth it on an x86 + NVIDIA PC?

| Dimension | x86 Desktop + NVIDIA GPU (this lab) | Mobile SoC / ARM NPU (Hexagon v81, Apple ANE, etc.) |
| :--- | :--- | :--- |
| **Mature open-source kernels?** | Yes — `ik_llama.cpp` already hits ~96% of DDR4 bandwidth + has CUDA SM 7.5 `dp4a` and ClassLRU VRAM caching. | **No** — `llama.cpp` does not run on Hexagon NPUs (falls back to slower ARM CPU/OpenCL). |
| **Vendor SDK overhead** | CUDA Driver/Runtime overhead is tiny (`< 0.5 ms/tok`). | Generic NPU SDKs (e.g. QNN) add heavy graph/memory overhead and lack custom ops like Gated DeltaNet or direct UFS Engram streaming. |
| **On-chip SRAM fusion** | L2/Shared memory helps (`0.76 ms` DeltaNet), but GDDR6 is already 336 GB/s. | Fusing an entire MoE layer inside **8 MB of on-chip NPU TCM/SRAM** avoids 5×–10× slower LPDDR5X round-trips. |
| **Gap to silicon ceiling** | **Small (~25–30% left)** after `ClassLRU + cpu-share 0.92`. | **Massive (5×–10×)** — custom bare-metal C is the *only* way to reach usable speeds. |

**Bottom line:** Always measure the hardware roofline first. On **mobile NPUs / exotic accelerators**, custom bare-metal engines are transformative; on **consumer x86 + NVIDIA GPUs**, understanding the memory hierarchy (DDR4 vs PCIe 3.0 vs GDDR6 + NVMe) and configuring dynamic ClassLRU caching captures almost all of the hardware's real speed in minutes.
