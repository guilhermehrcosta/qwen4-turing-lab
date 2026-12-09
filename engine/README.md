# Phase 2 — Hardware Roofline PoC & Final Verdict (`engine/`)

Before building a full single-model C/CUDA engine from scratch, we wrote a bare-metal SM 7.5 roofline PoC ([poc/roofline_bench.cu](poc/roofline_bench.cu)) using the exact tensor dimensions of `Qwen4-35B-A3B-UD-IQ4_XS` (`510 MiB` active experts/token, `30×` fused Gated DeltaNet in 32 KB/head shared memory, real 16-row NVMe `pread()` on the `10.73 GiB` Engram shard).

### Key Findings (Full Report: [docs/PHASE2_VERDICT.md](../docs/PHASE2_VERDICT.md))

1. **Why a full custom C/CUDA engine wasn't needed on x86 + NVIDIA:**
   * Our DDR4 ceiling on Ryzen 5 5600X is **`24.4 GB/s` (`21.92 ms/tok`)** — `ik_llama.cpp` already reaches **~96%** of that ceiling on CPU-offloaded MoE.
   * Enabling `ik_llama.cpp`'s built-in **ClassLRU VRAM Expert Cache** with **`--moe-cache-cpu-share 0.92`** (discovered via our PCIe 3.0 vs. DDR4 roofline analysis) achieved **69.0% VRAM cache hit-rate** and jumped decode speed from **`23.24 tok/s` → `41.81 tok/s` (+79.9%)**, already reaching ~72% of the absolute silicon ceiling.
2. **When custom bare-metal C *is* worth it:**
   * On **mobile NPUs / ARM accelerators** (such as Qualcomm Hexagon v81), where generic runtimes like `llama.cpp` cannot target the NPU and vendor SDKs lack Gated DeltaNet fusion or direct flash Engram streaming.

### Run the Roofline PoC on Your Own GPU

```bash
make roofline
```
