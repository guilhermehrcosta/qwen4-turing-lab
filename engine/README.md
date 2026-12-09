# Fase 2 — Engine Custom C/CUDA (`engine/`)

Esta pasta abrigará a engine experimental escrita do zero em **C + CUDA**, especializada exclusivamente para **`Qwen4-35B-A3B`** em GPUs **Turing SM 7.5 com 6 GB de VRAM** (ex.: GTX 1660 Super) + CPU AVX2 + NVMe.

> **Regra de ouro do projeto:** a Fase 2 só existe se puder ser comparada de forma justa (mesmo modelo/quant, mesmos prompts, mesma verificação de qualidade) contra o baseline real da Fase 1 (`llama.cpp`).

---

## Arquitetura planejada

1. **Leitor GGUF minimalista (`gguf_loader.c`)**
   - Mapeia apenas os tensores usados pelo `Qwen4-35B-A3B` (backbone + shard Engram separado).
   - Valida metadados (dimensões, 40 camadas, layout `3× Gated DeltaNet + 1× QSA`, 256 experts).
2. **Streaming de Engram direto do NVMe (`engram_nvme.c`)**
   - Lookup assíncrono (`pread` / `io_uring`) das ~16 linhas de n-grama por token sem manter os 11.5 GB residentes na RAM.
3. **Kernels CUDA SM 7.5 (`kernels_sm75.cu`)**
   - **Gated DeltaNet fundido:** mantém o estado recorrente na shared memory/registradores, minimizando tráfego na GDDR6.
   - **GEMV quantizado com `__dp4a` / `half2`:** otimizado para TU116 (sem Tensor Cores, explorando os 336 GB/s da GDDR6).
   - **QSA (Qwen Sparse Attention):** kernel dedicado para as 10 camadas esparsas.
4. **Execução Híbrida + Cache LRU de Experts (`moe_scheduler.c`)**
   - Atenção, normas, routers e shared experts fixos nos 6 GB de VRAM.
   - Budget restante da VRAM usado como **cache LRU/LFU de experts quentes**; *misses* executam em paralelo na CPU via **AVX2 + FMA** direto da DDR4 (evitando gargalo do PCIe 3.0 x16).

---

## Próximos marcos

- [ ] Completar e registrar o baseline da Fase 1 (`make bench-baseline` + `make quality-check`)
- [ ] Implementar parser GGUF + forward mínimo (validação numérica de logits contra `llama.cpp`)
- [ ] Implementar kernel CUDA SM 7.5 para Gated DeltaNet + benchmark isolado
- [ ] Implementar Engram NVMe streaming + cache LRU de experts
- [ ] Rodar `make compare` e publicar resultados honestos (ganhos e gargalos reais)
