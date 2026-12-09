# Arquitetura do Qwen4-35B-A3B e por que uma Engine Customizada pode ganhar velocidade

Este documento explica, em linguagem direta de engenharia, **o que torna o `Qwen4-35B-A3B` diferente** e **de onde vem o ganho real de uma engine especializada** (1 modelo × 1 chip) frente a runtimes genéricos como `llama.cpp`.

---

## 1. Anatomia do `Qwen4-35B-A3B`

O modelo tem ~56–57B parâmetros no total, divididos em peças com perfis de acesso à memória completamente distintos:

```text
Token de entrada
   │
   ▼
[1] Tabela Engram (~20.5B | 11.5 GB em IQ4_NL)
    └─ Lookup esparso de bigramas/trigramas (~16 linhas por token = poucos KB)
    └─ Quase ZERO compute → ideal para streaming direto do NVMe SSD!
   │
   ▼
[2] 40 Camadas do Decoder (10 blocos × [3× Gated DeltaNet + 1× QSA])
    ├─ Atenção / Recorrência:
    │   ├─ Gated DeltaNet (30 camadas): estado fixo recorrente (sem KV cache gigante)
    │   └─ Qwen Sparse Attention (10 camadas): look-back esparso eficiente
    │
    └─ FFN Mixture-of-Experts (256 experts roteados + 1 shared expert)
        └─ Ativa só TOP-8 experts + shared (~3B parâmetros ativos por token)
```

### A lei física que governa inferência de LLM

No **decode** (geração token a token, batch = 1), LLMs quase nunca são limitados pelo poder de cálculo (FLOPS) — eles são limitados pela **largura de banda de memória (GB/s)**:

```text
tok/s máximo teórico ≈ Largura de Banda (GB/s) ÷ Bytes lidos por token (GB)
```

Por isso o `Qwen4-35B-A3B` voa comparado a um modelo denso de 35B:
- **35B denso em 4-bit:** precisa ler **~18–20 GB por token**. Em DDR4 (40 GB/s), isso dá ~2 tok/s.
- **35B-A3B (MoE) em 4-bit:** só precisa ler os **~3B ativos ≈ ~1.6–2.0 GB por token**. Na mesma DDR4 (40 GB/s), isso sobe para **~15–22 tok/s** (e na VRAM de uma GTX 1660 Super a 336 GB/s, passaria de 100 tok/s nos blocos que cabem na GPU!).

---

## 2. Por que uma Engine Customizada (1 modelo × 1 chip) pode superar `llama.cpp`?

O `llama.cpp` é uma obra-prima de engenharia, mas ele precisa suportar **centenas de arquiteturas** em **dezenas de backends** (CUDA, Metal, Vulkan, ROCm, SYCL, AVX2, ARM NEON). Essa generalidade tem custos invisíveis:

### 1. Fusão agressiva de kernels (Kernel Fusion)
- Num runtime genérico, operações como `RMSNorm → Projeção → Gate/Activation → Residual` costumam virar vários kernels separados, gravando e relendo tensores intermediários na VRAM global entre cada passo.
- Numa engine dedicada ao `Qwen4-35B-A3B` para **SM 7.5 (Turing)**:
  - O estado recorrente do **Gated DeltaNet** pode ficar **residente na shared memory / registradores** do SM durante toda a atualização do passo, eliminando viagens extras à VRAM global.
  - A dequantização (`IQ4` / `Q4` / `INT8 dp4a`) acontece **on-the-fly dentro dos registradores** antes do produto escalar.

### 2. Gerenciamento inteligente de memória híbrida (VRAM 6 GB + RAM 32 GB + NVMe)
Um runtime genérico faz split estático por camada (`-ngl` / `-ncmoe`): "camadas 0..N na GPU, resto na CPU". Mas em MoE, **nem todos os 256 experts são usados com a mesma frequência** (há forte localidade de domínio: em código Python, certos experts disparam repetidamente!).

Numa engine dedicada para GPU de 6 GB:
- **Fixos na VRAM (~2–3 GB):** camadas de atenção (Gated DeltaNet + QSA), routers, normas, embeddings principais e *shared experts* (rodando a **336 GB/s**).
- **Cache dinâmico LRU/LFU de experts na VRAM (~2.5–3 GB restantes):** mantém os experts mais "quentes" da conversa atual na GDDR6 (336 GB/s). Se o router escolhe um expert que está no cache, o custo é quase zero; só os *cache misses* caem para a RAM/CPU.
- **Engram direto do NVMe (`pread` / `io_uring`):** lê os ~16 vetores de n-grama diretamente do disco com prefetch assíncrono enquanto a camada anterior executa, sem consumir 11.5 GB de RAM nem poluir o page cache do sistema operacional.

### 3. Alinhamento exato ao chip alvo (GTX 1660 Super / TU116 — SM 7.5)
A GTX 1660 Super tem uma peculiaridade que muita gente esquece:
- Ela é arquitetura **Turing (SM 7.5)**, **sem Tensor Cores** (diferente das RTX 2060+).
- Por outro lado, tem **GDDR6 de 336 GB/s**, **FP16 nativo a 2× a taxa do FP32** e instrução **`__dp4a` (4× INT8 MAC em 1 ciclo)**.
- Uma engine feita sob medida evita caminhos de código pensados para Tensor Cores (`wmma`/`mma`), explorando diretamente `__dp4a` + `half2` + warp-level reductions calibrados para os **22 SMs / 64 KB shared memory** do TU116.

---

## 3. Onde a Engine Customizada NÃO faz milagre (Limites Físicos)

Honestidade técnica é parte do experimento. Mesmo com o melhor código C/CUDA do mundo, existem limites físicos intransponíveis:

1. **Teto de banda da RAM (DDR4):** para qualquer expert que não couber no cache da VRAM e precisar rodar na CPU, você **nunca** vai ultrapassar `Banda real DDR4 ÷ Bytes dos experts em RAM`.
2. **Teto do PCIe 3.0 x16 (~12 GB/s):** puxar pesos da RAM para a GPU via PCIe a cada token é **mais lento** do que calcular direto na CPU (DDR4 ~35–45 GB/s). Ou seja: na GPU, só compensa transferir um expert pelo PCIe se ele for **reutilizado** em vários tokens (cache LRU/LFU) ou durante **prefill em batch**!
3. **Sem Tensor Cores no Prefill:** em prompts muito grandes (ex.: 16k+ tokens), uma RTX com Tensor Cores sempre vai esmagar uma GTX 1660 Super no *prompt processing* (compute-bound).
4. **Qualidade vs. Quantização:** comprimir um modelo para 1–2 bits libera RAM e sobe `tok/s`, mas degrada lógica, matemática e geração de código. Por isso este repositório sempre mede **velocidade + qualidade juntos**.
