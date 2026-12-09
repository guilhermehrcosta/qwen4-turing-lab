# Guia de Replicação: Adaptando para o SEU Hardware e Modelo

Este guia mostra como usar a metodologia do `qwen4-turing-lab` mesmo que você **não tenha** uma GTX 1660 Super ou queira testar **outro modelo**.

---

## 1. Passo 1 — Descubra seus gargalos reais

Rode o diagnóstico do repositório:

```bash
make doctor
make estimate
```

Preste atenção em 4 números que definem 90% da sua estratégia:
1. **VRAM da GPU** e se ela tem **Tensor Cores** (RTX 20+ / Ampere / Ada / Blackwell) ou não (GTX 16xx / Pascal).
2. **RAM disponível** (não só total — lembre do SO + navegador).
3. **Tipo de disco:** NVMe (PCIe 3/4/5) suporta streaming do Engram tranquilamente; SATA SSD aguenta com alguma latência; HDD mecânico **não** serve para streaming por token.
4. **Espaço livre em disco:** para `Qwen4-35B-A3B`, reserve entre **28 GB e 40 GB** dependendo do quant + shard Engram.

---

## 2. Estratégias por perfil de hardware (Qwen4-35B-A3B)

| Perfil de Hardware | Quant Recomendado | Onde colocar cada parte | Expectativa realista (decode) |
| :--- | :--- | :--- | :--- |
| **4–6 GB VRAM + 16 GB RAM + NVMe** | `UD-IQ2_XXS` (~13–15 GB) + `Engram IQ4_NL` (11.5 GB) | Atenção + shared experts na VRAM; experts em RAM (`-ncmoe` / `-ot`); Engram via `mmap` no NVMe | ~12–25 tok/s (qualidade reduzida em código/lógica) |
| **6–8 GB VRAM + 32 GB RAM + NVMe** *(ex: GTX 1660 Super / RTX 3060 8GB)* | **`UD-IQ4_XS`** (~21 GB) ou `UD-IQ3_XXS` (~17 GB) + `Engram IQ4_NL` (11.5 GB) | Atenção + shared + camadas iniciais na VRAM; routed experts na RAM; Engram no NVMe | **~10–22 tok/s** com ótima qualidade |
| **12–16 GB VRAM + 32 GB RAM + NVMe** | `UD-IQ4_XS` (~21 GB) ou `UD-IQ3_XXS` + `Engram IQ4_NL` | Maioria das camadas na VRAM; apenas excedente de experts na RAM; Engram no NVMe | ~25–55 tok/s |
| **24 GB VRAM + NVMe** *(RTX 3090/4090)* | `UD-IQ4_XS` (~21 GB) + `Engram IQ4_NL` | Backbone inteiro na VRAM; Engram no NVMe/RAM | ~80–140+ tok/s |
| **Apple Silicon 16 GB Unified** | `UD-IQ2_XXS` + `Engram IQ4_NL` | Atenção + parte dos experts no Metal, resto na CPU (`--n-cpu-moe`); backbone maior que a RAM útil → experts paginados do SSD | lento (um dígito a ~13 tok/s), qualidade reduzida |
| **Apple Silicon 24–32 GB Unified** | `UD-IQ4_XS` / `UD-Q4_K_XL` + `Engram IQ4_NL` | Memória unificada (alta banda) + Engram via `mmap` SSD | ~35–75 tok/s |
| **Só CPU + 32 GB RAM + NVMe** | `UD-IQ4_XS` + `Engram IQ4_NL` | Tudo em RAM com AVX2/AVX-512; Engram via `mmap` NVMe | ~8–18 tok/s (prefill lento) |

### macOS / Apple Silicon na prática

`make setup` detecta o Mac e compila o **`llama.cpp` mainline com Metal** (o `ik_llama.cpp` e o patch SM 7.5 são para CUDA). O launcher troca automaticamente:

- `-dple -dexp` → `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` (Engram lido sob demanda do SSD, conforme o guia Unsloth do Qwen4);
- orçamento de VRAM → **working set do Metal** (~2/3 da RAM unificada, ou o valor de `sudo sysctl iogpu.wired_limit_mb=...`), com `--n-cpu-moe` calculado para o resto dos experts rodar na CPU;
- cgroup/`choom` → avisos explícitos (o macOS não tem teto rígido de RAM; acompanhe a *Pressão de memória* no Monitor de Atividade).

Rode `make doctor` e `make dry` para ver o plano exato antes de baixar o modelo.

---

## 3. Como replicar o experimento para OUTRO modelo

Se você quiser aplicar o mesmo laboratório a outro modelo (ex.: outro MoE como DeepSeek, Mixtral, Qwen3/Qwen4 menor, ou um modelo denso):

### A. Verifique se vale a pena otimizar para o modelo
Pergunte-se:
1. **Ele é MoE (parâmetros ativos << totais)?** Se sim, offload híbrido (VRAM + RAM) + cache de experts na VRAM brilha muito. Se for **denso**, o ganho de engine custom vem mais de fusão de kernels e dequantização do que de streaming/cache.
2. **Ele tem camadas híbridas/recorrentes (DeltaNet, Mamba/SSM, RWKV)?** Runtimes genéricos frequentemente deixam performance na mesa nessas camadas porque não fundem o estado recorrente em shared memory.
3. **Ele tem tabelas esparsas de lookup (tipo Engram / PLE)?** Se sim, tirar da RAM via `mmap`/`pread`/`io_uring` no NVMe economiza dezenas de GB instantaneamente.

### B. Fluxo científico mínimo (sem se enganar)
1. **Escolha o baseline certo para hardware consumer:** comece pelo **`ik_llama.cpp`** (melhor desempenho pronto-pra-uso em offload híbrido MoE) ou `llama.cpp` upstream, compilados com `CMAKE_CUDA_ARCHITECTURES` do seu chip (`75` para GTX 16xx/RTX 20xx, `86` para RTX 30xx, `89` para RTX 40xx).
2. **Use `make dry` antes de subir:** inspecione as flags geradas automaticamente (principalmente `-ot per_layer_token_embd=CPU`, `-dple -dexp` para travar o Engram no NVMe e `--n-cpu-moe` calibrado para sua GPU) e evite armadilhas conhecidas como `-rtr` com CUDA híbrido em K-quants.
3. **Feche uma suite de qualidade fixa** (`eval/prompts.json`) e rode no baseline antes de otimizar qualquer coisa.
4. **Mude uma variável por vez:**
   - Quantização (`IQ4_XS` vs `IQ3_XXS` vs `IQ2_XXS`)
   - Divisão VRAM/RAM (`--n-cpu-moe` / `-ot`)
   - Engram em NVMe vs RAM (`-dple` / `mmap`)
   - Kernel customizado vs `ik_llama.cpp` / `llama.cpp`
5. **Compare sempre 3 métricas juntas:** `prefill tok/s`, `decode tok/s` e **pontuação/sanidade de qualidade**.

---

## 4. Checklist de segurança antes de subir seu fork no GitHub

- Nunca commite arquivos `.gguf`, `.safetensors` ou `.bin` (já bloqueados no `.gitignore`).
- Nunca commite `.env` com tokens (`HF_TOKEN`, chaves de API).
- Revise qualquer arquivo em `results/` antes de versionar para garantir que não contenha paths absolutos com seu nome de usuário ou hostname.
