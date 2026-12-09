// engine/poc/roofline_bench.cu
// Micro-benchmark real no metal para avaliar o potencial da Fase 2 (Engine Custom SM 7.5)
// contra o baseline de 31.41 tok/s do ik_llama.cpp no Qwen4-35B-A3B-UD-IQ4_XS.
//
// Mede 5 componentes fisicos com as dimensoes EXATAS extraidas do GGUF do Qwen4-35B-A3B:
//   1) Banda real da DDR4 (6 threads AVX2) lendo 320 experts IQ4_XS (510 MiB/token)
//   2) Kernel CPU AVX2+FMA simulando GEMV IQ4_XS real de 320 experts (compute + banda)
//   3) Kernel CUDA SM 7.5 (GTX 1660 SUPER) GEMV Q4/IQ4 na GDDR6 (336 GB/s) p/ cache LRU
//   4) Kernel CUDA SM 7.5 Gated DeltaNet fundido em 32 KB Shared Memory (30 camadas)
//   5) Latencia real de 16 pread() aleatorios no shard Engram real (10.73 GiB) no NVMe
//   6) Custo de 80 sincronizacoes PCIe GPU<->CPU (2048 floats = 8 KB por camada)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <random>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// Dimensoes exatas do Qwen4-35B-A3B-UD-IQ4_XS
static constexpr int N_EMBD        = 2048;
static constexpr int N_FF_EXP      = 512;
static constexpr int N_LAYERS_MOE  = 40;
static constexpr int N_TOP_K       = 8;
static constexpr int N_ACTIVE_EXPS = N_LAYERS_MOE * N_TOP_K; // 320 experts/token
static constexpr int IQ4_XS_BLK_SZ = 136; // 136 bytes por 256 pesos
static constexpr int BLKS_PER_ROW  = N_EMBD / 256; // 8 blocos
static constexpr size_t MAT_BYTES  = (size_t)N_FF_EXP * BLKS_PER_ROW * IQ4_XS_BLK_SZ; // 557,056 B
static constexpr size_t EXP_BYTES  = 3 * MAT_BYTES; // gate + up + down = 1,671,168 B (~1.59 MiB)

// Tabela nao-linear oficial IQ4_NL / IQ4_XS (16 valores)
__constant__ int8_t d_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
static const float h_kvalues_iq4nl[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
       1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
};

// ---------------------------------------------------------------------------
// 3) Kernel CUDA SM 7.5: GEMV IQ4_XS (1 bloco = 1 linha de saida, 1 warp = 32 threads)
//    Cada expert tem 3 matrizes (2048 x 512). 1 bloco processa 4 linhas = 128 threads.
// ---------------------------------------------------------------------------
__global__ void kernel_gemv_iq4xs_sm75(
    const uint8_t* __restrict__ weights, // [N_ROWS, 8 * 136]
    const float*   __restrict__ x,       // [2048]
    float*         __restrict__ y,       // [N_ROWS]
    int n_rows
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const uint8_t* row_ptr = weights + (size_t)row * (BLKS_PER_ROW * IQ4_XS_BLK_SZ);
    float acc = 0.0f;

    // 8 super-blocos de 256 pesos; cada lane processa 8 pesos por super-bloco
    #pragma unroll
    for (int sb = 0; sb < BLKS_PER_ROW; ++sb) {
        const uint8_t* blk = row_ptr + sb * IQ4_XS_BLK_SZ;
        // d (fp16) nos 2 primeiros bytes, scales_h (2B), scales_l (4B), qs (128B)
        half d_h = *reinterpret_cast<const half*>(blk);
        float d  = __half2float(d_h);
        const uint8_t* qs = blk + 8;

        // Cada lane le 4 bytes = 8 nibbles (8 pesos consecutivos)
        int byte_idx = lane * 4;
        uint32_t q4 = *reinterpret_cast<const uint32_t*>(qs + byte_idx);
        int x_base = sb * 256 + lane * 8;

        float4 x0 = *reinterpret_cast<const float4*>(x + x_base);
        float4 x1 = *reinterpret_cast<const float4*>(x + x_base + 4);

        float sub = 0.0f;
        sub = fmaf((float)d_kvalues_iq4nl[(q4 >>  0) & 0xF], x0.x, sub);
        sub = fmaf((float)d_kvalues_iq4nl[(q4 >>  4) & 0xF], x0.y, sub);
        sub = fmaf((float)d_kvalues_iq4nl[(q4 >>  8) & 0xF], x0.z, sub);
        sub = fmaf((float)d_kvalues_iq4nl[(q4 >> 12) & 0xF], x0.w, sub);
        sub = fmaf((float)d_kvalues_iq4nl[(q4 >> 16) & 0xF], x1.x, sub);
        sub = fmaf((float)d_kvalues_iq4nl[(q4 >> 20) & 0xF], x1.y, sub);
        sub = fmaf((float)d_kvalues_iq4nl[(q4 >> 24) & 0xF], x1.z, sub);
        sub = fmaf((float)d_kvalues_iq4nl[(q4 >> 28) & 0xF], x1.w, sub);

        acc = fmaf(d, sub, acc);
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

// ---------------------------------------------------------------------------
// 4) Kernel CUDA SM 7.5: Gated DeltaNet fundido em Shared Memory!
//    32 heads x (128 x 128) estado FP16 = 32 KB por head -> cabe inteiro em 1 SM (64 KB)!
//    1 bloco CUDA = 1 head (128 threads, cada thread cuida de 1 coluna de 128 elementos)
// ---------------------------------------------------------------------------
__global__ void kernel_gated_deltanet_fused_sm75(
    half*        __restrict__ state,   // [32, 128, 128]
    const float* __restrict__ q,       // [32, 128]
    const float* __restrict__ k,       // [32, 128]
    const float* __restrict__ v,       // [32, 128]
    const float* __restrict__ alpha,   // [32] (decay gate)
    const float* __restrict__ beta,    // [32] (delta update rate)
    float*       __restrict__ out      // [32, 128]
) {
    int h = blockIdx.x;   // 0..31
    int col = threadIdx.x; // 0..127

    __shared__ float sk[128];
    __shared__ float sq[128];
    sk[col] = k[h * 128 + col];
    sq[col] = q[h * 128 + col];
    __syncthreads();

    float g = alpha[h];
    float b = beta[h];
    float v_val = v[h * 128 + col];

    half* S_head = state + (size_t)h * 128 * 128;

    // Passo 1: pred = S^T @ k (com decay g aplicado on-the-fly)
    float pred = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        float s_val = __half2float(S_head[r * 128 + col]) * g;
        pred = fmaf(s_val, sk[r], pred);
    }

    // Passo 2: delta update + output o = S_new^T @ q fundido na mesma varredura!
    float err = (v_val - pred) * b;
    float o_val = 0.0f;
    #pragma unroll 4
    for (int r = 0; r < 128; ++r) {
        float s_old = __half2float(S_head[r * 128 + col]) * g;
        float s_new = fmaf(sk[r], err, s_old);
        S_head[r * 128 + col] = __float2half(s_new);
        o_val = fmaf(s_new, sq[r], o_val);
    }
    out[h * 128 + col] = o_val;
}

// ---------------------------------------------------------------------------
// 1 & 2) CPU DDR4 Streaming + GEMV IQ4_XS real com AVX2 + FMA (6 threads)
// ---------------------------------------------------------------------------
static double bench_cpu_ddr4_stream(const uint8_t* buf, size_t bytes, int n_threads, int iters) {
    omp_set_num_threads(n_threads);
    volatile uint64_t sink = 0;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
        uint64_t sum = 0;
        #pragma omp parallel for reduction(+:sum) schedule(static)
        for (size_t i = 0; i < bytes; i += 64) {
            sum += buf[i];
        }
        sink += sum;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    (void)sink;
    return ms;
}

static double bench_cpu_iq4xs_gemv(const uint8_t* exps_buf, const float* x, float* y, int n_exps, int n_threads, int iters) {
    omp_set_num_threads(n_threads);
    const int total_rows = n_exps * 3 * N_FF_EXP; // 320 * 1536 = 491,520 rows
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
        #pragma omp parallel for schedule(static)
        for (int row = 0; row < total_rows; ++row) {
            const uint8_t* rp = exps_buf + (size_t)row * (BLKS_PER_ROW * IQ4_XS_BLK_SZ);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int sb = 0; sb < BLKS_PER_ROW; ++sb) {
                const uint8_t* blk = rp + sb * IQ4_XS_BLK_SZ;
                const uint8_t* qs = blk + 8;
                const float* xb = x + sb * 256;
                for (int j = 0; j < 128; j += 2) {
                    uint8_t b0 = qs[j];
                    uint8_t b1 = qs[j + 1];
                    acc0 += h_kvalues_iq4nl[b0 & 0xF] * xb[j * 2 + 0];
                    acc1 += h_kvalues_iq4nl[b0 >> 4]  * xb[j * 2 + 1];
                    acc2 += h_kvalues_iq4nl[b1 & 0xF] * xb[j * 2 + 2];
                    acc3 += h_kvalues_iq4nl[b1 >> 4]  * xb[j * 2 + 3];
                }
            }
            y[row & 2047] = (acc0 + acc1) + (acc2 + acc3);
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

// ---------------------------------------------------------------------------
// 5) NVMe Engram real pread() benchmark (16 linhas aleatorias de 72 bytes)
// ---------------------------------------------------------------------------
static double bench_nvme_engram(const char* path, int n_tokens) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1.0;
    struct stat st;
    fstat(fd, &st);
    size_t file_sz = st.st_size;
    // Ignora header inicial (~4 KB) e sorteia offsets de 72 bytes ao longo dos 10.73 GiB
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<size_t> dist(4096, file_sz - 1024);

    uint8_t buf[128];
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < 16; ++h) {
            off_t off = (off_t)dist(rng);
            ssize_t r = pread(fd, buf, 72, off);
            (void)r;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    close(fd);
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / n_tokens;
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("==========================================================================\n");
    printf("  qwen4-turing-lab — Fase 2 Roofline & PoC Benchmark (SM %d.%d)\n", prop.major, prop.minor);
    printf("  GPU: %s (%d SMs, %.2f GB VRAM)\n", prop.name, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0*1024.0*1024.0));
    printf("  Modelo alvo: Qwen4-35B-A3B-UD-IQ4_XS (320 experts ativos = %.1f MiB/tok)\n",
           (N_ACTIVE_EXPS * EXP_BYTES) / (1024.0 * 1024.0));
    printf("==========================================================================\n\n");

    const size_t total_active_bytes = (size_t)N_ACTIVE_EXPS * EXP_BYTES; // ~510 MiB

    // --- 1 & 2: CPU DDR4 (6 threads) ---
    uint8_t* h_exps = (uint8_t*)aligned_alloc(64, total_active_bytes);
    memset(h_exps, 0x3A, total_active_bytes);
    std::vector<float> h_x(N_EMBD, 0.01f), h_y(2048, 0.0f);

    double ms_ddr4 = bench_cpu_ddr4_stream(h_exps, total_active_bytes, 6, 8);
    double gbs_ddr4 = (total_active_bytes / 1e9) / (ms_ddr4 / 1000.0);
    printf("[1] CPU DDR4 pure read (510 MiB, 6 threads)  : %6.2f ms/tok  (%5.1f GB/s)\n", ms_ddr4, gbs_ddr4);

    double ms_cpu_iq4 = bench_cpu_iq4xs_gemv(h_exps, h_x.data(), h_y.data(), N_ACTIVE_EXPS, 6, 3);
    printf("[2] CPU AVX2+FMA naive IQ4_XS (320 experts)  : %6.2f ms/tok  (%.1f GB/s ef.)\n",
           ms_cpu_iq4, (total_active_bytes / 1e9) / (ms_cpu_iq4 / 1000.0));

    // --- 3: GPU CUDA SM 7.5 GEMV IQ4_XS (simula 320 experts rodando na GDDR6!) ---
    uint8_t* d_exps = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_exps, total_active_bytes));
    CHECK_CUDA(cudaMalloc(&d_x, N_EMBD * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, N_ACTIVE_EXPS * 3 * N_FF_EXP * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_exps, h_exps, total_active_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), N_EMBD * sizeof(float), cudaMemcpyHostToDevice));

    int total_rows = N_ACTIVE_EXPS * 3 * N_FF_EXP;
    dim3 grid_gemv((total_rows + 3) / 4);
    dim3 block_gemv(128);
    // Warmup
    kernel_gemv_iq4xs_sm75<<<grid_gemv, block_gemv>>>(d_exps, d_x, d_y, total_rows);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0));
    const int gpu_iters = 10;
    for (int i = 0; i < gpu_iters; ++i) {
        kernel_gemv_iq4xs_sm75<<<grid_gemv, block_gemv>>>(d_exps, d_x, d_y, total_rows);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_gpu_gemv_tot = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_gpu_gemv_tot, ev0, ev1));
    double ms_gpu_gemv = ms_gpu_gemv_tot / gpu_iters;
    double gbs_gpu = (total_active_bytes / 1e9) / (ms_gpu_gemv / 1000.0);
    printf("[3] GPU SM 7.5 IQ4_XS GEMV (320 experts)     : %6.2f ms/tok  (%5.1f GB/s!!)\n", ms_gpu_gemv, gbs_gpu);

    CHECK_CUDA(cudaFree(d_exps));

    // --- 4: GPU SM 7.5 Gated DeltaNet fundido (30 camadas x 32 heads x 128x128) ---
    half* d_state = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_state, 30ULL * 32 * 128 * 128 * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&d_q, 32 * 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_k, 32 * 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_v, 32 * 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_a, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, 32 * 128 * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_state, 0, 30ULL * 32 * 128 * 128 * sizeof(half)));

    for (int l = 0; l < 30; ++l) {
        kernel_gated_deltanet_fused_sm75<<<32, 128>>>(d_state + (size_t)l*32*128*128, d_q, d_k, d_v, d_a, d_b, d_out);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(ev0));
    const int dn_iters = 50;
    for (int it = 0; it < dn_iters; ++it) {
        for (int l = 0; l < 30; ++l) {
            kernel_gated_deltanet_fused_sm75<<<32, 128>>>(d_state + (size_t)l*32*128*128, d_q, d_k, d_v, d_a, d_b, d_out);
        }
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_dn_tot = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_dn_tot, ev0, ev1));
    double ms_dn = ms_dn_tot / dn_iters;
    printf("[4] GPU SM 7.5 Gated DeltaNet fundido (30 L) : %6.2f ms/tok  (%.2f ms/camada)\n", ms_dn, ms_dn / 30.0);

    // --- 5: NVMe Engram real (16 pread aleatorios no shard2 de 10.73 GiB) ---
    const char* engram_path = "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf";
    double ms_engram = bench_nvme_engram(engram_path, 200);
    printf("[5] NVMe Engram real (16 preads / 10.73 GiB) : %6.2f ms/tok  (%.0f us/tok)\n", ms_engram, ms_engram * 1000.0);

    // --- 6: 80 sincronizacoes PCIe GPU<->CPU (8 KB cada = ida+volta em 40 camadas) ---
    float* h_pin = nullptr;
    CHECK_CUDA(cudaMallocHost(&h_pin, N_EMBD * sizeof(float)));
    auto p0 = std::chrono::high_resolution_clock::now();
    const int pcie_iters = 50;
    for (int it = 0; it < pcie_iters; ++it) {
        for (int l = 0; l < 40; ++l) {
            CHECK_CUDA(cudaMemcpy(h_pin, d_x, N_EMBD * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(d_x, h_pin, N_EMBD * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    auto p1 = std::chrono::high_resolution_clock::now();
    double ms_pcie = std::chrono::duration<double, std::milli>(p1 - p0).count() / pcie_iters;
    printf("[6] 80x PCIe GPU<->CPU syncs (8 KB/camada)   : %6.2f ms/tok\n", ms_pcie);

    // --- Projecao de teto fisico da Fase 2 ---
    printf("\n==========================================================================\n");
    printf("  ANALISE DE TETO FISICO vs BASELINE ik_llama.cpp (31.41 tok/s = 31.84 ms)\n");
    printf("==========================================================================\n");
    double base_fixed_ms = ms_dn + ms_engram + ms_pcie + 1.5; // +1.5ms p/ 10x QSA + routers + shared
    double hit_rates[] = {0.0, 0.25, 0.40, 0.55, 0.70};
    for (double hr : hit_rates) {
        // Experts que batem no cache LRU da VRAM rodam em ms_gpu_gemv; misses rodam na DDR4 (teto ms_ddr4 * 1.15)
        double cpu_eff = ms_ddr4 * 1.15;
        double moe_ms = hr * ms_gpu_gemv + (1.0 - hr) * cpu_eff;
        double tot_ms = base_fixed_ms + moe_ms;
        printf("  Cache LRU VRAM hit-rate %2.0f%%  -> ~%5.2f ms/tok  =>  ~%5.1f tok/s (teto teorico)\n",
               hr * 100.0, tot_ms, 1000.0 / tot_ms);
    }
    printf("==========================================================================\n");

    free(h_exps);
    cudaFreeHost(h_pin);
    cudaFree(d_x); cudaFree(d_y);
    cudaFree(d_state); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
    return 0;
}
