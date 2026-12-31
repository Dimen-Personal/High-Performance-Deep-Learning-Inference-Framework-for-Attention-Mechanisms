#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace wmma = nvcuda::wmma;

#define CHECK(call) do {                                                 \
    cudaError_t err = (call);                                             \
    if (err != cudaSuccess) {                                             \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,            \
                     cudaGetErrorString(err));                            \
        std::exit(EXIT_FAILURE);                                         \
    }                                                                    \
} while (0)

constexpr int WM = 16, WN = 16, WK = 16;
constexpr int WARPS_M = 2, WARPS_N = 2;

// 这里 BM BN BK 代表的是每个CTA所需要的shared memory的加载。当我们一个CTA负责的是32*32的矩阵的时候，事实上加载的应该是32*K 和 K*32，这里我们进行分快加载，对shared memory进行四次
// 分别加载来降低shared memory的压力。相当于会加载四次的shared memory。
constexpr int BM = WARPS_M * WM, BN = WARPS_N * WN;
constexpr int BK = WK;
constexpr int THREADS = WARPS_M * WARPS_N * 32;





// Step 4.1: each warp loads directly from global memory.
__global__ void wmma_global_kernel(
    const half* A, const half* B, float* C, int M, int N, int K)
{
    int warp = threadIdx.x / 32;
    int row = blockIdx.y * BM + (warp / WARPS_N) * WM;
    int col = blockIdx.x * BN + (warp % WARPS_N) * WN;

    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, WM, WN, WK, half,
                   wmma::row_major> a;

    wmma::fragment<wmma::matrix_b, WM, WN, WK, half,
                   wmma::row_major> b;

    wmma::fragment<wmma::accumulator, WM, WN, WK, float> c;

    wmma::fill_fragment(c, 0.0f);

    for (int k = 0; k < K; k += WK) {

        wmma::load_matrix_sync(
            a,
            A + row * K + k,
            K
        );

        wmma::load_matrix_sync(
            b,
            B + k * N + col,
            N
        );

        wmma::mma_sync(c, a, b, c);
    }

    wmma::store_matrix_sync(
        C + row * N + col,
        c,
        N,
        wmma::mem_row_major
    );
}





__global__ void wmma_shared_kernel(const half* A, const half* B, float* C, int M, int N, int K){

    __shared__ __align__(32) half As[BM][BK];
    __shared__ __align__(32) half Bs[BK][BN];

    
}

