#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <string>

using namespace nvcuda;






// Configuration
constexpr int WARP_SIZE = 32;

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

constexpr int WARPS_M = 2;
constexpr int WARPS_N = 2;

constexpr int WARPS_PER_CTA = WARPS_M * WARPS_N;

constexpr int CTA_SIZE = WARP_SIZE * WARPS_PER_CTA;

// 每个CTA包含四个2*2的warp, M代表行数，N代表列数
constexpr int CTA_TILE_M = WARPS_M * WMMA_M;
constexpr int CTA_TILE_N = WARPS_N * WMMA_N;


constexpr int WARMUP_RUNS = 10;
constexpr int BENCHMARK_RUNS = 100;





// CUDA Error Checking
#define CUDA_CHECK(call)                                  \
    do {                                                  \
        cudaError_t error = (call);                       \
        if(error != cudaSuccess) {                        \
            std::cerr                                     \
                << #call << ": "                          \
                << cudaGetErrorString(error)              \
                << std::endl;                             \
            std::exit(EXIT_FAILURE);                      \
        }                                                 \
    } while(false)







// Tensor Core Tile GEMM
__global__
void wmma_tiled_kernel(
    const half* A,
    const half* B,
    float* C,
    int M,
    int N,
    int K
){
    // Warp Mapping
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int warp_m = warp_id / WARPS_N;                      // 确定当前warp的所在行
    const int warp_n = warp_id % WARPS_N;                      // 确定当前的所在列





    // output tile position (这里算的是第几行数据)   这个是在C上的输出的tile的行和列的位置
    const int tile_row = blockIdx.y * CTA_TILE_M + warp_m * WMMA_M;
    const int tile_col = blockIdx.x * CTA_TILE_N + warp_n * WMMA_N;


    if(tile_row >= M || tile_col >= N)
        return;


    


    // Declare Fragments
    wmma::fragment<
        wmma::matrix_a,
        WMMA_M, WMMA_N, WMMA_K,
        half,
        wmma::row_major
    > a_frag;


    wmma::fragment<
        wmma::matrix_b,
        WMMA_M, WMMA_N, WMMA_K,
        half,
        wmma::row_major
    > b_frag;


    wmma::fragment<
        wmma::accumulator,
        WMMA_M, WMMA_N, WMMA_K,
        float
    > c_frag;
    




    // Initialize accumulator
    wmma::fill_fragment(c_frag, 0.0f);






    // k-Dimension Tiling
    for(int k = 0; k < K; k += WMMA_K){
        
        // 这个是当前拿出来的相乘的两条的A和B中现在用来计算的四分之一块
        const half* a_ptr =  A + tile_row * K + k;
        const half* b_ptr = B + k * N + tile_col;



        // 将需要的两个矩阵加载到我们拥有的fragment中
        wmma::load_matrix_sync(a_frag, a_ptr, K);
        wmma::load_matrix_sync(b_frag, b_ptr, N);



        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }






    // Store Output tile
    float* c_ptr = C + tile_row * N + tile_col;


    wmma::store_matrix_sync(c_ptr, c_frag, N, wmma::mem_row_major);


}






// ============================================================
// CUDA Core Reference GEMM
//
// FP16 input, FP32 accumulation
// One thread computes one output element.
// ============================================================

__global__
void cuda_core_matmul_kernel(
    const half* A,
    const half* B,
    float* C,
    int M,
    int N,
    int K
)
{
    const int row =
        blockIdx.y * blockDim.y
        + threadIdx.y;

    const int col =
        blockIdx.x * blockDim.x
        + threadIdx.x;


    if(row >= M || col >= N)
        return;


    float sum = 0.0f;


    for(int k = 0; k < K; k++)
    {
        const float a =
            __half2float(
                A[row * K + k]
            );

        const float b =
            __half2float(
                B[k * N + col]
            );

        sum = fmaf(a, b, sum);
    }


    C[row * N + col] = sum;
}






// Tensor Core Host Wrapper
void cuda_wmma_tiled(
    const half* A,
    const half* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t steam = 0
){
    dim3 block(BLOCK_SIZE);

    dim3 grid(
        (N + BLOCK_TILE_N - 1) / BLOCK_TILE_N,
        (M + BLOCK_TILE_M - 1) / BLOCK_TILE_M
    );


    wmma_tiled_kernel <<< grid, block, 0, stream >>> (
        A, B, C, M, N, K
    );
}






// CUDA Core Host Wrapper
void cuda_core_matmul(
    const half* A,
    const half* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream = 0
){
    dim3 block(16, 16);

    dim3 grid(
        (N + block.x - 1) / block.x,
        (M + block.y - 1) / block.y
    );


    cuda_core_matmul_kernel
        <<<grid, block, 0, stream>>>(
            A, B, C,
            M, N, K
        );
}







// Initialize FP16 inputs
void initialize_inputs(
    std::vector<half>& A,
    std::vector<half>& B
)
{
    for(std::size_t i = 0; i < A.size(); i++)
    {
        float value =
            (static_cast<int>(i % 17) - 8)
            * 0.1f;

        A[i] = __float2half_rn(value);
    }


    for(std::size_t i = 0; i < B.size(); i++)
    {
        float value =
            (static_cast<int>((i + 3) % 19) - 9)
            * 0.1f;

        B[i] = __float2half_rn(value);
    }
}




// ============================================================
// CPU Reference GEMM
// ============================================================

void cpu_matmul(
    const std::vector<half>& A,
    const std::vector<half>& B,
    std::vector<float>& C,
    int M,
    int N,
    int K
)
{
    for(int row = 0; row < M; row++)
    {
        for(int col = 0; col < N; col++)
        {
            float sum = 0.0f;


            for(int k = 0; k < K; k++)
            {
                float a =
                    __half2float(
                        A[row * K + k]
                    );

                float b =
                    __half2float(
                        B[k * N + col]
                    );

                sum = std::fma(
                    a, b, sum
                );
            }


            C[row * N + col] = sum;
        }
    }
}









