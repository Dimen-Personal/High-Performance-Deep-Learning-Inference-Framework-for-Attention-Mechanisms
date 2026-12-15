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



    // output tile position (这里算的是第几行数据)
    const int tile_row = blockIdx.y * CTA_TILE_M + warp_m * WMMA_M;
    const int tile_col = blockIdx.x * CTA_TILE_N + warp_n * WMMA_N;


    if(tile_row >= M || tile_col >= N)
        return;


    


    // Declare Fragments
    

}
