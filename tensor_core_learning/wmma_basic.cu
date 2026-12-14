// use 1 CTA 32 thread
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdlib>


using namespace nvcuda;

constexpr int M = 16;
constexpr int N = 16;
constexpr int K = 16;


constexpr int WARP_SIZE = 32;






// ============================================================
// CUDA Error Checking
// ============================================================

#define CUDA_CHECK(call)                                  \
    do {                                                  \
        cudaError_t error = (call);                       \
        if(error != cudaSuccess) {                        \
            std::cerr                                     \
                << "CUDA Error: "                         \
                << cudaGetErrorString(error)              \
                << std::endl;                             \
            std::exit(EXIT_FAILURE);                      \
        }                                                 \
    } while(false)







// Single warp tensor core GEMM
__global__
void wmma_basic_kernel(const half* A, const half* B, float* C){
    
    // Declare a fragment
    wmma::fragment<
        wmma::matrix_a,    // indicate left matrix
        M,                 // describe all calculation shape
        N, 
        K,
        half,
        wmma::row_major
    > a_frag;


    wmma::fragment<
        wmma::matrix_b,
        M,
        N,
        K,
        half,
        wmma::row_major     // 基本上这里矩阵的排列只是要和要读取的数据的矩阵排列一致，能保证加载进来的矩阵就是我们需要的矩阵就可以了，和后面的运算没有什么关系。
    > b_frag;    


    wmma::fragment<
        wmma::accumulator,
        M, N, K,
        float
    > c_frag;




    wmma::fill_fragment(c_frag, 0.0f);



    wmma::load_matrix_sync(a_frag, A, K);     // Leading Dimension  表示需要多少个elements才能进入下一行
    wmma::load_matrix_sync(b_frag, B, N);



    // Tensor core Multiply
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);  // D = A x B + C   位置严格按照从左到右排列



    // store FP32 output
    wmma::store_matrix_sync(C, c_frag, N, wmma::mem_row_major);   // C destimation start address      c_frag: the fragment need to be wothdraw   
                                                                  // N: Leading dimension               // target layout:这里是按照行优先写入
}





// Host Wrapper