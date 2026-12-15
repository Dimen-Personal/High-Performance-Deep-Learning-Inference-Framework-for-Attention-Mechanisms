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
    wmma::store_matrix_sync(C, c_frag, N, wmma::mem_row_major);   // C destimation start address      c_frag: the fragment needed to be withdraw   
                                                                  // N: Leading dimension               // target layout:这里是按照行优先写入
}





// Host Wrapper
void cuda_wmma_basic(const half* A, const half* B, float* C, cudaStream_t stream = 0){
    
    dim3 grid(1);
    dim3 block(WARP_SIZE);

    
    wmma_basic_kernel <<<grid, block, 0, stream>>>(A, B, C);

    CUDA_CHECK(cudaGetLastError());
}





// CPU reference 
void cpu_matmul(
    const std::vector<half>& A,
    const std::vector<half>& B,
    std::vector<float>& C
)
{
    for(int row = 0; row < M; row++)
    {
        for(int col = 0; col < N; col++)
        {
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

                sum = std::fma(
                    a,
                    b,
                    sum
                );
            }

            C[row * N + col] = sum;
        }
    }
}






// Initialization
void initialize_inputs(
    std::vector<half>& A,
    std::vector<half>& B
)
{
    for(int i = 0; i < M * K; i++)
    {
        const float value =
            ((i % 17) - 8) * 0.1f;

        A[i] = __float2half_rn(value);
    }


    for(int i = 0; i < K * N; i++)
    {
        const float value =
            (((i + 3) % 19) - 9) * 0.1f;

        B[i] = __float2half_rn(value);
    }
}








// ============================================================
// Correctness Verification
// ============================================================

bool verify_results(
    const std::vector<float>& reference,
    const std::vector<float>& result
)
{
    constexpr double ATOL = 1e-4;

    constexpr double RTOL = 1e-4;


    double total_error = 0.0;

    double max_error = 0.0;

    int mismatch_count = 0;


    for(int i = 0; i < M * N; i++)
    {
        const double expected = reference[i];

        const double actual = result[i];


        if(!std::isfinite(expected) ||
           !std::isfinite(actual))
        {
            mismatch_count++;
            continue;
        }


        const double error =
            std::abs(expected - actual);


        total_error += error;

        max_error =
            std::max(max_error, error);


        const double tolerance =
            ATOL + RTOL * std::abs(expected);


        if(error > tolerance)
            mismatch_count++;
    }


    std::cout
        << "\n===== Correctness =====\n"

        << std::scientific
        << std::setprecision(8)

        << "MAE: "
        << total_error / (M * N)
        << '\n'

        << "Maximum Error: "
        << max_error
        << '\n'

        << "Mismatch Count: "
        << mismatch_count
        << '\n'

        << "Result: "
        << (mismatch_count == 0 ? "PASS" : "FAIL")
        << '\n';


    return mismatch_count == 0;
}








// ============================================================
// Print Top-Left Matrix Corner
// ============================================================

void print_matrix_corner(
    const std::vector<float>& matrix,
    const char* name
)
{
    std::cout
        << "\n===== "
        << name
        << " (Top-Left 4 x 4) =====\n";


    std::cout
        << std::fixed
        << std::setprecision(6);


    for(int row = 0; row < 4; row++)
    {
        for(int col = 0; col < 4; col++)
        {
            std::cout
                << std::setw(13)
                << matrix[row * N + col];
        }

        std::cout << '\n';
    }
}







int main(){


    // GPU information
    int device = 0;

    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};

    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));




    std::cout
        << "========================================\n"
        << "Single Warp Tensor Core GEMM\n"
        << "========================================\n"

        << "GPU: "
        << prop.name
        << '\n'

        << "Compute Capability: "
        << prop.major
        << "."
        << prop.minor
        << '\n'

        << "M: " << M << '\n'
        << "N: " << N << '\n'
        << "K: " << K << '\n'

        << "Input Type: FP16\n"

        << "Accumulator Type: FP32\n"

        << "Threads: "
        << WARP_SIZE
        << '\n';


    if(prop.majot < 7){                 // prop consisted by two parts, major and minor, responding to the version.

        std::cerr
            << "This GPU does not support "
            << "the required WMMA operations.\n";

        return EXIT_FAILURE;
    }   




    // Host Buffers
    std::vector<half> h_A(M * K);

    std::vector<half> h_B(K * N);

    std::vector<float> h_C_gpu(M * N);

    std::vector<float> h_C_cpu(M * N);




    initialize_inputs(h_A, h_B);


    cpu_matmul(h_A, h_B, h_C_cpu);




    // --------------------------------------------------------
    // 4. Device Buffers
    // --------------------------------------------------------

    half* d_A = nullptr;

    half* d_B = nullptr;

    float* d_C = nullptr;


    const std::size_t bytes_A =
        M * K * sizeof(half);

    const std::size_t bytes_B =
        K * N * sizeof(half);

    const std::size_t bytes_C =
        M * N * sizeof(float);


    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));

    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));

    CUDA_CHECK(cudaMalloc(&d_C, bytes_C));






    // --------------------------------------------------------
    // 5. Host to Device
    // --------------------------------------------------------

    CUDA_CHECK(
        cudaMemcpy(
            d_A,
            h_A.data(),
            bytes_A,
            cudaMemcpyHostToDevice
        )
    );


    CUDA_CHECK(
        cudaMemcpy(
            d_B,
            h_B.data(),
            bytes_B,
            cudaMemcpyHostToDevice
        )
    );





    // Launch tensor core kernel
    cuda_wmma_basic(d_A, d_B, d_C);


    CUDA_CHECK(cudaDeviceSynchronize());






    // Device to Host
    CUDA_CHECK(
        cudaMemcpy(
            h_C_gpu.data(),
            d_C,
            bytes_C,
            cudaMemcpyDeviceToHost
        )
    );




        // --------------------------------------------------------
    // 8. Print and Verify
    // --------------------------------------------------------

    print_matrix_corner(
        h_C_cpu,
        "CPU Reference"
    );


    print_matrix_corner(
        h_C_gpu,
        "Tensor Core Result"
    );


    const bool passed =
        verify_results(
            h_C_cpu,
            h_C_gpu
        );


    // --------------------------------------------------------
    // 9. Release Device Memory
    // --------------------------------------------------------

    CUDA_CHECK(cudaFree(d_A));

    CUDA_CHECK(cudaFree(d_B));

    CUDA_CHECK(cudaFree(d_C));


    return passed
        ? EXIT_SUCCESS
        : EXIT_FAILURE;





}





