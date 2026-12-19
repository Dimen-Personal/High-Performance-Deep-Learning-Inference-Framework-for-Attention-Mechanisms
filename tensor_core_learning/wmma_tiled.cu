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

constexpr int WARPS_PER_BLOCK = WARPS_M * WARPS_N;

constexpr int BLOCK_SIZE = WARP_SIZE * WARPS_PER_BLOCK;

// 每个CTA包含四个2*2的warp, M代表行数，N代表列数
constexpr int BLOCK_TILE_M = WARPS_M * WMMA_M;
constexpr int BLOCK_TILE_N = WARPS_N * WMMA_N;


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
    const int tile_row = blockIdx.y * BLOCK_TILE_M + warp_m * WMMA_M;
    const int tile_col = blockIdx.x * BLOCK_TILE_N + warp_n * WMMA_N;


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






    // k-Dimension Tiling  config: based on different problem size to have a better kkernel.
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
    cudaStream_t stream = 0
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






// Correctness Verification
// ============================================================
// Correctness Verification
// ============================================================

bool verify_results(
    const std::vector<float>& reference,
    const std::vector<float>& result,
    const std::string& name
)
{
    constexpr double ATOL = 1e-4;
    constexpr double RTOL = 1e-4;

    double total_error = 0.0;
    double max_error = 0.0;

    std::size_t mismatch_count = 0;


    for(std::size_t i = 0;
        i < reference.size();
        i++)
    {
        double expected = reference[i];
        double actual = result[i];


        if(!std::isfinite(expected) ||
           !std::isfinite(actual))
        {
            mismatch_count++;
            continue;
        }


        double error =
            std::abs(expected - actual);


        total_error += error;

        max_error =
            std::max(max_error, error);


        double tolerance =
            ATOL + RTOL * std::abs(expected);


        if(error > tolerance)
            mismatch_count++;
    }


    std::cout
        << "\n===== " << name << " =====\n"
        << std::scientific
        << std::setprecision(8)

        << "MAE: "
        << total_error / reference.size()
        << '\n'

        << "Maximum Error: "
        << max_error
        << '\n'

        << "Mismatch Count: "
        << mismatch_count
        << '\n'

        << "Result: "
        << (mismatch_count == 0
            ? "PASS" : "FAIL")
        << '\n';


    return mismatch_count == 0;
}






// ============================================================
// CUDA Event Benchmark
// ============================================================

template<typename LaunchFunction>
float benchmark_kernel(
    LaunchFunction launch
)
{
    for(int i = 0; i < WARMUP_RUNS; i++)
        launch();


    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());


    cudaEvent_t start;
    cudaEvent_t stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));


    CUDA_CHECK(cudaEventRecord(start));


    for(int i = 0; i < BENCHMARK_RUNS; i++)
        launch();


    CUDA_CHECK(cudaEventRecord(stop));

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventSynchronize(stop));


    float elapsed_ms = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(
            &elapsed_ms,
            start,
            stop
        )
    );


    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));


    return elapsed_ms / BENCHMARK_RUNS;
}


// ============================================================
// Print Matrix Corner
// ============================================================

void print_matrix_corner(
    const std::vector<float>& C,
    int N,
    const std::string& name
)
{
    std::cout
        << "\n===== "
        << name
        << " (Top-Left 4 x 4) =====\n"

        << std::fixed
        << std::setprecision(6);


    for(int row = 0; row < 4; row++)
    {
        for(int col = 0; col < 4; col++)
        {
            std::cout
                << std::setw(13)
                << C[row * N + col];
        }

        std::cout << '\n';
    }
}






// Main
int main(int argc, char** argv){
    int M = 64;
    int N = 64;
    int K = 64;


    // Matrix Dimensions
    if(argc == 2)
        M = N = K = std::stoi(argv[1]);
    else if(argc == 4){
        M = std::stoi(argv[1]);    // string to int
        N = std::stoi(argv[2]);
        K = std::stoi(argv[3]);
    }
    else if(argc != 1){
        std::cerr
            << "Usage: "
            << argv[0]
            << " [size] or [M N K]\n";

        return EXIT_FAILURE;

    }


    if(M <= 0 || N <= 0 || K <= 0 ||
       M > 4096 || N > 4096 || K > 4096 ||
       M % WMMA_M != 0 ||
       N % WMMA_N != 0 ||
       K % WMMA_K != 0)
    {
        std::cerr
            << "M, N and K must be positive "
            << "multiples of 16, at most 4096.\n";

        return EXIT_FAILURE;
    }





    // --------------------------------------------------------
    // 2. GPU Information
    // --------------------------------------------------------

    int device = 0;

    CUDA_CHECK(cudaGetDevice(&device));

    cudaDeviceProp prop{};

    CUDA_CHECK(
        cudaGetDeviceProperties(
            &prop, device
        )
    );


    if(prop.major < 7)
    {
        std::cerr
            << "WMMA is not supported.\n";

        return EXIT_FAILURE;
    }


    const int grid_x =
        (N + BLOCK_TILE_N - 1)
        / BLOCK_TILE_N;

    const int grid_y =
        (M + BLOCK_TILE_M - 1)
        / BLOCK_TILE_M;


    std::cout
        << "========================================\n"
        << "Tiled Tensor Core GEMM\n"
        << "========================================\n"

        << "GPU: " << prop.name << '\n'

        << "M: " << M << '\n'
        << "N: " << N << '\n'
        << "K: " << K << '\n'

        << "WMMA Tile: 16 x 16 x 16\n"
        << "Block Tile: 32 x 32\n"

        << "Warps per Block: "
        << WARPS_PER_BLOCK << '\n'

        << "Threads per Block: "
        << BLOCK_SIZE << '\n'

        << "Grid: "
        << grid_x << " x " << grid_y << '\n'

        << "Total CTAs: "
        << grid_x * grid_y << '\n'

        << "K Iterations per Active Warp: "
        << K / WMMA_K << '\n';





    
    
    // Host Buffers
    const std::size_t size_A = static_cast<std::size_t>(M) * K;
    const std::size_t size_B = static_cast<std::size_t>(K) * N;
    const std::size_t size_C = static_cast<std::size_t>(M) * N;

    std::vector<half> h_A(size_A);
    std::vector<half> h_B(size_B);

    std::vector<float> h_tensor(size_C);
    std::vector<float> h_cuda(size_C);

    initialize_inputs(h_A, h_B);









    // Device Buffers
    half* d_A = nullptr;
    half* d_B = nullptr;

    float* d_tensor = nullptr;
    float* d_cuda = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, size_A * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, size_B * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_tensor, size_C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cuda, size_C * sizeof(float)));







    // Host to Device
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_A * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_B * sizeof(half), cudaMemcpyHostToDevice));







    // Launch Functions
    auto launch_tensor = [&](){
        cuda_wmma_tiled(d_A, d_B, d_tensor, M, N, K);
    };

    auto launch_cuda = [&](){
        cuda_core_matmul(d_A, d_B, d_cuda, M, N, K);
    };






    // Benchmark
    float cuda_ms = benchmark_kernel(launch_cuda);
    float tensor_ms = benchmark_kernel(launch_tensor);

    const double flops = 2.0 * M * N * K;

    const double cuda_gflops = flops / (cuda_ms * 1e6);

    const double tensor_gflops = flops / (tensor_ms * 1e6);


    std::cout
        << "\n===== Performance =====\n"
        << std::fixed
        << std::setprecision(6)

        << "CUDA Core: "
        << cuda_ms << " ms\n"

        << "Tensor Core: "
        << tensor_ms << " ms\n"

        << "Speedup: "
        << cuda_ms / tensor_ms << " x\n"

        << "CUDA Core GFLOPS: "
        << cuda_gflops << '\n'

        << "Tensor Core GFLOPS: "
        << tensor_gflops << '\n';







    // --------------------------------------------------------
    // 8. Device to Host
    // --------------------------------------------------------

    CUDA_CHECK(
        cudaMemcpy(
            h_tensor.data(),
            d_tensor,
            size_C * sizeof(float),
            cudaMemcpyDeviceToHost
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            h_cuda.data(),
            d_cuda,
            size_C * sizeof(float),
            cudaMemcpyDeviceToHost
        )
    );












    // --------------------------------------------------------
    // 9. Correctness Verification
    // --------------------------------------------------------

    bool passed =
        verify_results(
            h_cuda,
            h_tensor,
            "Tensor Core vs CUDA Core"
        );


    // CPU reference for small matrices.
    // Avoid expensive CPU GEMM for large benchmarks.

    if(M <= 128 && N <= 128 && K <= 128)
    {
        std::vector<float> h_cpu(size_C);

        cpu_matmul(
            h_A, h_B, h_cpu,
            M, N, K
        );


        print_matrix_corner(
            h_cpu, N,
            "CPU Reference"
        );

        print_matrix_corner(
            h_tensor, N,
            "Tensor Core Output"
        );


        bool cuda_passed =
            verify_results(
                h_cpu,
                h_cuda,
                "CUDA Core vs CPU"
            );


        bool tensor_passed =
            verify_results(
                h_cpu,
                h_tensor,
                "Tensor Core vs CPU"
            );


        passed =
            passed
            && cuda_passed
            && tensor_passed;
    }


    // --------------------------------------------------------
    // 10. Free Device Memory
    // --------------------------------------------------------

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_tensor));
    CUDA_CHECK(cudaFree(d_cuda));


    std::cout
        << "\nFinal Result: "
        << (passed ? "PASS" : "FAIL")
        << '\n';


    return passed
        ? EXIT_SUCCESS
        : EXIT_FAILURE;

    
    
}





