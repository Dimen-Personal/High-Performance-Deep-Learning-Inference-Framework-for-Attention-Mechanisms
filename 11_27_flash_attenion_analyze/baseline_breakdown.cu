#include "cuda/cuda_ops.cuh"
#include "cuda/flash_attention.cuh"

#include <cuda_runtime.h>

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <random>
#include <limits>
#include <cstddef>



// Parameters
constexpr int HEAD_DIM = 64;
constexpr int WARMUP_RUNS = 10;
constexpr int BENCHMARK_RUNS = 100;
constexpr double ATOL = 1e-5;
constexpr double RTOL = 1e-4;



// 注意宏的定义就是代码替换，叫做宏展开
#define CUDA_CHECK(call)                                                \
    do{                                                 \
        cudaError_t error = (call);   \
                                   \                                                                        
        if(error != cudaSuccess)                \
            throw std::runtime_error(               \
                std::string(#call) + ": " + cudaGetErrorString(error)   \
            );           \
    } while(false)              





// GPU Memory

class DeviceBuffer
{
public:

    // explict 严格遵循 DeviceBuffer(1024)的这种形式，不允许隐式的表达，比如 DeviceBuffer = 1024这样把1024 转化为对象的
    explicit DeviceBuffer(std::size_t elements)
    {
        CUDA_CHECK(
            cudaMalloc(
                reinterpret_cast<void**>(&ptr),
                elements * sizeof(float)
            )
        );
    }

    ~DeviceBuffer()
    {
        if(ptr != nullptr)
            cudaFree(ptr);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;

    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* data() const
    {
        return ptr;
    }

private:

    float* ptr = nullptr;
};





// CUDA Stream

class Stream
{
public:

    Stream()
    {
        CUDA_CHECK(cudaStreamCreate(&stream));
    }

    ~Stream()
    {
        cudaStreamDestroy(stream);
    }

    Stream(const Stream&) = delete;    // 禁止拷贝

    Stream& operator=(const Stream&) = delete;   // 禁止赋值

    cudaStream_t get() const
    {
        return stream;
    }

private:

    cudaStream_t stream{};
};







// CUDA Event

class Event
{
public:

    Event()
    {
        CUDA_CHECK(cudaEventCreate(&event));
    }

    ~Event()
    {
        cudaEventDestroy(event);
    }

    Event(const Event&) = delete;

    Event& operator=(const Event&) = delete;

    cudaEvent_t get() const
    {
        return event;
    }

private:

    cudaEvent_t event{};
};





// ============================================================
// Part 4 - Input Initialization
// ============================================================

void initialize_input(
    std::vector<float>& data,
    int seed
)
{
    for(std::size_t i = 0; i < data.size(); i++)
    {
        data[i] =
            ((static_cast<int>(i) + seed) % 101 - 50)
            * 0.01f;
    }
}


void initialize_random_input(
    std::vector<float>& data,
    unsigned int seed
)
{
    std::mt19937 generator(seed);

    std::uniform_real_distribution<float>
        distribution(-1.0f, 1.0f);

    for(float& value : data)
    {
        value = distribution(generator);
    }
}







// ============================================================
// Part 5 - CUDA Event Timing
// ============================================================

template<typename LaunchFunction>     // template 构建一个基本的函数逻辑模版
float benchmark_kernel(
    LaunchFunction launch,
    cudaStream_t stream
)
{
    // --------------------------------------------------------
    // Warmup
    // --------------------------------------------------------

    for(int i = 0; i < WARMUP_RUNS; i++)
    {
        launch();
    }

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaStreamSynchronize(stream));


    // --------------------------------------------------------
    // Create CUDA Events
    // --------------------------------------------------------

    Event start;

    Event stop;


    // --------------------------------------------------------
    // Start Timing
    // --------------------------------------------------------

    CUDA_CHECK(
        cudaEventRecord(start.get(), stream)
    );


    // --------------------------------------------------------
    // Benchmark
    // --------------------------------------------------------

    for(int i = 0; i < BENCHMARK_RUNS; i++)
    {
        launch();
    }


    // --------------------------------------------------------
    // Stop Timing
    // --------------------------------------------------------

    CUDA_CHECK(
        cudaEventRecord(stop.get(), stream)
    );

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(
        cudaEventSynchronize(stop.get())
    );


    // --------------------------------------------------------
    // Calculate Average Latency
    // --------------------------------------------------------

    float total_ms = 0.0f;

    CUDA_CHECK(
        cudaEventElapsedTime(
            &total_ms,
            start.get(),
            stop.get()
        )
    );

    return total_ms / BENCHMARK_RUNS;
}








// ============================================================
// Part 6 - Correctness Verification
// ============================================================

struct ErrorResult
{
    double mae = 0.0;

    double max_error = 0.0;

    bool passed = true;
};








ErrorResult verify_correctness(
    const float* baseline,
    const float* multiquery,
    std::size_t elements
)
{
    ErrorResult result;

    std::vector<float> h_baseline(elements);

    std::vector<float> h_multiquery(elements);

    const std::size_t bytes =
        elements * sizeof(float);


    CUDA_CHECK(
        cudaMemcpy(
            h_baseline.data(),
            baseline,
            bytes,
            cudaMemcpyDeviceToHost
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            h_multiquery.data(),
            multiquery,
            bytes,
            cudaMemcpyDeviceToHost
        )
    );


    double total_error = 0.0;


    for(std::size_t i = 0; i < elements; i++)
    {
        const double expected = h_baseline[i];

        const double actual = h_multiquery[i];


        // Reject NaN and Infinity

        if(!std::isfinite(expected) ||
           !std::isfinite(actual))
        {
            result.mae =
                std::numeric_limits<double>::infinity();

            result.max_error = result.mae;

            result.passed = false;

            return result;
        }


        // Calculate Absolute Error

        const double error =
            std::abs(expected - actual);

        total_error += error;

        result.max_error =
            std::max(result.max_error, error);


        // Check Absolute + Relative Tolerance

        const double tolerance =
            ATOL + RTOL * std::abs(expected);

        if(error > tolerance)
        {
            result.passed = false;
        }
    }


    result.mae = total_error / elements;

    return result;
}









// ============================================================
// Part 7 - Benchmark Implementation
// ============================================================

struct BenchmarkResult
{
    int seq_len = 0;

    float qk_ms = 0.0f;

    float softmax_ms = 0.0f;

    float pv_ms = 0.0f;

    float baseline_ms = 0.0f;

    float multiquery_ms = 0.0f;

    ErrorResult deterministic_error;

    ErrorResult random_error;
};










BenchmarkResult run_benchmark(int seq_len)
{
    BenchmarkResult result;

    result.seq_len = seq_len;


    // --------------------------------------------------------
    // 1. Calculate Tensor Sizes
    // --------------------------------------------------------

    const std::size_t qkv_elements =
        static_cast<std::size_t>(seq_len)
        * HEAD_DIM;

    const std::size_t attention_elements =
        static_cast<std::size_t>(seq_len)
        * seq_len;

    const std::size_t qkv_bytes =
        qkv_elements * sizeof(float);


    // --------------------------------------------------------
    // 2. Host Input Buffers
    // --------------------------------------------------------

    std::vector<float> h_Q(qkv_elements);

    std::vector<float> h_K(qkv_elements);

    std::vector<float> h_V(qkv_elements);


    initialize_input(h_Q, 1);

    initialize_input(h_K, 17);

    initialize_input(h_V, 37);


    // --------------------------------------------------------
    // 3. Device Buffers
    // --------------------------------------------------------

    DeviceBuffer d_Q(qkv_elements);

    DeviceBuffer d_K(qkv_elements);

    DeviceBuffer d_V(qkv_elements);

    DeviceBuffer d_scores(attention_elements);

    DeviceBuffer d_weights(attention_elements);

    DeviceBuffer d_baseline_output(qkv_elements);

    DeviceBuffer d_multiquery_output(qkv_elements);


    // --------------------------------------------------------
    // 4. Copy Inputs to GPU
    // --------------------------------------------------------

    auto copy_inputs = [&]()
    {
        CUDA_CHECK(
            cudaMemcpy(
                d_Q.data(),
                h_Q.data(),
                qkv_bytes,
                cudaMemcpyHostToDevice
            )
        );

        CUDA_CHECK(
            cudaMemcpy(
                d_K.data(),
                h_K.data(),
                qkv_bytes,
                cudaMemcpyHostToDevice
            )
        );

        CUDA_CHECK(
            cudaMemcpy(
                d_V.data(),
                h_V.data(),
                qkv_bytes,
                cudaMemcpyHostToDevice
            )
        );
    };


    copy_inputs();


    // --------------------------------------------------------
    // 5. Create CUDA Stream
    // --------------------------------------------------------

    Stream stream_owner;

    cudaStream_t stream = stream_owner.get();


    // --------------------------------------------------------
    // 6. Define QK Kernel Launch
    // --------------------------------------------------------

    auto launch_qk = [&]()
    {
        cuda_attention_scores(
            d_Q.data(),
            d_K.data(),
            d_scores.data(),
            seq_len,
            HEAD_DIM,
            stream
        );
    };


    // --------------------------------------------------------
    // 7. Define Softmax Kernel Launch
    // --------------------------------------------------------

    auto launch_softmax = [&]()
    {
        cuda_attention_softmax(
            d_scores.data(),
            d_weights.data(),
            seq_len,
            stream
        );
    };


    // --------------------------------------------------------
    // 8. Define PV Kernel Launch
    // --------------------------------------------------------

    auto launch_pv = [&]()
    {
        cuda_matmul(
            d_weights.data(),
            d_V.data(),
            d_baseline_output.data(),
            seq_len,
            seq_len,
            HEAD_DIM,
            stream
        );
    };


    // --------------------------------------------------------
    // 9. Define Complete Baseline
    // --------------------------------------------------------

    auto launch_baseline = [&]()
    {
        launch_qk();

        launch_softmax();

        launch_pv();
    };


    // --------------------------------------------------------
    // 10. Define MultiQuery Flash Attention
    // --------------------------------------------------------

    auto launch_multiquery = [&]()
    {
        cuda_flash_attention_multiquery_optimized(
            d_Q.data(),
            d_K.data(),
            d_V.data(),
            d_multiquery_output.data(),
            seq_len,
            HEAD_DIM,
            stream
        );
    };


    // --------------------------------------------------------
    // 11. Independent Kernel Benchmark
    // --------------------------------------------------------

    result.qk_ms =
        benchmark_kernel(
            launch_qk,
            stream
        );


    result.softmax_ms =
        benchmark_kernel(
            launch_softmax,
            stream
        );


    result.pv_ms =
        benchmark_kernel(
            launch_pv,
            stream
        );


    // --------------------------------------------------------
    // 12. End-to-End Benchmark
    // --------------------------------------------------------

    result.baseline_ms =
        benchmark_kernel(
            launch_baseline,
            stream
        );


    result.multiquery_ms =
        benchmark_kernel(
            launch_multiquery,
            stream
        );


    // --------------------------------------------------------
    // 13. Deterministic Input Correctness
    // --------------------------------------------------------

    CUDA_CHECK(cudaStreamSynchronize(stream));

    result.deterministic_error =
        verify_correctness(
            d_baseline_output.data(),
            d_multiquery_output.data(),
            qkv_elements
        );


    // --------------------------------------------------------
    // 14. Random Input Correctness
    // --------------------------------------------------------

    initialize_random_input(h_Q, 1234);

    initialize_random_input(h_K, 5678);

    initialize_random_input(h_V, 9012);


    copy_inputs();


    launch_baseline();

    launch_multiquery();


    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaStreamSynchronize(stream));


    result.random_error =
        verify_correctness(
            d_baseline_output.data(),
            d_multiquery_output.data(),
            qkv_elements
        );


    return result;
}


// ============================================================
// Part 8 - Print Results
// ============================================================

void print_latency_results(
    const std::vector<BenchmarkResult>& results
)
{
    std::cout
        << "\n===== Latency Results (ms) =====\n\n"
        << std::left
        << std::setw(10) << "SeqLen"
        << std::setw(14) << "QK"
        << std::setw(14) << "Softmax"
        << std::setw(14) << "PV"
        << std::setw(14) << "StageSum"
        << std::setw(14) << "Baseline"
        << std::setw(14) << "MultiQuery"
        << std::setw(12) << "Speedup"
        << '\n'
        << std::string(106, '-')
        << '\n'
        << std::fixed
        << std::setprecision(6);


    for(const auto& r : results)
    {
        const float stage_sum =
            r.qk_ms
            + r.softmax_ms
            + r.pv_ms;

        const float speedup =
            r.baseline_ms / r.multiquery_ms;


        std::cout
            << std::setw(10) << r.seq_len
            << std::setw(14) << r.qk_ms
            << std::setw(14) << r.softmax_ms
            << std::setw(14) << r.pv_ms
            << std::setw(14) << stage_sum
            << std::setw(14) << r.baseline_ms
            << std::setw(14) << r.multiquery_ms
            << std::setw(12) << speedup
            << '\n';
    }
}


void print_stage_breakdown(
    const std::vector<BenchmarkResult>& results
)
{
    std::cout
        << "\n===== Baseline Stage Breakdown (%) =====\n\n"
        << std::left
        << std::setw(10) << "SeqLen"
        << std::setw(14) << "QK"
        << std::setw(14) << "Softmax"
        << std::setw(14) << "PV"
        << std::setw(14) << "MatMul Total"
        << std::setw(16) << "Pipeline Delta"
        << '\n'
        << std::string(82, '-')
        << '\n'
        << std::fixed
        << std::setprecision(2);


    for(const auto& r : results)
    {
        const double sum =
            r.qk_ms
            + r.softmax_ms
            + r.pv_ms;

        const double qk_ratio =
            100.0 * r.qk_ms / sum;

        const double softmax_ratio =
            100.0 * r.softmax_ms / sum;

        const double pv_ratio =
            100.0 * r.pv_ms / sum;

        const double matmul_ratio =
            qk_ratio + pv_ratio;

        const double pipeline_delta =
            100.0 * (r.baseline_ms - sum) / sum;


        std::cout
            << std::setw(10) << r.seq_len
            << std::setw(14) << qk_ratio
            << std::setw(14) << softmax_ratio
            << std::setw(14) << pv_ratio
            << std::setw(14) << matmul_ratio
            << std::setw(16) << pipeline_delta
            << '\n';
    }
}


void print_correctness_results(
    const std::vector<BenchmarkResult>& results
)
{
    std::cout
        << "\n===== Correctness Results =====\n\n"
        << std::left
        << std::setw(10) << "SeqLen"
        << std::setw(18) << "MAE"
        << std::setw(18) << "MaxError"
        << std::setw(12) << "Result"
        << std::setw(18) << "RandomMAE"
        << std::setw(18) << "RandomMax"
        << std::setw(12) << "Random"
        << '\n'
        << std::string(106, '-')
        << '\n'
        << std::scientific
        << std::setprecision(6);


    for(const auto& r : results)
    {
        std::cout
            << std::setw(10) << r.seq_len

            << std::setw(18)
            << r.deterministic_error.mae

            << std::setw(18)
            << r.deterministic_error.max_error

            << std::setw(12)
            << (r.deterministic_error.passed
                ? "PASS" : "FAIL")

            << std::setw(18)
            << r.random_error.mae

            << std::setw(18)
            << r.random_error.max_error

            << std::setw(12)
            << (r.random_error.passed
                ? "PASS" : "FAIL")

            << '\n';
    }
}


// ============================================================
// Main
// ============================================================

int main(int argc, char** argv)
{
    try
    {
        std::vector<int> sequence_lengths =
        {
            128,
            256,
            512,
            1024,
            2048,
            4096,
            8192
        };


        // Optional Sequence Length Arguments

        if(argc > 1)
        {
            sequence_lengths.clear();

            for(int i = 1; i < argc; i++)
            {
                const int seq_len =
                    std::stoi(argv[i]);

                if(seq_len <= 0 || seq_len > 16384)
                {
                    throw std::invalid_argument(
                        "Invalid sequence length."
                    );
                }

                sequence_lengths.push_back(seq_len);
            }
        }


        std::vector<BenchmarkResult> results;


        std::cout
            << "========================================\n"
            << "Baseline Attention Breakdown Benchmark\n"
            << "========================================\n"
            << "Head Dimension: " << HEAD_DIM << '\n'
            << "Warmup Runs: " << WARMUP_RUNS << '\n'
            << "Benchmark Runs: " << BENCHMARK_RUNS << '\n';


        for(int seq_len : sequence_lengths)
        {
            std::cout
                << "\nRunning seq_len = "
                << seq_len
                << "..."
                << std::endl;

            results.push_back(
                run_benchmark(seq_len)
            );
        }


        print_latency_results(results);

        print_stage_breakdown(results);

        print_correctness_results(results);


        for(const auto& r : results)
        {
            if(!r.deterministic_error.passed ||
               !r.random_error.passed)
            {
                std::cerr
                    << "\nCorrectness verification failed.\n";

                return 1;
            }
        }


        std::cout
            << "\nALL CORRECTNESS TESTS PASSED.\n";

        return 0;
    }

    catch(const std::exception& exception)
    {
        std::cerr
            << "Benchmark Error: "
            << exception.what()
            << '\n';

        return 1;
    }
}



