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


