
#include "cuda/flash_attention.cuh"

#include "multiquery_profile.cuh"

#include <cuda_runtime.h>

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <cstddef>


// ============================================================
// Configuration
// ============================================================

constexpr int HEAD_DIM = 64;

constexpr int WARMUP_RUNS = 10;

constexpr int BENCHMARK_RUNS = 100;

constexpr double ATOL = 1e-5;

constexpr double RTOL = 1e-4;


const char* STAGE_NAMES[PROFILE_STAGE_COUNT] =
{
    "Load Q",
    "Q Barrier",
    "Load KV",
    "KV Barrier",
    "QK",
    "Softmax",
    "PV",
    "Online Update",
    "Tile Barrier",
    "Output"
};


// ============================================================
// Error Checking
// ============================================================

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t error = (call);                           \
        if(error != cudaSuccess) {                            \
            throw std::runtime_error(                         \
                std::string(#call) + ": " +                   \
                cudaGetErrorString(error));                   \
        }                                                     \
    } while(false)


// ============================================================
// Generic Device Buffer
// ============================================================

template<typename T>
class DeviceBuffer
{
public:

    explicit DeviceBuffer(std::size_t elements)
    {
        CUDA_CHECK(
            cudaMalloc(
                reinterpret_cast<void**>(&ptr),
                elements * sizeof(T)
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

    T* data() const
    {
        return ptr;
    }

private:

    T* ptr = nullptr;
};


// ============================================================
// CUDA Stream
// ============================================================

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

    Stream(const Stream&) = delete;

    Stream& operator=(const Stream&) = delete;

    cudaStream_t get() const
    {
        return stream;
    }

private:

    cudaStream_t stream{};
};


// ============================================================
// CUDA Event
// ============================================================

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
// Initialize Inputs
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


// ============================================================
// CUDA Event Timing
// ============================================================

template<typename LaunchFunction>
float benchmark_kernel(
    LaunchFunction launch,
    cudaStream_t stream
)
{
    for(int i = 0; i < WARMUP_RUNS; i++)
        launch();


    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaStreamSynchronize(stream));


    Event start;

    Event stop;


    CUDA_CHECK(
        cudaEventRecord(start.get(), stream)
    );


    for(int i = 0; i < BENCHMARK_RUNS; i++)
        launch();


    CUDA_CHECK(
        cudaEventRecord(stop.get(), stream)
    );

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(
        cudaEventSynchronize(stop.get())
    );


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
// Correctness Verification
// ============================================================

bool verify_correctness(
    const std::vector<float>& original,
    const std::vector<float>& profiled
)
{
    if(original.size() != profiled.size())
        return false;


    double total_error = 0.0;

    double max_error = 0.0;

    bool passed = true;


    for(std::size_t i = 0; i < original.size(); i++)
    {
        const double expected = original[i];

        const double actual = profiled[i];


        if(!std::isfinite(expected) ||
           !std::isfinite(actual))
        {
            std::cout
                << "Non-finite output detected.\n";

            return false;
        }


        const double error =
            std::abs(expected - actual);

        total_error += error;

        max_error =
            std::max(max_error, error);


        if(error >
           ATOL + RTOL * std::abs(expected))
        {
            passed = false;
        }
    }


    std::cout
        << "\n===== Correctness =====\n"
        << std::scientific
        << std::setprecision(8)
        << "MAE: "
        << total_error / original.size()
        << '\n'
        << "Max Error: "
        << max_error
        << '\n'
        << "Result: "
        << (passed ? "PASS" : "FAIL")
        << '\n';


    return passed;
}


// ============================================================
// Aggregate Profiling Data
// ============================================================

void print_profile_summary(
    const std::vector<WarpProfile>& profiles
)
{
    unsigned long long stage_sums[
        PROFILE_STAGE_COUNT
    ] = {0};


    unsigned long long total_cycles = 0;

    unsigned long long total_tiles = 0;

    unsigned long long total_valid_keys = 0;

    unsigned long long max_warp_cycles = 0;

    std::size_t active_warps = 0;


    for(const auto& record : profiles)
    {
        if(!record.query_active)
            continue;


        active_warps++;


        total_cycles +=
            record.total_cycles;

        total_tiles +=
            record.tile_count;

        total_valid_keys +=
            record.valid_key_count;


        max_warp_cycles =
            std::max(
                max_warp_cycles,
                record.total_cycles
            );


        for(
            int stage = 0;
            stage < PROFILE_STAGE_COUNT;
            stage++
        )
        {
            stage_sums[stage] +=
                record.cycles[stage];
        }
    }


    unsigned long long recorded_cycles = 0;


    for(
        int stage = 0;
        stage < PROFILE_STAGE_COUNT;
        stage++
    )
    {
        recorded_cycles += stage_sums[stage];
    }


    if(active_warps == 0 ||
       total_cycles == 0 ||
       total_tiles == 0)
    {
        throw std::runtime_error(
            "Invalid profiling data."
        );
    }


    // --------------------------------------------------------
    // Main Breakdown
    // --------------------------------------------------------

    std::cout
        << "\n===== Warp Stage Breakdown =====\n\n"
        << std::left
        << std::setw(20) << "Stage"
        << std::setw(20) << "SumCycles"
        << std::setw(20) << "Avg/Warp"
        << std::setw(20) << "Ratio(%)"
        << '\n'
        << std::string(80, '-')
        << '\n';


    for(
        int stage = 0;
        stage < PROFILE_STAGE_COUNT;
        stage++
    )
    {
        const double avg_per_warp =
            static_cast<double>(
                stage_sums[stage]
            ) / active_warps;


        const double ratio =
            100.0 * stage_sums[stage]
            / total_cycles;


        std::cout
            << std::setw(20)
            << STAGE_NAMES[stage]

            << std::setw(20)
            << stage_sums[stage]

            << std::fixed
            << std::setprecision(2)

            << std::setw(20)
            << avg_per_warp

            << std::setw(20)
            << ratio

            << '\n';
    }


    // --------------------------------------------------------
    // Residual
    // --------------------------------------------------------

    const double residual =
        static_cast<double>(total_cycles)
        - static_cast<double>(recorded_cycles);


    std::cout
        << std::setw(20)
        << "Residual"

        << std::setw(20)
        << residual

        << std::setw(20)
        << residual / active_warps

        << std::setw(20)
        << 100.0 * residual / total_cycles

        << '\n';


    // --------------------------------------------------------
    // Aggregate Results
    // --------------------------------------------------------

    std::cout
        << "\n===== Aggregate Results =====\n"

        << "Active Warps: "
        << active_warps
        << '\n'

        << "Total Warp Cycles: "
        << total_cycles
        << '\n'

        << "Recorded Stage Cycles: "
        << recorded_cycles
        << '\n'

        << "Average Warp Cycles: "
        << static_cast<double>(total_cycles)
           / active_warps
        << '\n'

        << "Maximum Warp Cycles: "
        << max_warp_cycles
        << '\n'

        << "Total Warp-Tile Iterations: "
        << total_tiles
        << '\n'

        << "Total Valid Query-Key Pairs: "
        << total_valid_keys
        << '\n';


    // --------------------------------------------------------
    // Normalized Per-Tile Data
    // --------------------------------------------------------

    std::cout
        << "\n===== Average Cycles per Warp-Tile =====\n\n"
        << std::left
        << std::setw(20) << "Stage"
        << std::setw(20) << "Cycles/Tile"
        << '\n'
        << std::string(40, '-')
        << '\n';


    for(
        int stage = PROFILE_LOAD_KV;
        stage <= PROFILE_TILE_BARRIER;
        stage++
    )
    {
        const double cycles_per_tile =
            static_cast<double>(
                stage_sums[stage]
            ) / total_tiles;


        std::cout
            << std::setw(20)
            << STAGE_NAMES[stage]

            << std::setw(20)
            << cycles_per_tile

            << '\n';
    }


    // --------------------------------------------------------
    // Normalized Compute Data
    // --------------------------------------------------------

    if(total_valid_keys > 0)
    {
        std::cout
            << "\n===== Cycles per Valid Query-Key Pair =====\n"

            << "QK: "
            << static_cast<double>(
                stage_sums[PROFILE_QK]
            ) / total_valid_keys
            << '\n'

            << "PV: "
            << static_cast<double>(
                stage_sums[PROFILE_PV]
            ) / total_valid_keys
            << '\n';
    }


    // --------------------------------------------------------
    // Grouped Stage Ratios
    // --------------------------------------------------------

    const unsigned long long load_region =
        stage_sums[PROFILE_LOAD_Q]
        + stage_sums[PROFILE_LOAD_KV];


    const unsigned long long barrier_region =
        stage_sums[PROFILE_Q_BARRIER]
        + stage_sums[PROFILE_KV_BARRIER]
        + stage_sums[PROFILE_TILE_BARRIER];


    const unsigned long long matmul_region =
        stage_sums[PROFILE_QK]
        + stage_sums[PROFILE_PV];


    std::cout
        << "\n===== Grouped Stage Ratios =====\n"

        << "Load Regions: "
        << 100.0 * load_region / total_cycles
        << "%\n"

        << "Barrier Regions: "
        << 100.0 * barrier_region / total_cycles
        << "%\n"

        << "QK + PV Regions: "
        << 100.0 * matmul_region / total_cycles
        << "%\n";
}


// ============================================================
// Export Per-Warp CSV
// ============================================================

void export_csv(
    const std::vector<WarpProfile>& profiles,
    int seq_len
)
{
    const std::string filename =
        "11_27_flash_attenion_analyze/"
        "multiquery_profile_"
        + std::to_string(seq_len)
        + ".csv";


    std::ofstream file(filename);


    if(!file)
    {
        throw std::runtime_error(
            "Cannot open CSV file: " + filename
        );
    }


    file
        << "block_id,"
        << "warp_id,"
        << "query_row,"
        << "query_active,"
        << "tile_count,"
        << "valid_key_count,"
        << "total_cycles";


    for(
        int stage = 0;
        stage < PROFILE_STAGE_COUNT;
        stage++
    )
    {
        file << ',' << STAGE_NAMES[stage];
    }


    file << '\n';


    for(const auto& record : profiles)
    {
        file
            << record.block_id << ','
            << record.warp_id << ','
            << record.query_row << ','
            << record.query_active << ','
            << record.tile_count << ','
            << record.valid_key_count << ','
            << record.total_cycles;


        for(
            int stage = 0;
            stage < PROFILE_STAGE_COUNT;
            stage++
        )
        {
            file << ',' << record.cycles[stage];
        }


        file << '\n';
    }


    std::cout
        << "\nCSV saved: "
        << filename
        << '\n';
}


// ============================================================
// Run Experiment
// ============================================================

bool run_experiment(int seq_len)
{
    std::cout
        << "\n========================================\n"
        << "Sequence Length: "
        << seq_len
        << "\n========================================\n";


    const std::size_t elements =
        static_cast<std::size_t>(seq_len)
        * HEAD_DIM;


    const std::size_t bytes =
        elements * sizeof(float);


    const std::size_t profile_count =
        multiquery_profile_count(seq_len);


    // --------------------------------------------------------
    // Host Buffers
    // --------------------------------------------------------

    std::vector<float> h_Q(elements);

    std::vector<float> h_K(elements);

    std::vector<float> h_V(elements);

    std::vector<float> h_original(elements);

    std::vector<float> h_profiled(elements);


    std::vector<WarpProfile>
        h_profiles(profile_count);


    initialize_input(h_Q, 1);

    initialize_input(h_K, 17);

    initialize_input(h_V, 37);


    // --------------------------------------------------------
    // Device Buffers
    // --------------------------------------------------------

    DeviceBuffer<float> d_Q(elements);

    DeviceBuffer<float> d_K(elements);

    DeviceBuffer<float> d_V(elements);

    DeviceBuffer<float> d_original(elements);

    DeviceBuffer<float> d_profiled(elements);


    DeviceBuffer<WarpProfile>
        d_profiles(profile_count);


    CUDA_CHECK(
        cudaMemcpy(
            d_Q.data(),
            h_Q.data(),
            bytes,
            cudaMemcpyHostToDevice
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            d_K.data(),
            h_K.data(),
            bytes,
            cudaMemcpyHostToDevice
        )
    );

    CUDA_CHECK(
        cudaMemcpy(
            d_V.data(),
            h_V.data(),
            bytes,
            cudaMemcpyHostToDevice
        )
    );


    Stream stream_owner;

    cudaStream_t stream = stream_owner.get();


    // --------------------------------------------------------
    // Original Kernel
    // --------------------------------------------------------

    auto launch_original = [&]()
    {
        cuda_flash_attention_multiquery_optimized(
            d_Q.data(),
            d_K.data(),
            d_V.data(),
            d_original.data(),
            seq_len,
            HEAD_DIM,
            stream
        );
    };


    // --------------------------------------------------------
    // Profiled Kernel
    // --------------------------------------------------------

    auto launch_profiled = [&]()
    {
        cuda_flash_attention_multiquery_profile(
            d_Q.data(),
            d_K.data(),
            d_V.data(),
            d_profiled.data(),
            seq_len,
            HEAD_DIM,
            d_profiles.data(),
            stream
        );
    };


    // --------------------------------------------------------
    // Benchmark Both Implementations
    // --------------------------------------------------------

    const float original_ms =
        benchmark_kernel(
            launch_original,
            stream
        );


    const float profiled_ms =
        benchmark_kernel(
            launch_profiled,
            stream
        );


    // --------------------------------------------------------
    // Profiling Overhead
    // --------------------------------------------------------

    const double overhead =
        100.0 * (profiled_ms - original_ms)
        / original_ms;


    std::cout
        << "\n===== Kernel Latency =====\n"
        << std::fixed
        << std::setprecision(6)

        << "Original Kernel: "
        << original_ms
        << " ms\n"

        << "Profiled Kernel: "
        << profiled_ms
        << " ms\n"

        << "Profiling Overhead: "
        << overhead
        << "%\n";


    // --------------------------------------------------------
    // Collect One Profile Sample
    // --------------------------------------------------------

    launch_profiled();

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaStreamSynchronize(stream));


    CUDA_CHECK(
        cudaMemcpy(
            h_profiles.data(),
            d_profiles.data(),
            profile_count * sizeof(WarpProfile),
            cudaMemcpyDeviceToHost
        )
    );


    CUDA_CHECK(
        cudaMemcpy(
            h_original.data(),
            d_original.data(),
            bytes,
            cudaMemcpyDeviceToHost
        )
    );


    CUDA_CHECK(
        cudaMemcpy(
            h_profiled.data(),
            d_profiled.data(),
            bytes,
            cudaMemcpyDeviceToHost
        )
    );


    // --------------------------------------------------------
    // Correctness Verification
    // --------------------------------------------------------

    if(!verify_correctness(
        h_original,
        h_profiled
    ))
    {
        return false;
    }


    // --------------------------------------------------------
    // Validate Profiling Workload
    // --------------------------------------------------------

    unsigned long long valid_pairs = 0;

    std::size_t active_queries = 0;


    for(const auto& record : h_profiles)
    {
        if(record.query_active)
        {
            active_queries++;

            if(record.query_row < 0 ||
               record.query_row >= seq_len ||
               record.tile_count <= 0 ||
               record.valid_key_count !=
                   record.query_row + 1)
            {
                throw std::runtime_error(
                    "Invalid per-query profile."
                );
            }

            valid_pairs +=
                record.valid_key_count;
        }
    }


    const unsigned long long expected_pairs =
        static_cast<unsigned long long>(seq_len)
        * (seq_len + 1) / 2;


    if(active_queries !=
           static_cast<std::size_t>(seq_len) ||
       valid_pairs != expected_pairs)
    {
        throw std::runtime_error(
            "Profile workload validation failed."
        );
    }


    std::cout
        << "Profile Workload Validation: PASS\n";


    // --------------------------------------------------------
    // Print and Export
    // --------------------------------------------------------

    print_profile_summary(h_profiles);

    export_csv(h_profiles, seq_len);


    return true;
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
            512,
            2048,
            4096,
            8192
        };


        if(argc > 1)
        {
            sequence_lengths.clear();

            for(int i = 1; i < argc; i++)
            {
                const int seq_len =
                    std::stoi(argv[i]);

                if(seq_len <= 0 ||
                   seq_len > 16384)
                {
                    throw std::invalid_argument(
                        "Invalid sequence length."
                    );
                }

                sequence_lengths.push_back(seq_len);
            }
        }


        std::cout
            << "========================================\n"
            << "MultiQuery Internal Stage Profiling\n"
            << "========================================\n"

            << "Head Dimension: "
            << HEAD_DIM
            << '\n'

            << "Warmup Runs: "
            << WARMUP_RUNS
            << '\n'

            << "Benchmark Runs: "
            << BENCHMARK_RUNS
            << '\n';


        for(int seq_len : sequence_lengths)
        {
            if(!run_experiment(seq_len))
            {
                std::cerr
                    << "\nCorrectness verification failed.\n";

                return 1;
            }
        }


        std::cout
            << "\nALL PROFILE EXPERIMENTS PASSED.\n";


        return 0;
    }

    catch(const std::exception& exception)
    {
        std::cerr
            << "Error: "
            << exception.what()
            << '\n';

        return 1;
    }
}
