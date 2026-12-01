#pragma once

#include <cuda_runtime.h>
#include <cstddef>


// ============================================================
// Profiling Stage Index
// ============================================================

enum ProfileStage
{
    PROFILE_LOAD_Q = 0,

    PROFILE_Q_BARRIER,

    PROFILE_LOAD_KV,

    PROFILE_KV_BARRIER,

    PROFILE_QK,

    PROFILE_SOFTMAX,

    PROFILE_PV,

    PROFILE_ONLINE_UPDATE,

    PROFILE_TILE_BARRIER,

    PROFILE_OUTPUT,

    PROFILE_STAGE_COUNT
};





// ============================================================
// Per-Warp Profiling Record
// ============================================================

struct WarpProfile
{
    unsigned long long cycles[PROFILE_STAGE_COUNT];

    unsigned long long total_cycles;

    int block_id;

    int warp_id;

    int query_row;

    int query_active;

    int tile_count;

    int valid_key_count;
};




// ============================================================
// Profiling Configuration
// ============================================================

constexpr int PROFILE_WARP_SIZE = 32;

constexpr int PROFILE_BLOCK_SIZE = 128;

constexpr int PROFILE_WARPS_PER_BLOCK =
    PROFILE_BLOCK_SIZE / PROFILE_WARP_SIZE;

constexpr int PROFILE_QUERYS_PER_BLOCK =
    PROFILE_WARPS_PER_BLOCK;


// ============================================================
// Number of Profiling Records
// ============================================================

inline std::size_t multiquery_profile_count(int seq_len)
{
    const int grid_size =
        (seq_len + PROFILE_QUERYS_PER_BLOCK - 1)
        / PROFILE_QUERYS_PER_BLOCK;

    return static_cast<std::size_t>(grid_size)
           * PROFILE_WARPS_PER_BLOCK;
}






// ============================================================
// Profiled MultiQuery Host Wrapper
// ============================================================

void cuda_flash_attention_multiquery_profile(
    const float* Q,
    const float* K,
    const float* V,
    float* output,

    int seq_len,
    int head_dim,

    WarpProfile* profiles,

    cudaStream_t stream
);