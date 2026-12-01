
#include "multiquery_profile.cuh"

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdexcept>


namespace
{
    constexpr int WARP_SIZE = 32;

    constexpr int BLOCK_SIZE = 128;

    constexpr int WARPS_PER_BLOCK =
        BLOCK_SIZE / WARP_SIZE;

    constexpr int QUERYS_PER_BLOCK =
        WARPS_PER_BLOCK;

    constexpr int TILE_K = 32;

    constexpr int MAX_DIMS_PER_LANE = 4;
}


// ============================================================
// Profiled MultiQuery Flash Attention Kernel
// ============================================================

__global__
void flash_attention_multiquery_profile_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,

    float* __restrict__ output,

    int seq_len,
    int head_dim,

    WarpProfile* __restrict__ profiles
)
{
    // ========================================================
    // Thread Mapping
    // ========================================================

    const int tid = threadIdx.x;

    const int warp_id = tid / WARP_SIZE;

    const int lane = tid % WARP_SIZE;


    const int query_start =
        blockIdx.x * QUERYS_PER_BLOCK;

    const int query_row =
        query_start + warp_id;

    const bool query_active =
        query_row < seq_len;


    int max_query =
        query_start + QUERYS_PER_BLOCK - 1;

    if(max_query >= seq_len)
        max_query = seq_len - 1;


    // ========================================================
    // Profiling Variables
    // ========================================================

    unsigned long long stage_cycles[
        PROFILE_STAGE_COUNT
    ] = {0};

    unsigned long long start = 0;

    unsigned long long end = 0;

    unsigned long long total_start = 0;

    unsigned long long total_end = 0;

    int tile_count = 0;

    int valid_key_count = 0;


    if(lane == 0)
        total_start = clock64();


    // ========================================================
    // Dynamic Shared Memory Layout
    // ========================================================

    extern __shared__ float shared[];

    float* K_tile = shared;

    float* V_tile =
        K_tile + TILE_K * head_dim;

    float* Q_tile =
        V_tile + TILE_K * head_dim;

    float* scores =
        Q_tile + QUERYS_PER_BLOCK * head_dim;


    // ========================================================
    // Stage 0 - Load Q
    // ========================================================

    if(lane == 0)
        start = clock64();


    const int total_q_elements =
        QUERYS_PER_BLOCK * head_dim;

    for(
        int index = tid;
        index < total_q_elements;
        index += blockDim.x
    )
    {
        const int local_query =
            index / head_dim;

        const int d =
            index % head_dim;

        const int global_query =
            query_start + local_query;


        if(global_query < seq_len)
        {
            Q_tile[local_query * head_dim + d] =
                Q[global_query * head_dim + d];
        }
        else
        {
            Q_tile[local_query * head_dim + d] =
                0.0f;
        }
    }


    if(lane == 0)
    {
        end = clock64();

        stage_cycles[PROFILE_LOAD_Q] +=
            end - start;

        start = clock64();
    }


    // ========================================================
    // Stage 1 - Q Barrier
    // ========================================================

    __syncthreads();


    if(lane == 0)
    {
        end = clock64();

        stage_cycles[PROFILE_Q_BARRIER] +=
            end - start;
    }


    // ========================================================
    // Online Softmax State
    // ========================================================

    float online_max = -FLT_MAX;

    float online_sum = 0.0f;


    float output_accumulator[MAX_DIMS_PER_LANE];


    #pragma unroll
    for(int i = 0; i < MAX_DIMS_PER_LANE; i++)
    {
        output_accumulator[i] = 0.0f;
    }


    const float scale =
        rsqrtf(static_cast<float>(head_dim));


    // ========================================================
    // Main KV Tile Loop
    // ========================================================

    for(
        int tile_start = 0;
        tile_start <= max_query;
        tile_start += TILE_K
    )
    {
        if(lane == 0)
            tile_count++;


        const int remaining_keys =
            max_query - tile_start + 1;

        const int tile_key_count =
            remaining_keys < TILE_K
            ? remaining_keys
            : TILE_K;

        const int tile_elements =
            tile_key_count * head_dim;


        // ====================================================
        // Stage 2 - Load KV
        // ====================================================

        if(lane == 0)
            start = clock64();


        for(
            int index = tid;
            index < tile_elements;
            index += blockDim.x
        )
        {
            const int local_key =
                index / head_dim;

            const int d =
                index % head_dim;

            const int global_key =
                tile_start + local_key;


            K_tile[local_key * head_dim + d] =
                K[global_key * head_dim + d];

            V_tile[local_key * head_dim + d] =
                V[global_key * head_dim + d];
        }


        if(lane == 0)
        {
            end = clock64();

            stage_cycles[PROFILE_LOAD_KV] +=
                end - start;

            start = clock64();
        }


        // ====================================================
        // Stage 3 - KV Barrier
        // ====================================================

        __syncthreads();


        if(lane == 0)
        {
            end = clock64();

            stage_cycles[PROFILE_KV_BARRIER] +=
                end - start;
        }


        // ====================================================
        // Calculate Valid Keys
        // ====================================================

        int query_valid_keys = 0;


        if(query_active && query_row >= tile_start)
        {
            query_valid_keys =
                query_row - tile_start + 1;

            if(query_valid_keys > tile_key_count)
            {
                query_valid_keys =
                    tile_key_count;
            }
        }


        if(lane == 0)
        {
            valid_key_count += query_valid_keys;

            start = clock64();
        }


        // ====================================================
        // Stage 4 - QK Computation
        // ====================================================

        if(query_active)
        {
            for(
                int local_key = 0;
                local_key < query_valid_keys;
                local_key++
            )
            {
                float partial_sum = 0.0f;


                for(
                    int d = lane;
                    d < head_dim;
                    d += WARP_SIZE
                )
                {
                    partial_sum +=
                        Q_tile[
                            warp_id * head_dim + d
                        ]
                        *
                        K_tile[
                            local_key * head_dim + d
                        ];
                }


                // Warp Reduction

                for(
                    int offset = WARP_SIZE / 2;
                    offset > 0;
                    offset /= 2
                )
                {
                    partial_sum +=
                        __shfl_down_sync(
                            0xffffffff,
                            partial_sum,
                            offset
                        );
                }


                if(lane == 0)
                {
                    scores[
                        warp_id * TILE_K + local_key
                    ] = partial_sum * scale;
                }
            }
        }


        __syncwarp();


        if(lane == 0)
        {
            end = clock64();

            stage_cycles[PROFILE_QK] +=
                end - start;
        }


        // ====================================================
        // Process Valid Query
        // ====================================================

        if(query_active && query_valid_keys > 0)
        {
            // ================================================
            // Stage 5 - Online Softmax
            // ================================================

            if(lane == 0)
                start = clock64();


            // Tile Maximum

            float tile_max =
                lane < query_valid_keys
                ? scores[warp_id * TILE_K + lane]
                : -FLT_MAX;


            for(
                int offset = WARP_SIZE / 2;
                offset > 0;
                offset /= 2
            )
            {
                const float other =
                    __shfl_down_sync(
                        0xffffffff,
                        tile_max,
                        offset
                    );

                tile_max =
                    fmaxf(tile_max, other);
            }


            tile_max =
                __shfl_sync(
                    0xffffffff,
                    tile_max,
                    0
                );


            // Merge Maximum

            const float new_max =
                fmaxf(online_max, tile_max);


            const float alpha =
                online_sum == 0.0f
                ? 0.0f
                : expf(online_max - new_max);


            // Exponential

            float beta = 0.0f;


            if(lane < query_valid_keys)
            {
                beta =
                    expf(
                        scores[warp_id * TILE_K + lane]
                        - new_max
                    );

                scores[warp_id * TILE_K + lane] =
                    beta;
            }


            __syncwarp();


            // Tile Sum

            float tile_sum = beta;


            for(
                int offset = WARP_SIZE / 2;
                offset > 0;
                offset /= 2
            )
            {
                tile_sum +=
                    __shfl_down_sync(
                        0xffffffff,
                        tile_sum,
                        offset
                    );
            }


            tile_sum =
                __shfl_sync(
                    0xffffffff,
                    tile_sum,
                    0
                );


            if(lane == 0)
            {
                end = clock64();

                stage_cycles[PROFILE_SOFTMAX] +=
                    end - start;

                start = clock64();
            }


            // ================================================
            // Stage 6 - PV Computation
            // ================================================

            #pragma unroll
            for(
                int output_slot = 0;
                output_slot < MAX_DIMS_PER_LANE;
                output_slot++
            )
            {
                const int d =
                    lane + output_slot * WARP_SIZE;


                if(d < head_dim)
                {
                    float tile_output = 0.0f;


                    for(
                        int local_key = 0;
                        local_key < query_valid_keys;
                        local_key++
                    )
                    {
                        tile_output +=
                            scores[
                                warp_id * TILE_K
                                + local_key
                            ]
                            *
                            V_tile[
                                local_key * head_dim
                                + d
                            ];
                    }


                    output_accumulator[output_slot] =
                        alpha
                        * output_accumulator[output_slot]
                        + tile_output;
                }
            }


            if(lane == 0)
            {
                end = clock64();

                stage_cycles[PROFILE_PV] +=
                    end - start;

                start = clock64();
            }


            // ================================================
            // Stage 7 - Online State Update
            // ================================================

            online_sum =
                alpha * online_sum + tile_sum;

            online_max = new_max;


            if(lane == 0)
            {
                end = clock64();

                stage_cycles[PROFILE_ONLINE_UPDATE] +=
                    end - start;
            }
        }


        // ====================================================
        // Stage 8 - Tile Barrier
        // ====================================================

        if(lane == 0)
            start = clock64();


        __syncthreads();


        if(lane == 0)
        {
            end = clock64();

            stage_cycles[PROFILE_TILE_BARRIER] +=
                end - start;
        }
    }


    // ========================================================
    // Stage 9 - Output Normalization and Store
    // ========================================================

    if(lane == 0)
        start = clock64();


    if(query_active && online_sum > 0.0f)
    {
        #pragma unroll
        for(
            int output_slot = 0;
            output_slot < MAX_DIMS_PER_LANE;
            output_slot++
        )
        {
            const int d =
                lane + output_slot * WARP_SIZE;


            if(d < head_dim)
            {
                output[query_row * head_dim + d] =
                    output_accumulator[output_slot]
                    / online_sum;
            }
        }
    }


    if(lane == 0)
    {
        end = clock64();

        stage_cycles[PROFILE_OUTPUT] +=
            end - start;

        total_end = clock64();
    }


    // ========================================================
    // Write Profiling Results
    // ========================================================

    if(lane == 0)
    {
        const int profile_index =
            blockIdx.x * WARPS_PER_BLOCK
            + warp_id;


        WarpProfile* record =
            profiles + profile_index;


        #pragma unroll
        for(
            int stage = 0;
            stage < PROFILE_STAGE_COUNT;
            stage++
        )
        {
            record->cycles[stage] =
                stage_cycles[stage];
        }


        record->total_cycles =
            total_end - total_start;

        record->block_id =
            blockIdx.x;

        record->warp_id =
            warp_id;

        record->query_row =
            query_row;

        record->query_active =
            query_active ? 1 : 0;

        record->tile_count =
            tile_count;

        record->valid_key_count =
            valid_key_count;
    }
}


// ============================================================
// Host Wrapper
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
)
{
    if(Q == nullptr ||
       K == nullptr ||
       V == nullptr ||
       output == nullptr ||
       profiles == nullptr)
    {
        throw std::invalid_argument(
            "MultiQuery profile received null pointer."
        );
    }


    if(seq_len <= 0 || head_dim <= 0)
    {
        throw std::invalid_argument(
            "Dimensions must be positive."
        );
    }


    if(head_dim > 128)
    {
        throw std::invalid_argument(
            "Head dimension must be <= 128."
        );
    }


    const int grid_size =
        (seq_len + QUERYS_PER_BLOCK - 1)
        / QUERYS_PER_BLOCK;


    const std::size_t shared_floats =
        static_cast<std::size_t>(
            TILE_K * head_dim
            + TILE_K * head_dim
            + QUERYS_PER_BLOCK * head_dim
            + QUERYS_PER_BLOCK * TILE_K
        );


    const std::size_t shared_bytes =
        shared_floats * sizeof(float);


    flash_attention_multiquery_profile_kernel
        <<<grid_size, BLOCK_SIZE, shared_bytes, stream>>>(
            Q,
            K,
            V,
            output,
            seq_len,
            head_dim,
            profiles
        );
}
