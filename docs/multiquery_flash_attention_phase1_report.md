# Multi-Query Flash Attention 性能瓶颈分析

**阶段报告 01：硬件环境、编译资源与初始性能基准**  
报告日期：2026-12-01  
实验范围：Phase 1 / Step 1.1–1.2（初步验证）；Step 1.3 尚未执行。  
项目：[High-Performance Deep Learning Inference Framework for Attention Mechanisms](https://github.com/Dimen-Personal/High-Performance-Deep-Learning-Inference-Framework-for-Attention-Mechanisms)

## 1. Executive Summary

本次分析旨在定位 Multi-Query Flash Attention 相对于传统 Baseline Attention 的性能瓶颈，区分数据搬运、矩阵计算、线程调度与同步等待的影响。

当前实验确认：

- 所有已运行的正确性测试均通过；MultiQuery 在已测范围内最大绝对误差为 `1.26659870e-07`。
- MultiQuery 编译使用 48 registers/thread，PTXAS 报告无 register spill。
- 在 HEAD_DIM=64 时，每 CTA 使用 17.5 KiB dynamic shared memory，按 V100S 最大共享内存容量估算，资源约束下 occupancy 上限为 31.25%。
- SeqLen=128/256 时，CTA 数量不足以覆盖全部 80 个 SM。
- MultiQuery 在 SeqLen=128–2048 均慢于 Baseline，但相对差距从约 3.06 倍耗时缩小至 1.12 倍；在 2048 时超过 WarpOpt，耗时降低约 21.6%。
- 尚未采集实际 DRAM traffic、SM throughput、warp stall 或 kernel 内部分阶段计时，故不能断言主要瓶颈是 memory 或 compute。

Flash Attention 降低中间矩阵的存储需求和潜在显存访问开销，但不是在任意数据规模、硬件和实现下都必然更快。

## 2. 实验对象与实现结构

源码参考：此前读取的 GitHub 快照 `15a5991a3503fc6ab1c0919b43369e584356e4cd`。服务器实际 checkout 的 commit 尚未记录，后续应使用 `git rev-parse HEAD` 确认。

- [MultiQuery Kernel](https://github.com/Dimen-Personal/High-Performance-Deep-Learning-Inference-Framework-for-Attention-Mechanisms/blob/15a5991a3503fc6ab1c0919b43369e584356e4cd/src/cuda/ops/flash_attention_multiquery_optimized.cu)
- [Original Benchmark](https://github.com/Dimen-Personal/High-Performance-Deep-Learning-Inference-Framework-for-Attention-Mechanisms/blob/15a5991a3503fc6ab1c0919b43369e584356e4cd/benchmark/cuda/benchmark_flash_attention.cu)

Baseline: `QK^T → causal mask / scaling → softmax → PV`，显式存储 scores 与 weights。

MultiQuery: 此处指单个 CTA 处理多个 query rows，并共享 K/V tile；并非模型层面的 Multi-Query Attention (MQA) 多头共享 K/V 定义。

```cpp
constexpr int WARP_SIZE = 32;
constexpr int BLOCK_SIZE = 128;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int QUERYS_PER_BLOCK = 4;
constexpr int TILE_K = 32;
constexpr int MAX_DIMS_PER_LANE = 4;
```

每个 warp 负责一个 query row，四个 warp 共享 K/V。Q 初始化一次；随后每个 tile 执行 K/V load、block barrier、QK dot products、online softmax、PV 累加、block barrier；最后归一化并写回 output。Causal mask 使后面的 CTA 处理更多 tile。

## 3. Step 1.1 — Hardware and Environment

| 项目 | 实测环境 |
|---|---|
| GPU | Tesla V100S-PCIE-32GB |
| Architecture / Compute Capability | Volta / 7.0 |
| Driver | 580.159.04 |
| Driver reported CUDA compatibility | 13.0 |
| NVCC toolkit | 12.8, V12.8.61 |
| Nsight Compute | 2025.1.0.0, build 35237751 |
| SM count | 80 |
| Warp size | 32 |
| Max threads/block | 1024 |
| Max threads/SM | 2048 |
| Max warps/SM | 64 |
| Global memory | 31.73 GiB usable as reported by Runtime |
| L2 cache | 6 MiB |
| Memory bus width | 4096 bits |
| Shared memory/block | 48 KiB |
| Opt-in shared memory/block | 96 KiB |
| Max shared memory/SM | 96 KiB |
| Registers/block and SM | 65536 each |
| Max blocks/SM | 32 |

环境检查时 GPU utilization 为 0%，无其他运行进程，温度 33°C。该快照不能保证所有 benchmark 执行期间均无干扰。NCU 已安装，但尚未验证 GPU performance counter 权限。

```bash
nvidia-smi
nvcc --version
ncu --version
./11_27_flash_attenion_analyze/gpu_info
```

## 4. Step 1.2 — Build and Resource Verification

### 4.1 编译配置

使用独立 build 目录，针对 sm_70 生成代码，并保留 source line mapping 与 PTXAS 资源信息。

```bash
cmake -S . -B build-profiling \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DCMAKE_CUDA_FLAGS="-lineinfo -Xptxas=-v" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

set -o pipefail
cmake --build build-profiling --target \
    flash_attention_correctness_test \
    flash_attention_tiled_correctness_test \
    flash_attention_benchmark -j4 \
    2>&1 | tee 11_27_flash_attenion_analyze/build.log
```

首次全量构建失败：CPU SIMD GEMM 引入 `arm_neon.h`（推测与服务器 CPU 架构不兼容，待 `uname -m` 确认）；CPU `test_ops.cpp` 中 `INFINITY` 未声明（可能缺少 `<cmath>`）。之后仅构建三个 CUDA targets 成功；没有必要为本次实验修改这些 CPU 源码。

编译警告：`incompatible redefinition for option 'optimize'`，NVCC 使用最后出现的优化参数，尚需核查；sm_75 之前架构的 offline compilation 弃用警告未阻止 CUDA 12.8 生成 sm_70 代码。

待核查：

```bash
cat build-profiling/CMakeFiles/flash_attention_benchmark.dir/flags.make
git rev-parse HEAD
git status --short
```

重点检查重复 `-O`、`-G` 和 `-Xptxas` 优化选项。Host 优化等级不等同于 Device 优化等级。

### 4.2 PTXAS 实测结果

```text
Compiling entry function '_Z43flash_attention_multiquery_optimized_kernelPKfS0_S0_Pfii' for 'sm_70'
0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
Used 48 registers, used 1 barriers, 392 bytes cmem[0]
```

上述资源信息在 correctness 与 benchmark target 中一致。`used 1 barriers` 表示静态硬件 barrier 资源，不代表运行期间只同步一次。`0 bytes gmem` 的编译信息不代表没有 global memory load/store。Dynamic shared memory 由 launch 参数指定，不能根据 PTXAS 静态 smem 输出判断其不存在。

结论：当前编译配置下没有编译器报告的 register spill；仍需要硬件计数器检查其他访存与调度行为。

## 5. 理论资源与并行度分析

### 5.1 Dynamic Shared Memory

HEAD_DIM=64, TILE_K=32, FP32：

| 区域 | 形状 | Bytes |
|---|---|---:|
| K tile | 32 × 64 | 8192 |
| V tile | 32 × 64 | 8192 |
| Q tile | 4 × 64 | 1024 |
| Scores | 4 × 32 | 512 |
| 合计 | | 17920 (17.5 KiB) |

资源估算：

```text
Thread limit   = floor(2048 / 128) = 16 CTAs/SM
Register limit = floor(65536 / (128 * 48)) = 10 CTAs/SM
Shared limit   = floor(98304 / 17920) = 5 CTAs/SM
Hardware limit = 32 CTAs/SM
Resident CTA upper bound = min(16, 10, 5, 32) = 5
Occupancy upper bound = 5 * 4 / 64 = 31.25%
```

Shared memory 是简化资源模型中最紧的约束；实际值受 carveout、分配粒度、其他资源及调度影响，需通过 Occupancy API / NCU 验证。Occupancy 不是计算利用率，低 occupancy 也不必然意味着性能差。

### 5.2 Grid Size 与 SM Coverage

`grid_size = ceil(seq_len / 4)`。

| SeqLen | MultiQuery CTAs | SM 覆盖率上限 | 至少未分配 CTA 的 SM |
|---:|---:|---:|---:|
| 128 | 32 | 40% | 48 |
| 256 | 64 | 80% | 16 |
| 512 | 128 | 100% | 0 |
| 1024 | 256 | 100% | 0 |
| 2048 | 512 | 100% | 0 |
| 4096 | 1024 | 100% | 0 |
| 8192 | 2048 | 100% | 0 |

小规模 grid 无法覆盖全部 SM 是确定的结构性限制；大规模达到覆盖率上限并不意味着所有 SM 同时满载。Causal mask 造成不同 CTA 工作量不均衡，可能进一步降低实际利用率。

### 5.3 L2 Cache 与 Memory Traffic

K/V 数据容量为 `2 × N × D × 4 bytes`。

| SeqLen | K/V 容量 | Baseline 两个 N×N 中间矩阵容量 |
|---:|---:|---:|
| 128 | 64 KiB | 0.125 MiB |
| 256 | 128 KiB | 0.5 MiB |
| 512 | 256 KiB | 2 MiB |
| 1024 | 512 KiB | 8 MiB |
| 2048 | 1 MiB | 32 MiB |
| 4096 | 2 MiB | 128 MiB |
| 8192 | 4 MiB | 512 MiB |
| 16384 | 8 MiB | 2048 MiB |

截至 N=8192，K/V 本身可容纳于 6 MiB L2，未考虑 Q、output、其他数据、cache eviction 等。减少 global load 不一定等比例减少 HBM traffic；可能只是减少 cache hit 的请求。Baseline 中间矩阵在 N=1024 起合计超过 L2 容量，但不能仅据此认定 cache miss rate 或 DRAM traffic。

## 6. Correctness Verification

运行：

```bash
./build-profiling/flash_attention_correctness_test
./build-profiling/flash_attention_tiled_correctness_test
```

Naive Fused：N=32,64,128,256，**4/4 PASS**，打印 MAE、RMSE、MaxError 均为 0。此前聊天中的 5/5 统计有误，本报告以原始日志为准。

Tiled regression：N=1,2,3,4,5,31,32,33,63,64,65,128,256,512，三种实现合计 **42/42 PASS**。覆盖 tile 边界与不足四个 query 的情况。

MultiQuery 完整误差数据（WarpOpt 在当前打印精度下相同）：

| SeqLen | MAE | RMSE | MaxError | Result |
|---:|---:|---:|---:|:---:|
| 1 | 0 | 0 | 0 | PASS |
| 2 | 7.33780325e-09 | 1.28319181e-08 | 2.98023224e-08 | PASS |
| 3 | 7.13953341e-09 | 1.18851559e-08 | 2.98023224e-08 | PASS |
| 4 | 7.14453563e-09 | 1.12645383e-08 | 2.98023224e-08 | PASS |
| 5 | 8.70095391e-09 | 1.27339602e-08 | 3.35276127e-08 | PASS |
| 31 | 6.75086011e-09 | 9.51547237e-09 | 4.47034836e-08 | PASS |
| 32 | 6.77147582e-09 | 9.52299095e-09 | 4.47034836e-08 | PASS |
| 33 | 6.70303452e-09 | 9.43953637e-09 | 4.47034836e-08 | PASS |
| 63 | 6.35051427e-09 | 9.00686788e-09 | 4.47034836e-08 | PASS |
| 64 | 6.32876507e-09 | 8.98045234e-09 | 4.47034836e-08 | PASS |
| 65 | 6.33986719e-09 | 8.98969310e-09 | 4.47034836e-08 | PASS |
| 128 | 6.48520804e-09 | 9.20587746e-09 | 5.21540642e-08 | PASS |
| 256 | 7.26538749e-09 | 1.04139503e-08 | 5.96046448e-08 | PASS |
| 512 | 9.63931732e-09 | 1.43278155e-08 | 1.26659870e-07 | PASS |

限制：当前 regression 仅验证 D=64、N≤512 的测试输入，并以 Baseline 为参照；未证明更大规模、其他 head dimensions 或所有数值分布的正确性。下一步需检查 NaN/Inf，并扩展正确性测试。

## 7. Initial Benchmark Results

设置：FP32，HEAD_DIM=64，warmup=10，timed runs=100，CUDA Events，同一 stream，外部 cudaMalloc 和 H2D 不在计时范围内。尚未验证 wrapper 内部额外操作及多次独立实验的波动。

```bash
./build-profiling/flash_attention_benchmark \
    | tee 11_27_flash_attenion_analyze/original_benchmark.log
```

### 7.1 Latency (ms)

| SeqLen | Baseline | Naive | Tiled | WarpOpt | MultiQuery |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.022057 | 0.039455 | 0.045803 | 0.036495 | 0.067492 |
| 256 | 0.047729 | 0.077527 | 0.090358 | 0.070472 | 0.133161 |
| 512 | 0.099922 | 0.180111 | 0.244623 | 0.161843 | 0.245852 |
| 1024 | 0.298598 | 0.606484 | 0.675574 | 0.425329 | 0.452813 |
| 2048 | 0.960768 | 1.883822 | 2.192118 | 1.371095 | 1.074453 |

### 7.2 Speedup (原始日志)

大于 1 表示分母对应实现更快。

| SeqLen | Naive/Base* | Tiled/Base* | WarpOpt/Base* | MultiQ/Base* | Tiled/WarpOpt | WarpOpt/MultiQ |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.5590 | 0.4816 | 0.6044 | 0.3268 | 1.2550 | 0.5407 |
| 256 | 0.6156 | 0.5282 | 0.6773 | 0.3584 | 1.2822 | 0.5292 |
| 512 | 0.5548 | 0.4085 | 0.6174 | 0.4064 | 1.5115 | 0.6583 |
| 1024 | 0.4923 | 0.4420 | 0.7020 | 0.6594 | 1.5884 | 0.9393 |
| 2048 | 0.5100 | 0.4383 | 0.7007 | 0.8942 | 1.5988 | 1.2761 |

\* 前四列保留原 benchmark 的标签习惯，实际计算为 `BaselineTime / ImplementationTime`，而非标签字面上的 implementation time / baseline time。

### 7.3 MultiQuery 相对于 Baseline

| SeqLen | MultiQuery / Baseline 耗时倍数 | 额外耗时（约） |
|---:|---:|---:|
| 128 | 3.06× | +206.0% |
| 256 | 2.79× | +179.0% |
| 512 | 2.46× | +146.0% |
| 1024 | 1.52× | +51.6% |
| 2048 | 1.12× | +11.8% |

观察：所有已测规模下 Baseline 最快。MultiQuery 在 N=2048 比 WarpOpt 快 1.2761×（耗时减少约 21.6%），显示 query tiling / K/V reuse 的整体实现开始产生净收益，但不能将该收益全部归因于 DRAM traffic。尚未观测到 MultiQuery 超过 Baseline 的交叉点。

### 7.4 Intermediate Memory / Logical Traffic (MiB)

| SeqLen | TempMemory | MinTraffic | CurrentLogical |
|---:|---:|---:|---:|
| 128 | 0.1250 | 0.2500 | 0.3750 |
| 256 | 0.5000 | 1.0000 | 1.5000 |
| 512 | 2.0000 | 4.0000 | 6.0000 |
| 1024 | 8.0000 | 16.0000 | 24.0000 |
| 2048 | 32.0000 | 64.0000 | 96.0000 |

这些数值来自原 benchmark 的公式：`2 × N² × sizeof(float)`、`4 × N² × sizeof(float)`、`6 × N² × sizeof(float)`，是中间矩阵容量与逻辑流量模型，不是实际 DRAM 读写量，也不是所有 kernel 全部访存请求的精确统计。

## 8. Bottleneck Hypotheses

| 方向 | 当前证据 | 状态 / 后续验证 |
|---|---|---|
| Register spilling | PTXAS 0 spill loads/stores | 当前构建基本排除 |
| Register residency | 48 registers/thread，简化上限 10 CTAs/SM | 非最紧资源约束 |
| Shared memory capacity | 17.5 KiB/CTA，理论最多 5 CTAs/SM | 已确认资源上限；实际 occupancy 待测 |
| Grid underutilization | N=128/256 的 CTA 数低于 80 SM | 已确认结构性限制；性能贡献待测 |
| QK serial dot product | 每 warp 串行处理 keys，每 key 5 轮 shuffle reduction | 高优先级假设，需 instruction/stall 与阶段计时 |
| Repeated Q shared loads | 源码循环反复引用 Q_tile | 编译器可能已优化；检查 SASS |
| PV accumulation | 每 lane 逐 key 累加，D=64 时最多两个有效 output slots | 待检查指令依赖和吞吐量 |
| Synchronization | 每 tile 两次 block barriers，另有 warp 同步 | 待测 barrier stall / imbalance |
| L2 / HBM | K/V 容量小于 L2；baseline 中间矩阵随 N² 增长 | 待测 DRAM bytes、L2 hit rate |
| Online softmax | max/sum reductions、expf、online state update | 待测特殊函数管线及阶段耗时 |

QK 阶段一个完整 tile 的每 warp 源码动态 shuffle 次数为 `32 × log2(32) = 160`，不是 160 个时钟周期，也不等于最终 SASS 指令数。当前源码未使用 Tensor Core 矩阵乘法；Baseline 的实际指令与计算映射尚需比较。

## 9. Next Steps — 未执行

1. **Step 1.3 Baseline Breakdown**：新增独立 `11_27_flash_attenion_analyze/baseline_breakdown.cu`；分别测量 QK、Softmax、PV、完整 Baseline 和 MultiQuery。记录 StageSum 与 Pipeline latency；二者可能因 cache 和 launch 行为不同而不相等。扩展 N=4096/8192，确认大规模正确性、必要时再测试 16384。检查原编译 flags，重复独立运行验证稳定性。
2. **Step 1.4 Performance Reference**：形成可重复的 latency、correctness 与 speedup 数据表，确定 N=128/2048/8192 等代表性规模（以实际运行情况为准）。
3. **Phase 2 Hardware Profiling**：NCU 采集 DRAM read/write bytes、L2 hit rate、shared bank conflicts、SM/FP32 throughput、achieved occupancy、eligible warps、issue active 与 warp stall reasons；结合 Roofline 判断瓶颈，记录 profiler cache/replay 设置与原 benchmark 的差异。
4. **Phase 3 Kernel Stage Profiling**：建立独立 instrumented kernel，用 `clock64()` 分别累计 load Q/KV、barriers、QK、online softmax、PV、output store 的 elapsed cycles。记录每 warp/CTA 的分布及 instrumentation overhead；不可直接将多个 warp 的 cycles 相加作为整个 kernel latency。
5. **Phase 4 Ablation Study**：Memory-only、QK-only、PV-only、Softmax-only、register Q、query/tile scaling 等控制变量实验；保留可观察输出防止 dead-code elimination，记录资源变化，不把消融时间差当成精确的阶段耗时。
6. **Phase 5 Targeted Optimization**：根据实际数据选择并行 dot product、寄存器复用、tile/CTA 调整或流水线等优化，并进行 correctness regression 与相同环境下的性能复测。

## 10. 当前阶段结论与限制

本阶段建立了初步性能基准，确认了小规模 grid 并行度不足、shared memory 理论驻留限制，并排除了当前构建的 register spilling。随着数据规模增长，MultiQuery 相对 Baseline 的差距明显缩小，但尚无证据证明其最终一定超过 Baseline。

**下一阶段的核心问题：QK/PV 的计算效率、shared/global memory 访问，以及同步和调度分别对总耗时产生了多大影响？**

本报告仅基于用户提供的服务器日志与此前读取的源码，不包含新增 GPU 实测、未运行的 profiling 程序结果或虚构的阶段占比。编译优化警告、实际 occupancy、硬件计数器访问权限、重复实验稳定性及服务器 commit 仍待确认。原有 kernel 和 CMakeLists 未因本报告而修改。

参考：[NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)；[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)。
