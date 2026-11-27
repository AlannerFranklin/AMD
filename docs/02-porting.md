# 从 CUDA 迁到 gfx1100：差异清单与逐算子迁移卡

> 本文是给你**已有资产** [cuda-kernel-optimization](../../cuda-kernel-optimization/README.md)
> 配的。那个仓库已经在 RTX 4070 Ti Super 上把六个算子推到 87% 峰值，还带 ncu 数据和 SASS 分析。
> 这 48 GB 的 AMD 卡最有价值的用法，不是从零学 ROCm，而是**把这六个算子搬过来，在 RDNA3 上重做一遍
> roofline，并解释每一个性能差异**。

这么做的理由很硬：面试官不缺"跑过 vLLM 的人"，缺的是能说"同样一段代码在 Ada 和 RDNA3 上为什么差 1.8 倍"的人。
你已经有前半句的资本，缺的只是后半句。

---

## 0. 先认清：这不是"换个 API 名字"

`hipify` 能把 90% 的 CUDA 源码机械翻译过来。**但那 10% 恰好是你要讲的东西。**
下面九条，每一条都能让你原本的优化失效、或者让结果算错。

### gfx1100（W7900）与 Ada（4070 Ti Super）的九条硬差异

| # | 差异 | gfx1100 的事实 | 对你现有代码的影响 |
|---|---|---|---|
| 1 | **波前大小** | HIP / Triton 编译 gfx1100 **默认 wave32**（和 NVIDIA 的 warp 32 一样）。wave64 要显式 `-mwavefrontsize64`，开了之后所有 lane 假设全变 | 你的 shuffle 树、`0xffffffff` 掩码**恰好能对上**，这是运气。但如果照抄 CDNA 教程开 wave64，全部作废 |
| 2 | **掩码位宽** | `__ballot()` / `__activemask()` 在 gfx1100 上**返回 64 位**，即使 wave32 | `unsigned mask = __ballot_sync(0xffffffff, pred)` 会被截断 → 用 `unsigned long long` |
| 3 | **CU 计数口径** | 物理 **96 CU / 48 WGP**；`rocminfo` 报 96，`hipDeviceProp_t::multiProcessorCount` 和 torch 报 **48**（WGP 数） | grid 大小按"每 SM 几个 block"算的代码要重算，否则直接少开一半并行度 |
| 4 | **寄存器** | 每 SIMD 1536 个 VGPR，**按 24 粒度分配**，单波最多 256 个，每 SIMD 最多 16 波 | 不定 `__launch_bounds__` 时 HIP 假设 1024 线程块，**把 kernel 卡在 192 VGPR**；你 8×8 matmul 那种吃寄存器的会 spill |
| 5 | **LDS（= shared）** | 每 workgroup **只有 64 KiB** | 大 tile、双缓冲的尺寸上限比 Ada（100 KiB/SM，可配）低 |
| 6 | **矩阵指令** | **只有 WMMA**：`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`，16×16×16，支持 f16/bf16/int8/int4。**没有 MFMA，没有 FP8/FP4，没有 sparse** | `nvcuda::wmma` / `mma.sync` 全部要换；`__builtin_amdgcn_mfma_*`（CDNA）**编译不过** |
| 7 | **WMMA 的 lane 布局** | wave32 下 **lane 16–31 必须复制 lane 0–15 的 A/B 数据**；结果在 lane `l` 的 VGPR `v` 里是 `D[2v + l/16][l%16]` | 不复制 → 结果**错一半**，而且不报错。这是 gfx11 独有的坑（gfx12 布局又不一样） |
| 8 | **缓存层次** | 6 MB L2 + **96 MB Infinity Cache** + 864 GB/s GDDR6 | 你 `vector_add` 那组 1744 GB/s（L2 常驻）**不能**直接和新的比——W7900 的 IC 96 MB 意味着 8 MB working set 根本进不了 DRAM。**对比必须按数据规模分档** |
| 9 | **Profiler** | ncu 没有了。`rocprofv3 --kernel-trace` 只能给**时长**；硬件计数器（`--pmc`）依赖 amdgpu perf level，**共享实例上常常读 0** | 你 `docs/ncu/` 那套指标（`smsp__sass_average_data_bytes_per_sector...`）没有对应物。要靠：时长 + 手算 roofline + `hipcc --save-temps` 看汇编 |

> 第 9 条决定了方法论要改：**在 ncu 上你是"测量驱动"，在 gfx1100 上你必须回到"模型驱动"——
> 先算理论天花板，再看实测占峰值的比例，差异用微基准去归因。** 这反而更像资深工程师的做法。
>
> 补一刀：**gfx1100 上根本没有现成的 roofline 工具**。`Radeon GPU Profiler` 只做 DX12/Vulkan，
> 不覆盖 HIP compute；`ROCm Compute Profiler`（原 Omniperf）只支持 Instinct，RDNA 还在开发。
> 所以"自建小型 micro-benchmark + 手算 roofline"不是退路，**是这条路上的正解**——也是你能写进
> 简历的差异点。

---

## 1. 迁移路线

```
cuda-kernel-optimization/            （保持不动，作为 NVIDIA 侧基线）
        │
        │ ① 机械翻译：hipify-perl / hipify-clang
        ▼
projects/p1-hip-kernels/             （本仓库，AMD 侧）
        │
        │ ② 手工重写那 10%：launch bounds、WMMA、LDS 尺寸、grid 口径
        │ ③ 重新做 roofline（峰值换成 864 GB/s / 61 TFLOPS FP32 / 106 TFLOPS WMMA）
        │ ④ 双卡对比表 + 归因分析
        ▼
README（对标两边的性能表）+ docs/perf-report.md + 一篇博客
```

安装与编译环境：云上镜像自带 `hipcc`。本地 Windows **不需要**装 ROCm——所有编译和跑都在实例里做，
本地只写代码、看日志。

```bash
# 实例里
which hipcc && hipcc --version
cmake --version          # 没有就 pip install cmake
```

CMake 换三行：

```cmake
# CUDA 版
project(k CUDA)
set(CMAKE_CUDA_ARCHITECTURES 89)
add_executable(x x.cu)

# HIP 版
project(k CXX)
set(CMAKE_CXX_COMPILER ${HIPCC})          # 或 find_package(hip REQUIRED)
set(CMAKE_HIP_ARCHITECTURES gfx1100)      # CMake ≥ 3.21 支持 HIP 语言
add_executable(x x.hip)
```

最省事的做法：`hipify-perl vector_add.cu > vector_add.hip`，然后把 build 换成
`hipcc -O3 --offload-arch=gfx1100 vector_add.hip -o x`。

### API 对照（够用版）

| CUDA | HIP | 注意 |
|---|---|---|
| `cudaMalloc / cudaFree` | `hipMalloc / hipFree` | — |
| `cudaMemcpy` | `hipMemcpy` | 枚举名 `hipMemcpyHostToDevice` |
| `cudaGetDeviceProperties` | `hipGetDeviceProperties` | `multiProcessorCount` 是 **48** |
| `__shfl_down_sync(mask, v, off)` | 同名 | 掩码用 64 位 |
| `__ballot_sync` | `__ballot` | 返回 `unsigned long long` |
| `atomicAdd(float*)` | 同名 | gfx1100 支持，性能要实测 |
| `__syncthreads()` | 同名 | — |
| `cudaEventRecord` 计时 | `hipEventRecord` | 计时口径保持一致 |
| `-Xptxas -v` | `--save-temps` + `llvm-objdump -d` | 看 VGPR / LDS / spill：`--save-temps` 生成的 `.s` 里搜 `.amdhsa_next_free_vgpr` |
| `ncu` | `rocprofv3 --kernel-trace` | 只有时长 |
| `nvidia-smi` | `rocm-smi` | — |

---

## 2. 逐算子迁移卡

按"能学到东西 / 好写进简历"排序。每张卡写清：**改什么、测什么、预期结论**。

### ① matmul —— 最值钱的一个（优先做）

这是唯一能证明你懂矩阵单元的项目。你的 FP32 SIMT 8×8 版本在 Ada 上是 51% 峰值；
在 W7900 上 FP32 向量峰值约 61 TFLOPS，但**真正的天花板是 WMMA 的 106 TFLOPS+**。

- **做 1**：FP32 SIMT 8×8 直接迁过来。预期能跑，但寄存器压力比 Ada 大（24 粒度分配 + 192 VGPR 上限），
  先加 `__launch_bounds__(256)` 再谈 tile。测出占 FP32 峰值的百分比。
- **做 2**：用 gfx11 WMMA 重写 f16 matmul。这是本项目的主体：
  - `#include <hip/hip_fp16.h>`，调 `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`
  - **lane 16–31 复制 lane 0–15 的 A/B**，否则结果错一半
  - LDS 分块要按 64 KiB 算
  - 用 `hipcc --save-temps` + `llvm-objdump -d | grep v_wmma` 确认**真的生成了 WMMA 指令**——
    没生成就说明你写的还是普通 FMA，性能不会动
- **做 3**：对比三方：FP32 SIMT / WMMA 手写 / `rocWMMA` 库。三方对齐才有说服力。
- **测**：GFLOPS、占峰值比、每波 VGPR 数、LDS 占用、occupancy 台阶。
- **预期结论**：WMMA 版本相对 FP32 SIMT 有数倍提升，但仍显著低于 NVIDIA H100 级别——原因不是"AMD 弱"，
  而是 gfx1100 没有 MFMA、没有 FP8，且 WMMA 与 VALU 在同一波内基本串行。

### ② reduction —— 最容易出"踩坑故事"

- 你的 v3–v6 用 `__shfl_down_sync` 收尾。wave32 下 32 lane 的树**正好对上**，代码基本能跑。
- **必须改**：`__ballot` 的掩码类型（64 位）。
- **要测**：v0（全 shared 树，9 次 syncthreads）→ v6（单 kernel atomic）的阶梯还在不在；LDS 只有 64 KiB，
  v0 用 256 线程 × 4 B 没问题，但如果你的实现里 tile 更大就要重算。
- **要测**：`atomicAdd` 收尾在 RDNA3 上的代价（v6 可能比 v5 慢，和 Ada 上的结论相反）。
- **结论模板**："归约的优化阶梯在两种架构上都成立，但每一步的收益不同：shared 往返在 AMD 上更贵/更便宜，
  因为 LDS 组织方式不同。"

### ③ histogram —— 原子路径的对照

- shared 私有直方图 + grid-stride 的思路通用。
- **要测**：LDS 原子（`atomicAdd` 打在 `__shared__` 上）在 gfx1100 上的吞吐；全局原子版本在 96 CU 下的争用。
- **要测**：你 585 GB/s / 87% 峰值那个数字能不能复现。skipping empty bin 的收益是否一样。
- 这是唯一"必须用原子"的课题，正好用来讲"两种架构的原子单元布局差异"。

### ④ scan —— 纯算法，最稳

- Blelloch / Hillis-Steele / 三遍法都能直接迁。wave32 下 32 lane 的 shuffle 扫描照旧。
- **要测**：Blelloch 的三遍法 vs Hillis-Steele，在 LDS 64 KiB 约束下的 block 尺寸上限。
- 这个课题适合"作为对照组"，证明不是所有算子都有架构差异。

### ⑤ vector_add —— 口径最容易翻车

- **必须重做对比**：你那组 1744 GB/s 是 N=1M（8 MB working set），在 4070 上 L2 常驻。
  W7900 有 96 MB Infinity Cache，8 MB **完全装得下**，测出来同样会超过 864 GB/s。
- **正确做法**：分三档报数据 —— IC 内（≤ 32 MB）、跨档（64–96 MB）、纯 DRAM（≥ 1 GB），
  每档标清"这个数字是 IC 带宽还是 DRAM 带宽"。只报一个数字的人，面试一问就露。
- strided 版本 11.3x 的差距应该照样成立（访存合并是通用规律）。

### ⑥ softmax —— 最快的"完成感"

- 两次归约复用 reduction 的 block_sum/block_max，直接迁。
- 只做 memory-bound 占峰值比就好，别过度设计。

---

## 3. 交付物与验收标准

做完这个项目，你的仓库里应该有：

1. `projects/p1-hip-kernels/`：六个算子的 HIP 实现，`build.sh` 一条命令编译，每个可执行文件自打对比表。
2. `README.md`：**双卡对照大表**（4070 Ti Super vs W7900，同一算子同口径），每格标占比。
3. `docs/perf-report.md`：每个算子的 roofline 重算 + 差异归因（能写的写，测不出的写"待验证"）。
4. `docs/wmma-notes.md`：WMMA lane 布局的踩坑记录（含错一半的复现方法）。
5. 一篇博客/知乎：`CUDA 算子从 Ada 迁到 RDNA3 的性能对照`。

**验收线（达不到就别写进简历）**：

- [ ] 六个算子全部在 gfx1100 上**跑通且通过 CPU 对拍**
- [ ] 每个最佳版本都给出"占理论峰值百分比"，峰值来源写清楚
- [ ] matmul 至少有一个版本**确认生成了 `v_wmma` 指令**（贴反汇编片段）
- [ ] 至少一处"和 Ada 上结论相反"的实测发现，并给出归因
- [ ] 总 GPU 小时 ≤ 35

**简历句（照这个格式写，数字化）**：

> 将 6 个手工优化 GPU 算子（含 FP32 tiled matmul、Blelloch scan、shared-histogram）
> 从 CUDA 迁移至 ROCm/HIP，在 Radeon PRO W7900（gfx1100，48 GB）上重做 Roofline 分析；
> 其中 histogram 达到 DRAM 峰值 8x%，matmul 用 RDNA3 WMMA 实现并达到 xx TFLOPS（占 WMMA 峰值 xx%）；
> 定位到 gfx11 WMMA 的 lane 复制布局与 VGPR 192 上限是主要性能差异来源。

---

## 4. 雷区

1. **别开 `-mwavefrontsize64`**。gfx1100 默认 wave32，开了之后所有 lane 级假设全变，你不是在验证性能，是在引入 bug。
2. **别照抄 CDNA（MI300）的教程**。MFMA、FP8、AITER 全都不适用；`__builtin_amdgcn_mfma_*` 直接编译失败。
3. **别信 `--pmc` 的 0**。计数器读 0 是缺数据，不是"没有访存"。先拿一个能预测的量（比如实际发射的波数）校准。
4. **别用 IC 命中率解释一切**。96 MB IC 会让小规模 benchmark 好看，写结论时必须写清 working set 大小。
5. **别改 `perf level`**。共享实例上那是运维的，动了会影响别人。
