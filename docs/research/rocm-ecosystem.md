# ROCm 生态现状调研（2026 年 11 月版）

> 目标读者：准备转行 GPU 方向、手上有一张 **48GB AMD 显卡（预判 Radeon PRO W7900 48GB，`gfx1100`，RDNA3）** 的开发者。
> 本文用于支撑后续 3–6 个月的 ROCm 学习与项目路线，因此只写"能落地的事实"：版本号、命令、仓库名、官方支持级别。

**数据基准时间：2026-11-28。** 所有"仓库内的事实"都是当天用 `git clone` 直接读源码/文档得到的（不依赖搜索引擎摘要），访问不了的官方文档站（`rocm.docs.amd.com`、`download.pytorch.org` 在本机被 fake-IP 代理拦截）以仓库内原始文档和 GitHub issue 编号为准。详见文末「附录 A：证据来源与验证方法」。

**支持级别图例（全文统一）**

| 级别 | 含义 |
|---|---|
| 🟢 **官方支持** | 在 AMD 官方兼容矩阵 / 发布说明 / 组件表里明确列出，且随版本发布测试 |
| 🟡 **社区可用** | 能跑、有实际使用者和 issue/PR，但不在官方"已测试"清单里，性能与稳定性自理 |
| 🔴 **不可用 / 不可依赖** | 官方明确不支持，或仅 CDNA（Instinct）路径存在，或工具本身不覆盖该硬件 |

---

## 1. ROCm 版本、硬件支持与 Linux/Windows 差异

### 1.1 当前版本：ROCm 10.2（10.3 在开发中）

2026 年 ROCm 换了发布体系，版本号也跳了一次，这是最容易踩坑的地方：

| 版本 | 形态 | 时间（发布 tag 提交日） | 说明 |
|---|---|---|---|
| ROCm 7.12 | 旧式（per-family release） | 2026-03-20 | |
| ROCm 7.13 | 旧式 | 2026-05-11 | 7.13 起有 `-preview` 文档流 |
| **ROCm 7.14 / 7.14.1** | **TheRock 首个生产版** | 2026-07-09 / 2026-08-19 | 迁移到 [TheRock](https://github.com/ROCm/TheRock) 构建体系；安装目录变 `/opt/rocm/core-7.14` |
| **ROCm 10.0** | 版本号跳变（"ROCm.AI"） | 2026-08-21 | 7.14 → 10.0 不是渐进升级，是**大版本跳变** |
| ROCm 10.1 | TheRock | 2026-09-25 | `stable.repo.amd.com/rocm/` 新目录布局从此开始 |
| **ROCm 10.2** | TheRock | **2026-11-06** | **当前最新生产版** |
| ROCm 10.3 | TheRock（开发中） | — | `TheRock/version.json` 在 `main` HEAD 上是 `10.3.0` |

证据：
- tag 与提交时间：`git clone https://github.com/ROCm/TheRock` 后逐个 `git fetch refs/tags/therock-*` 读 `git log -1 --format=%ci`（2026-11-28 实测）。
- 版本跳变说明：`ROCm/ROCm` 仓库 `docs/about/transition-guide-TheRock.md`：「The transition from the legacy ROCm release stream began with ROCm Core SDK 7.14.0, the first production release. **ROCm 10.0.0 is the latest production release.**」（该文件随 `ROCm/ROCm` develop 分支，HEAD 提交 `63fd839`，2026-09-01）。
- 版本碎片化提醒：`ROCm/ROCm` 的 `docs/conf.py` 里 `ROCM_VERSION = "10.0.0"`，而 TheRock `main` 的 `version.json` 是 `10.3.0` —— **两个官方仓库的"当前版本"不一致**，查版本必须看 TheRock 的 tag，不要只看 docs 站。
- 版本跳变外部报道：[Phoronix: AMD Jumps From ROCm 7.14 To ROCm 10.0 With ROCm.AI](https://www.phoronix.com/news/AMD-ROCm-10.0)、[Phoronix: AMD ROCm 10.2 Released](https://www.phoronix.com/news/AMD-ROCm-10.2)。
- 版本号不连续的原因：`ROCm/ROCm` 7.14 release notes 中有 `preview-stream-note`：「ROCm follows the versioning discontinuity that began with the 7.9.0 preview release.」

**对学习者的含义**：网上 90% 的 AMD 教程还停在 ROCm 6.x / 7.0，安装路径、包名（`rocm-*` → `amdrocm-*`）、pip 索引全都变了。**认版本时以 `therock-*` tag 为准，不要抄 ROCm 7.2 之前的命令。**

### 1.2 三种安装方式（都在 10.x 有效）

`ROCm/ROCm` 的 `docs/about/transition-guide-TheRock.md` 给出三种格式：

```bash
# ① runfile 安装器（推荐单机快装，7.14 的示例路径，把版本号换成 10.2 对应值）
curl -fsSLO https://repo.radeon.com/rocm/installer/rocm-runfile-installer/rocm-rel-7.14/rocm-installer-7.14.0-5.run
bash rocm-installer-7.14.0-5.run

# ② DEB/RPM（amdrocm-* 包名，apt/dnf 走 repo.amd.com）
# ③ pip 多架构安装（TheRock 新方式，可选单 GPU 目标，见 1.3）
```

安装目录与包名变化（`transition-guide-TheRock.md` 原表）：

| 项目 | ROCm Core SDK（10.x） | ROCm legacy（≤7.2） |
|---|---|---|
| 安装目录 | `/opt/rocm/core-10.0` | `/opt/rocm-7.2/` |
| 包名前缀 | `amdrocm-{component}` | `rocm-*` / `roc*` / `hip*` |
| extras 目录 | `/opt/rocm/extras-10/` | N/A |

### 1.3 pip 安装 ROCm + PyTorch（`gfx1100` 专用，关键命令）

TheRock 的**多架构发布**把 host 代码和 GPU kernel pack 拆开，用 pip extra 选卡：`[device-gfx1100]`。同一条命令换 extra 就能换卡，不再需要找 per-family 索引。

```bash
# 稳定通道（ROCm 10.2 时代的新布局；10.1 起在此）
export ROCM_INDEX=https://stable.repo.amd.com/rocm/whl-next/
# 内测/每日构建通道：https://nightly.repo.amd.com/rocm/whl-next/

# ① ROCm 运行时 + 开发包 + gfx1100 kernel（不要 device-all，会白下几十 GB）
pip install --index-url ${ROCM_INDEX} "rocm[libraries,devel,device-gfx1100]"

# ② PyTorch（2.12 是 ROCm 10.0 验收的版本）
pip install --index-url ${ROCM_INDEX} "torch[device-gfx1100]==2.12.0+rocm10.0.0"
pip install --index-url ${ROCM_INDEX} "torchvision[device-gfx1100]==0.27.0+rocm10.0.0"

# ③ 初始化 + 让 build 找到 pip 装的 SDK
rocm-sdk init
export ROCM_PATH=$(rocm-sdk path --root)
export PATH=$(rocm-sdk path --bin):${PATH}
```

- 命令来源：`ROCm/TheRock` 的 `RELEASES.md`（`torch[device-gfx1100]` 示例明确写了 gfx1100），以及 vLLM 仓库 `docs/getting_started/installation/gpu.rocm.inc.md`（`Dockerfile.rocm_base` 的 pin：`torch[device-${GPU_ARCH}]==2.12.0+rocm10.0.0`、`ROCM_INDEX=https://stable.repo.amd.com/rocm/whl-next/`）。
- 旧索引仍可用（ROCm ≤7.14 与 10.0 RC）：`https://repo.amd.com/rocm/whl-multi-arch/`（`TheRock/docs/packaging/legacy_multi_arch_releases.md`）。
- 目前还有产品线分索引：`/rocm/core/whl-next/`、`/rocm/pytorch/whl-next/`、`/rocm/jax/whl-next/`（`TheRock/docs/ci/s3_buckets.md`）。
- PyTorch 官方侧：`pytorch/pytorch` 的 CI 已用 `rocm10.1`、`rocm10.2` 的 manylinux builder 镜像（`.github/workflows/build-manywheel-images.yml`，HEAD 2026-11-27），nightly 索引走 `https://download.pytorch.org/whl/nightly/rocm-preview/rocm/`（同文件 L95）。也就是说 **ROCm 10.x 时代的 PyTorch 主要由 AMD 的 `whl-next` 索引分发**，pytorch.org 侧是 nightly/preview 通道。
- 版本可用性核实：`git ls-remote --tags https://github.com/pytorch/pytorch` → 存在 `v2.12.0`、`v2.12.1`。

### 1.4 官方支持的 GPU 清单（`gfx1100` 在列）

`ROCm/ROCm` 的 `docs/about/include/hardware-support-table.md`（10.x 主线）：

| 系列 | 代表卡 | LLVM target | 架构 | 对你的意义 |
|---|---|---|---|---|
| Instinct MI350 | MI355X / MI350X / MI350P | `gfx950` | CDNA4 | 生态最完整（AITER/CK 全量） |
| Instinct MI300 | MI325X / MI300X / MI300A | `gfx942` | CDNA3 | 教程/benchmark 默认平台 |
| Instinct MI200 | MI250X / MI250 / MI210 | `gfx90a` | CDNA2 | 老但仍在矩阵内 |
| Radeon AI PRO R9000 | R9700S / **R9700** / R9600D | `gfx1201` | RDNA4 | 32GB 新卡，AITER "Experimental" |
| Radeon RX 9000 | RX 9070 XT / 9070 GRE / 9060 XT… | `gfx1201` / `gfx1200` | RDNA4 | 消费卡 |
| **Radeon PRO W7000** | **W7900 Dual Slot / W7900 / W7800 48GB** / W7800 | **`gfx1100`** | **RDNA3** | **← 本文目标卡** |
| Radeon PRO W7700 | W7700 | `gfx1101` | RDNA3 | |
| Radeon RX 7000 | 7900 XTX / 7900 XT / 7900 GRE | `gfx1100` | RDNA3 | 同 die，教程可互通 |
| Radeon PRO V / W6000 | V710 / V620 / W6800 | `gfx1101` / `gfx1030` | RDNA2 | |
| Ryzen AI Max / AI 300 | AI Max+ 395 (8060S)、AI 9 HX 370… | `gfx1151` / `gfx1150`… | RDNA3.5 APU | 统一内存机，不是本文目标 |

`gfx1100` 的支持级别（**这是本文最重要的一条结论**）：

- **🟢 官方支持**：在 ROCm 10.x 硬件矩阵内；TheRock `SUPPORTED_GPUS.md` 的 Linux 与 Windows 两张表里，`gfx1100` 三列全绿（**Build Passing ✓ / Sanity Tested ✓ / Release Ready ✓**）——即"发布流程内被测试"。
- 但**生态深度是第二梯队**：Instinct（`gfx942`/`gfx950`）是第一优先级，Radeon 属于"能跑、工具链/内核库覆盖不全"。具体差距见第 2、5 节。

> 待同事确认的一点：48GB + RDNA3 的组合对应 **Radeon PRO W7900 48GB（含 "Dual Slot" 版）** 和 **W7800 48GB**，两者都是 `gfx1100`。拿到机器后第一件事是 `rocminfo | grep -m1 gfx` 确认 target 字符串，再决定后面所有编译参数（`-DGPU_TARGETS=gfx1100`）。

### 1.5 Linux vs Windows 的真实差异（差距很大，别在 Windows 上死磕）

| 维度 | Linux | Windows 11（25H2） |
|---|---|---|
| 官方 OS 矩阵 | Ubuntu 26.04 / 24.04.4 / 22.04.5；RHEL 10.2 / 9.8；Debian 13 / 12；SLES 15.7 / 16 | 仅 **Windows 11 25H2**（Radeon/Ryzen 表内，无 Server 版） |
| 支持组件数 | 全栈（含 RCCL、rocprofiler-sdk、rocprofiler-compute、amd-smi、rocminfo） | **官方兼容矩阵只列 21 个组件**：数学库（CK 1.2.0 / hipBLAS / hipBLASLt / MIOpen / rocBLAS / rocFFT / rocSPARSE…）+ HIP / HIPIFY / LLVM |
| 多卡通信（RCCL） | 🟢 有（RCCL 2.30.7） | 🔴 TheRock Windows 状态表标 `rccl = Unsupported` |
| 性能分析 | 🟢 rocprofv3 / ROCm Compute Profiler / ROCm Systems Profiler | 🔴 `rocprofiler-sdk`、`rocprofiler-compute`、`rocprofiler-systems`、`aqlprofile` 全部 `Unsupported` |
| 设备查询/监控 | `rocminfo`（1.0.0）、`amd-smi`（27.0.0）、`rocm-smi` | 🔴 `rocminfo`、`amdsmi`、`rocm_smi_lib` 标 `Unsupported` |
| 调试器 | ROCgdb 16.3 / rocdbgapi 0.80.0 | 🔴 rocgdb、rocr-debug-agent `Unsupported` |
| `HSA_OVERRIDE_GFX_VERSION`（伪装架构） | 可用（llama.cpp 文档明确给出用法） | 🔴 官方 issue #2654：**Windows 上不支持** |
| 主流推理框架 | vLLM / SGLang 官方路径（Docker + ROCm） | 🟡 基本只能 llama.cpp / DirectML / 少量预编译轮子 |

证据：
- OS 矩阵：`ROCm/ROCm` `docs/about/include/os-support-table.md`（Radeon/Ryzen tab 里 Windows 仅 `11 25H2`）。
- Windows 组件清单：`ROCm/ROCm` `docs/compatibility/include/core-sdk-components-windows.rst`（21 个条目，逐条解析计数）。
- Windows 不支持项：`ROCm/TheRock` `docs/development/windows_support.md` 的 `Supported` 表（`rccl`/`rocprofiler-*`/`amdsmi`/`rocminfo`/`ROCR-Runtime` 均 `❌ Unsupported`），且文件开头自述「While Windows source builds of TheRock (including PyTorch!) are working for some expert developers, this support is relatively new and **not yet mature**」。
- `HSA_OVERRIDE_GFX_VERSION` 在 Windows 不可用：[ROCm/ROCm issue #2654](https://github.com/ROCm/ROCm/issues/2654)（llama.cpp `docs/build.md` 直接引用该 issue）。

**结论**：`gfx1100` 的学习/调优主线必须放在 **Linux（Ubuntu 24.04 或 26.04）**。Windows 只适合当"能跑 llama.cpp 的演示机"。如果远程实例只有 Windows（`developer.amd.com.cn` 类平台有时给 Windows + Adrenalin），优先申请 Linux 或 WSL2（TheRock 有 `docs/development/wsl_rocdxg.md` 的 WSL 路径，但性能分析与多卡仍受限）。

---

## 2. 框架栈状态：谁能跑、谁只是"听说过"

### 2.1 一页总表

| 组件 | 当前版本 | `gfx1100` 官方状态 | 关键限制 |
|---|---|---|---|
| **PyTorch** | 2.12.0 / 2.12.1 | 🟢 官方（ROCm 10.0 验收版本） | 必须用 AMD 索引的 `torch[device-gfx1100]`，PyPI 上的 `torch` 是 CUDA 版 |
| **JAX** | 0.10.0（ROCm 7.14 验收）/ 0.11.x dev | 🟢 官方 | `jax_rocm10_plugin`，生态小 |
| **vLLM** | 0.23.x（ROCm 7.14 验收）；wheels 按 `rocm100` 变体发布 | 🟢 官方（`gfx1100` 写在 requirements 里） | 预编译轮子**只给 Python 3.14**；RDNA3 上很多 CK/ASM 内核走不了，退化到 Triton 路径 |
| **SGLang** | 0.5.13（ROCm 7.14 验收）；文档给 v0.5.23 | 🟡 社区可用（文档以 MI300X 为中心） | 需从源码编 `sgl-kernel`（`python/setup_rocm.py`）或直接用 Docker |
| **llama.cpp** | 每日更新（HEAD 2026-11-27） | 🟢 官方（HIP 后端，README 用 `gfx1100` 当例子） | 性能不如 vLLM，但最容易在 Windows/Linux 跑通 |
| **Transformers** | 跟随主版本 | 🟢 纯 Python，无 ROCm 特化 | 慢，只用来对齐正确性 / 加载权重 |
| **bitsandbytes** | 0.50.x | 🟢 "official support for … AMD GPUs"（安装文档明写） | 量化 kernel 在 RDNA 上覆盖不完整，先跑 `python -m bitsandbytes` 自检 |
| **DeepSpeed** | 0.18.x | 🟡 ROCm 有 CI（`amd-mi200`），README 写 "AMD: MI100 and MI200" | **官方只列 CDNA**；gfx1100 要自己 hipify/编译，部分算子回退 CPU |
| **AITER** | v0.1.12.post1+（HEAD 2026-11-27） | 🟡 **Experimental**（W7900 明确列为 experimental） | 绝大多数 CK / ASM 内核是 **CDNA only**；RDNA 上可用的是 Triton / FlyDSL 内核 |
| **FlashAttention（上游）** | FA2 / FA3 | 🔴 无 ROCm 后端（FA3 是 Hopper 专用） | AMD 上不要装它，见 2.3 |
| **Composable Kernel** | 1.2.0 | 🟡 库本身支持 `gfx1100` 编译，但 **FMHA/FA 样例以 CDNA、gfx12/gfx1250 为主** | 默认 `GPU_TARGETS=gfx908;gfx90a;gfx942`，RDNA3 必须显式 `gfx1100` |
| **hipBLASLt** | 1.4.1 | 🟢 README 支持卡列表含 `gfx110x` | RDNA3 上调优过的 tile 配置比 CDNA 少 |
| **rocBLAS** | 5.6.0 | 🟢 | gfx11 上是最稳的 GEMM 基线 |
| **MIOpen** | 3.6.0 | 🟢 | 卷积/BN/Norm，视觉类任务用 |
| **RCCL** | 2.30.7 | 🟢 Linux；🔴 Windows 无 | 单卡用户基本用不到（你的卡是单卡 48GB） |

版本号来自 `ROCm/ROCm` `docs/compatibility/include/core-sdk-components-linux.rst`（`ROCM_VERSION=10.0.0` 的表）与各仓库 HEAD。

### 2.2 vLLM：ROCm 上最值得投入的推理引擎

vLLM 仓库 `docs/getting_started/installation/gpu.rocm.inc.md`（HEAD 2026-11-27）的原文要点：

- 支持的 ROCm：**6.3+**；**预编译轮子对应 ROCm 10.0**（变体名 `rocm100`），`rocm72`/`rocm700` 保留给旧版。
- 支持的 GPU 列表（原文）：`MI200s (gfx90a), MI300 (gfx942), MI350 (gfx950), **Radeon RX 7900 series (gfx1100/1101)**, Radeon RX 9000 series (gfx1200/1201), Ryzen AI MAX / AI 300 Series (gfx1151/1150)`。→ **`gfx1100` 是官方支持列表里的**。
- 轮子安装（注意 Python 3.14 陷阱）：

```bash
uv venv --python 3.14 --seed --managed-python && source .venv/bin/activate
uv pip install vllm --extra-index-url https://wheels.vllm.ai/rocm/ --upgrade
# 指定版本 + ROCm 变体：
uv pip install vllm==0.18.0 --extra-index-url https://wheels.vllm.ai/rocm/0.18.0/rocm700
# nightly（带 commit）：
uv pip install --pre vllm --extra-index-url https://wheels.vllm.ai/rocm/nightly/${VLLM_ROCM_VARIANT} --index-strategy unsafe-best-match
```

> ⚠️ 原文警告：**ROCm 轮子只有 Python 3.14 版本**；用 3.12/3.13 时会"静默回退"到 PyPI 的 CUDA 轮子，然后在 AMD 卡上炸 `libcudart.so: cannot open shared object file`。这是新手最常见的第一个坑。

- 用 `pip` 而不是 `uv` 会因 `--extra-index-url` 的合并策略装错版本，官方推荐 `uv`。
- 从源码构建：`VLLM_USE_PRECOMPILED=1 python3 setup.py develop` 可只改 Python 代码（改 C++/HIP 内核则必须全量编译）；全量编译按 `docker/Dockerfile.rocm_base` 的 pin 走（ROCm 10.0 + torch 2.12.0 + torchvision 0.27.0）。

### 2.3 FlashAttention 在 AMD 上的替代（重点，别浪费时间）

| 方案 | 状态 | 说明 |
|---|---|---|
| 上游 `Dao-AILab/flash-attention`（FA2/FA3） | 🔴 不可用 | FA3 绑定 Hopper/H100；无 ROCm 后端。装了只会编译失败 |
| `ROCm/flash-attention`（fork） | 🟡 参考代码 | 存在（HEAD 2026-11-14），但 README 仍是上游原文 + FA3 beta 说明，实际是 AMD 内部移植分支，不建议当主线学习对象 |
| **AITER**（`ROCm/aiter`） | 🟡 在 RDNA 上 Experimental | MHA / MLA / Paged Attention / Fused MoE / GEMM / RMSNorm / RoPE 都在里面；**vLLM 在 ROCm 上的默认 attention 后端**、SGLang ROCm Docker 的默认后端；但 RDNA 上"most CK and ASM kernels are CDNA-only"，能跑的是 Triton / FlyDSL 内核 |
| **CK FMHA**（`ROCm/composable_kernel` → `example/ck_tile/01_fmha`） | 🟡 gfx11 非重点 | 样例与 README 的 FP8/TDM 讨论集中在 `gfx942/gfx950/gfx12/gfx1250`；要跑必须 `../script/cmake-ck-dev.sh .. gfx1100` 显式指定 |
| **Triton FA**（vLLM 的 `TRITON_ATTN` 后端） | 🟢 事实上的主力 | gfx1100 上最现实的高性能 attention 路径；相关性能修复持续在 vLLM 里合（例：[PR #60084 Restore 32-bit buffer addressing for TRITON_ATTN KV cache views](https://github.com/vllm-project/vllm/pull/60084)） |
| `kernels-community/aiter-flash-attn`（HF Hub） | 🟡 可试 | HuggingFace 上的打包版 AITER FA 内核（含 `flash_attn_triton_amd`），适合做对比基准 |

一句话：**在 `gfx1100` 上学 attention 优化，正确路线是 "Triton 手写 → 对照 vLLM 的 TRITON_ATTN → 读 AITER 的 RDNA 内核"，而不是去移植 CUDA FlashAttention。**

### 2.4 训练侧（如果路线里要带一点训练）

- PyTorch 单卡/小规模 DDP 在 ROCm 10 + gfx1100 可用（🟢）。
- DeepSpeed：README 明确 "AMD: MI100 and MI200"，且 CI 只跑 `amd-mi200`；gfx1100 属于 **🟡 自己编译、算子可能回退**。Zero-Offload/CPU offload 在 RDNA 上意义不大（单卡 48GB 够用）。
- bitsandbytes：安装文档写 "We provide official support for NVIDIA GPUs, **AMD GPUs**, Intel XPUs, Apple Silicon, and Intel Gaudi"，并有独立的 `AMD ROCm` 章节（PyPI 安装 + 源码编译）；但 4-bit kernel 在 RDNA 的实测吞吐要自己测。
- 微调建议：优先 `LoRA + Transformers/PEFT` 跑通，再考虑 bnb 4bit；不要一上手就碰 Megatron/FSDP 全参。

---

## 3. 关键优化技术栈与学习路径

### 3.1 五层栈（从下往上，按"在 gfx1100 上是否值得投入"排序）

| 层 | 技术 | 版本 | `gfx1100` 可用性 | 学到什么程度够求职 |
|---|---|---|---|---|
| L1 | **HIP / C++** | HIP 10.0.0，HIPIFY 10.0.0，LLVM 24.0.0 | 🟢 | 能写 vector add → reduce → softmax → GEMM（shared memory tiling + double buffer），会用 `__launch_bounds__`、LDS bank conflict、`rocprofv3` 验证 |
| L2 | **Triton（+ Gluon）** | upstream triton（HEAD 2026-11-27，`third_party/amd` 为 AMD 后端） | 🟢 | 能写 fused softmax / layernorm / FA 前向，会 `tl.dot` + `num_warps` + autotune；理解 AMD 上 `matrix cores = WMMA`（RDNA3 无 MFMA） |
| L3 | **Composable Kernel (CK / ck_tile)** | 1.2.0 | 🟡 | 能改 CK tile 的 GEMM/FMHA 样例、写自己的 pipeline；看得懂 `generate.py` 的 kernel 实例化 |
| L4 | **AITER / FlyDSL / ASM** | v0.1.12.post1+ | 🟡（RDNA 上仅 Triton/FlyDSL 路径） | 读得懂 AITER 的 op 实现与 benchmark，能给 RDNA 贡献一个内核或用例 |
| L5 | **库层调优**：rocBLAS 5.6.0 / hipBLASLt 1.4.1 / MIOpen 3.6.0 / RCCL 2.30.7 / rocWMMA 2.2.1 | 见左 | 🟢（RCCL 仅 Linux 多卡） | 会用 rocBLAS/hipBLASLt 做 GEMM 基线对比，知道什么时候不该自己写 GEMM |

**RDNA3 与 CDNA 的硬件差异必须早点搞清楚**（这决定了你抄谁的代码）：

| | CDNA3 `gfx942`（MI300X） | **RDNA3 `gfx1100`（W7900）** |
|---|---|---|
| 矩阵指令 | **MFMA**（matrix core，支持 fp8/bf16/fp16） | **WMMA**（`v_wmma_*`，bf16/fp16/fp8 的覆盖与 tile 形状不同） |
| Wavefront | 64 | 32（wave32 为主） |
| LDS | 64KB/CU 级别 | 较小，需更细的 swizzle |
| 生态内核 | AITER CK/ASM 全量 | 大量 CK/ASM 内核**不可用**（AITER README 明确） |

所以：**看到 `mfma` 相关教程要立刻意识到"这张卡上没有"**。这也是第 5 节"机会点"的根源。

### 3.2 Triton AMD 后端现状

- 上游 `triton-lang/triton` **自带 AMD 后端**（`third_party/amd`，含 `backend/compiler.py`），即 Triton 官方支持 AMD，不需要装魔改版（🟢）。
- 新增低层方言 **Gluon**，而且已经有 AMD 专属 API 页面：`docs/gluon/api/amd.rdna3.rst`、`amd.rdna4.rst`、`amd.cdna3/4/5.rst`。其中 **RDNA3 目前只暴露 `wmma` 一个入口**（`triton.experimental.gluon.language.amd.rdna3`），说明 RDNA3 的 Gluon 生态刚起步 → 既是坑也是贡献窗口。
- AMD 还维护 fork `ROCm/triton`（大量 `release/3.x`、`FA_*` 实验分支，AITER 的 Triton 依赖即走这里），线上文档也指向 `ROCm/triton/tree/rocm_env`（SGLang 文档引用）。
- 学习路径：`triton` 官方 tutorial（fused attention / matmul）→ 在 gfx1100 上跑通并用 `rocprofv3` 看 kernel 时间 → 改 tuning（`num_warps`、`num_stages`、`BLOCK_M/N/K`）→ 读 Gluon 的 RDNA3 `wmma` 用法。

### 3.3 CK 与 ISA 层

- CK README 的构建入口：`../script/cmake-ck-dev.sh .. gfx1100`，或 CMake `-DGPU_TARGETS="gfx1100"`；**默认 `GPU_TARGETS` 是 `gfx908;gfx90a;gfx942`**，不改就白编。
- CK 对 RDNA3 的价值：读代码学 tile 编程（`fmha_fwd_kernel.hpp` 的 pipeline 抽象、epilogue 融合），以及 `rocWMMA`（2.2.1）在 RDNA3 上的用法。
- ISA/汇编层：`llvm-mc`/`roc-objdump` 反汇编 kernel，配合 RGP（图形管线）或 rocprofv3 的 PC sampling（RDNA 支持有限）。AITER 有 `docs/isa_kernel_optimization.md`，是少见的 AMD ISA 优化文档。

### 3.4 RCCL / 多卡

你是单卡 48GB，RCCL（2.30.7）暂时只在"了解 TP/PP 概念"层面需要。但如果能接触到多卡实例，跑一次 `rccl-tests` 是很好的加分项（`rocprofv3 --rccl-trace --sys-trace -- <app>` 可直接抓 RCCL 调用）。

---

## 4. 性能分析工具：RDNA3 上你能用哪个（结论很反直觉）

### 4.1 工具清单与 `gfx1100` 可用性

| 工具 | 版本 | 用途 | `gfx1100` 结论 |
|---|---|---|---|
| **rocprofv3**（ROCprofiler-SDK） | 1.3.5 | kernel/API trace、计数器、PC sampling、RCCL/hipFile trace、rocpd 数据库 | 🟡 主力可用：trace 类没问题；硬件计数器在 RDNA 上覆盖不如 CDNA，先 `--list-counters` 确认 |
| rocprof / rocprofv2 / roctracer | — | 旧工具 | 🔴 **官方已进入退场流程**："end of life for ROCprofiler V1/V2 and ROCTracer within nine months after the ROCm 7.0 release, aligning with Q1 2026"（`rocprofiler-sdk` README） |
| **ROCm Compute Profiler**（原名 Omniperf） | 3.8.0 | kernel 级 counter + **roofline** + speed-of-light | 🔴 **官方原文：面向 MI300/MI200/MI100，"Development is in progress to support Radeon™ (RDNA) GPUs"** → 别指望它在 gfx1100 出 roofline |
| ROCm Systems Profiler（原名 Omnitrace） | 1.8.0 | 整应用 trace（CPU+GPU，含 MPI） | 🟡 Linux 可用，RDNA 上主要是 host/API 时间线价值 |
| `rocminfo` | 1.0.0 | 查 agent/target/队列 | 🟢 `rocminfo | grep -m1 gfx` 第一条命令 |
| `amd-smi`（AMD SMI） | 27.0.0 | 监控/管理（功耗、温度、显存、分区） | 🟢 Linux；Windows 标 Unsupported |
| `rocm-smi` | （rocm_smi_lib） | 老监控脚本 | 🟢 但正在被 `amd-smi` 取代 |
| **RGP（Radeon GPU Profiler）** | **v2.7.1**（repo HEAD 2026-10-05） | 硬件 thread trace、wave 级可视化 | 🔴 **只覆盖 DirectX12 / Vulkan**，支持 RX 7000（gfx1100）、Windows 11 + Ubuntu 24.04（仅 Vulkan）→ **不适用 HIP compute** |
| `rocm_bandwidth_test` | 独立 repo | 实测 HBM/显存带宽 | 🟢 自建 roofline 的带宽实测来源 |
| Nsight Compute / Nsight Systems | — | NVIDIA 专属 | 🔴 不可用（`ncu` 无 AMD 后端） |

### 4.2 rocprofv3 实用命令（直接抄）

```bash
# 1) kernel 时间线（最重要）
rocprofv3 --kernel-trace --output-format csv -- ./my_app

# 2) HIP + HSA + 内存拷贝全 trace，生成 rocpd 数据库（可转 Perfetto）
rocprofv3 --sys-trace --output-format rocpd -- ./my_app
rocpd convert --input my_app.rocpd --format pftrace   # 用 Perfetto 看时间线

# 3) 计数器（先列可用计数器，RDNA3 上别预设存在）
rocprofv3 --list-counters
rocprofv3 --pmc --pmc-derive -- ./my_app

# 4) 统计汇总（看 top kernel）
rocprofv3 --stats --hip-trace --output-format csv -- ./my_app

# 5) 多卡/RCCL 场景
rocprofv3 --rccl-trace --sys-trace -- ./train.py

# 6) ROCTx 标注区间（在代码里插 roctxRangePush/Pop 后只抓指定区间）
rocprofv3 --kernel-trace --roctx-trace -- ./my_app
```

（选项来自 `rocm-systems/projects/rocprofiler-sdk/source/docs/how-to/using-rocprofv3.rst`，HEAD 2026-11-27；ROCm 7.14 起 PyTorch Profiler 的 ROCm 后端也换成了 `rocprofiler-sdk`，替代旧的 roctracer 路径。）

### 4.3 在 gfx1100 上做 roofline 的正确姿势（官方工具不给，就自己量）

因为 ROCm Compute Profiler 的 RDNA 支持还在开发，`gfx1100` 的 roofline 建议**自建**，这反而是一个能写进简历的小项目：

1. **实测带宽**：`rocm_bandwidth_test`（或自己写 HIP copy kernel）拿到 GB/s 上限；
2. **实测算力**：Triton/rocBLAS 跑大矩阵乘，按 `2*M*N*K / t` 得 TFLOPS，分别测 fp16（WMMA）与 fp32；
3. **算 kernel 的算术强度**：`AI = FLOPs / Bytes`（例如 decode 阶段 attention 是极低 AI 的 memory-bound，prefill 是高 AI 的 compute-bound）；
4. **画图**：用实测带宽/算力两条斜线，把 `rocprofv3 --stats` 得到的每个 kernel 的 AI 与达到的 TFLOPS 打点；
5. **校准**：W7900 48GB 的厂商标称带宽/算力只作参考，**必须用第 1、2 步的实测值**作图。

这套流程的价值：面试时能讲清 "为什么 decode 阶段优化方向是 KV cache 布局/量化，而不是换 GEMM tile"。

---

## 5. gfx1100 上"坑多、缺人、容易出成果"的方向（求职/开源贡献机会点）

这一节全部是**带链接的真实 issue/PR/文档原文**，不是我的推测。

### 5.1 已经存在的具体缺口（可直接当项目选题）

| # | 缺口 | 证据（链接 + 时间） | 门槛 | 产出形态 |
|---|---|---|---|---|
| 1 | **RDNA3 上 fp8 KV cache 比 bf16 还慢**：`compressed-tensors` 静默启用 fp8 KV cache，导致 paged decode attention 在 gfx1100 上严重掉速 | [vllm-project/vllm#56992](https://github.com/vllm-project/vllm/issues/56992)（`[Performance][ROCm][gfx1100]`，2026） | 中（要读 KV cache 布局 + Triton attention） | PR：加 `gfx11` 的启发式判断/回退，或写专用 fp8 decode kernel + 数据 |
| 2 | **ROCm 10.0 的 clang 让 WMMA W4A16 GEMM 慢 4 倍**（同源码、同指令数、同 LDS/寄存器，相对 ROCm 7.13 回归） | [ROCm/TheRock#10272](https://github.com/ROCm/TheRock/issues/10272)（`[AMDGPU][gfx1100]`，2026） | 高（要会用 llvm-mca/roc-objdump 比对 codegen） | bug report + 最小复现 + 后端 patch；这是"编译器层"的高含金量成果 |
| 3 | **RDNA3 缺原生 MXFP4（含 MoE）HIP 内核**（社区 PR 正在补） | [vllm-project/vllm#46676](https://github.com/vllm-project/vllm/pull/46676)（`[KERNEL][ROCm] Native HIP MXFP4 (Compressed+Quark) (dense+MoE) for RDNA3`） | 高 | 内核 + 精度/性能对照表 |
| 4 | **TRITON_ATTN 的 KV cache 视图需要 32-bit 寻址**（ROCm 性能修复系列） | [vllm-project/vllm#60084](https://github.com/vllm-project/vllm/pull/60084)（`[ROCm][Perf] Restore 32-bit buffer addressing…`） | 中 | 性能 PR，附带 nsys/rocprof 前后对比 |
| 5 | **AITER 在 RDNA 上大量内核不可用**：CK 与手写 ASM 内核 CDNA-only，RDNA 只有 Triton/FlyDSL 路径，官方标注 "Ongoing RDNA optimization work — attention, MoE, GEMM and beyond — lands here first" | [ROCm/aiter README](https://github.com/ROCm/aiter)（HEAD 2026-11-27，Supported Hardware 表） | 中→高 | 给 AITER 补一个 RDNA 可用的 Triton 内核 + benchmark |
| 6 | **性能分析工具在 RDNA 上断层**：ROCm Compute Profiler 只覆盖 Instinct，"RDNA support in progress"；RGP 只做 DX12/Vulkan | [rocprofiler-compute what-is 文档](https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-compute/docs/what-is-rocprof-compute.rst) / [RGP README](https://github.com/GPUOpen-Tools/radeon_gpu_profiler) | 中 | 开源小工具：gfx1100 roofline 脚本（见 4.3）、`rocprofv3` 结果可视化 |
| 7 | **CK FMHA 对 gfx11 支持薄弱**：样例与优化集中在 gfx90a/942/950 与 gfx12/gfx1250 | [CK fmha README](https://github.com/ROCm/composable_kernel/blob/develop/example/ck_tile/01_fmha/README.md)（HEAD 2026-11-25） | 高 | 把某个 fmha 配置在 gfx1100 上跑通并给出 tuning 报告 |
| 8 | **Windows 生态几乎是空白**（无 RCCL/rocprofiler/rocminfo/amdsmi，`HSA_OVERRIDE_GFX_VERSION` 不可用） | [TheRock windows_support.md](https://github.com/ROCm/TheRock/blob/main/docs/development/windows_support.md) / [ROCm#2654](https://github.com/ROCm/ROCm/issues/2654) | 低→中 | Windows 下 llama.cpp/vLLM 的可用性实测报告（中文社区极缺） |

### 5.2 我建议的 3 个主攻方向（按"出成果概率 × 求职含金量"排序）

1. **Triton（+Gluon）写 RDNA3 的 decode/MoE/量化内核，并对齐 AITER**
   - 为什么：RDNA3 没有 MFMA，所有 CDNA 内核都抄不了 → 真正缺人；AITER 官方明说 RDNA 工作"lands here first"；Triton 官方支持 AMD，学习曲线比 HIP 平缓。
   - 可交付：`flash decode`（fp16/bf16 + fp8 KV cache）Triton kernel，对比 vLLM `TRITON_ATTN` 的吞吐；或 MXFP4 MoE 的 Triton 实现。
   - 直接撞上 #1、#3、#5。

2. **vLLM ROCm 后端在 gfx1100 上的性能修复与量化**
   - 为什么：vLLM 是 ROCm 上最活跃的推理栈，gfx1100 在官方支持列表里，issue 有明确标签 `[ROCm][gfx1100]`，从"复现 + 提数据"开始就能进入社区。
   - 可交付：issue 复现脚本 + 前后 benchmark 表 + PR（哪怕是启发式回退）。
   - 直接撞上 #1、#4。

3. **编译器 / 工具链层小切口（含 profiling 工具补齐）**
   - 为什么：`#10272`（WMMA GEMM 4x 回归）这类问题**极少有人啃**，一旦能给出最小复现和 codegen diff，认可度极高；同时 RDNA 的 roofline 工具是真空。
   - 可交付：最小复现仓库 + `roc-objdump`/`llvm-mca` 对比 + TheRock issue 跟帖；或 gfx1100 roofline 脚本（`rocprofv3 --stats` → 图）。
   - 直接撞上 #2、#6。

> 不建议的方向（时间黑洞）：上游 FlashAttention 移植、Megatron/FSDP 全参训练、RCCL 多卡调优（单卡无环境）、Windows 深度适配（官方自己没做完）。

---

## 6. 8–12 个可直接跑起来的开源仓库（按难度排序）

难度：★ = 一周内能出东西；★★ = 需要 2–4 周；★★★ = 需要 1–3 个月持续投入。

| # | 仓库 | 难度 | 在 gfx1100 上练什么能力 | 上手入口 |
|---|---|---|---|---|
| 1 | [ROCm/rocm-examples](https://github.com/ROCm/rocm-examples) | ★ | HIP 基础：vector add、reduce、矩阵转置、occupancy 调参 | `hipcc` 直接编；配合 `rocminfo` 确认 `gfx1100` |
| 2 | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | ★ | HIP 后端构建、量化 GGUF/K-quant、单卡推理性能基线 | `cmake -DGGML_HIP=ON -DGPU_TARGETS=gfx1100`（README 里就是 gfx1100 例子） |
| 3 | [ROCm/HIP](https://github.com/ROCm/HIP) + [ROCm/HIPIFY](https://github.com/ROCm/HIPIFY) | ★★ | HIP 与 CUDA 的 API/语义差异、`hipify-clang` 迁移真实项目 | 把一个小 CUDA 项目 hipify 后跑在 gfx1100 |
| 4 | [triton-lang/triton](https://github.com/triton-lang/triton) | ★★ | Triton 编程模型 + AMD 后端（`third_party/amd`）+ Gluon（`docs/gluon/api/amd.rdna3.rst`） | 官方 tutorial 的 fused attention/matmul，`num_warps`/`BLOCK_*` autotune |
| 5 | [ROCm/composable_kernel](https://github.com/ROCm/composable_kernel) | ★★★ | CK / ck_tile 的 GEMM、FMHA 管线；tile 编程与 codegen | `../script/cmake-ck-dev.sh .. gfx1100`；`example/ck_tile/01_fmha` |
| 6 | [ROCm/aiter](https://github.com/ROCm/aiter) | ★★★ | AMD 生产级内核库（Triton/CK/ASM 三后端）；attention/MoE/量化；RDNA 贡献入口 | `docs/installation.rst`、`op_tests/`、`docs/isa_kernel_optimization.md` |
| 7 | [vllm-project/vllm](https://github.com/vllm-project/vllm) | ★★ | 推理引擎架构、PagedAttention、ROCm attention 后端选择、量化与 KV cache | `docs/getting_started/installation/gpu.rocm.inc.md`；`VLLM_USE_PRECOMPILED=1` 只改 Python |
| 8 | [sgl-project/sglang](https://github.com/sgl-project/sglang) | ★★★ | 另一套推理栈（RadixAttention）、`sgl-kernel` 的 ROCm 编译 | `docs/docs/hardware-platforms/amd_gpu.mdx`（`setup_rocm.py` + `[all_hip]`） |
| 9 | [ROCm/ATOM](https://github.com/ROCm/ATOM) | ★★★ | 基于 AITER 的轻量推理引擎（FlyDSL mono kernel、P/D 分离）；**已有 RDNA4(gfx1201) experimental 支持**，可参照做 gfx1100 | README 的 recipes（`recipes/Qwen3-8B-FP8.md` 等）+ benchmark dashboard |
| 10 | [ROCm/rocm-systems](https://github.com/ROCm/rocm-systems) | ★★ | 性能分析源码：`projects/rocprofiler-sdk`（rocprofv3）、`projects/rocprofiler-compute`（roofline）、`projects/rccl` | `rocprofiler-sdk/source/docs/how-to/using-rocprofv3.rst`；把 roofline 脚本接到自己的 kernel 上 |
| 11 | [ROCm/rocm-libraries](https://github.com/ROCm/rocm-libraries) | ★★★ | hipBLASLt（1.4.1）/ rocBLAS（5.6.0）/ MIOpen（3.6.0）/ CK 的源码级调优（Tensile 装配、kernel selection） | 从 `projects/hipblaslt` 的客户端 example 入手，对比 rocBLAS 结果 |
| 12 | [pytorch/ao](https://github.com/pytorch/ao)（torchao） | ★★ | 量化算法与 kernel（int4/fp8、量化 GPTQ/AWQ），和 bnb 互补 | `torchao` 的 quantize API + gfx1100 实测 |

> 备选观察对象（不占主表名额）：[ROCm/flash-attention](https://github.com/ROCm/flash-attention)（AMD 内部移植分支，README 仍是上游原文）与 HuggingFace 上的 [kernels-community/aiter-flash-attn](https://huggingface.co/kernels-community/aiter-flash-attn)（打包版 Triton-AMD FA 内核，适合当对比基准）。

> 建议的起步组合（前 6 周）：**#1 → #2 → #4 → #7**。这 4 个能在 gfx1100 上稳定跑通，且每一步都能产出一个可写进 GitHub/简历的东西（HIP kernel 仓库 → llama.cpp HIP 构建笔记 → Triton kernel benchmark → vLLM 在 gfx1100 的调优报告）。之后再按第 5 节选一个方向深入 #6/#9/#10。

---

## 附录 A：证据来源与验证方法

| 事实 | 来源（2026-11-28 抓取） |
|---|---|
| ROCm 10.2 为最新、10.3 开发中 | `git clone https://github.com/ROCm/TheRock` → `version.json` = `10.3.0`；`git fetch refs/tags/therock-10.2` → 2026-11-06 |
| 版本时间线（7.12→10.2） | TheRock tag 提交时间逐一读取（见 1.1 表） |
| 7.14 是 TheRock 首个生产版；包名/路径变化 | `ROCm/ROCm` `docs/about/transition-guide-TheRock.md`（HEAD `63fd839`，2026-09-01） |
| `gfx1100` 三列全绿 | TheRock `SUPPORTED_GPUS.md`（Linux / Windows 两张表） |
| 支持 GPU 清单 | `ROCm/ROCm` `docs/about/include/hardware-support-table.md` |
| OS 矩阵（Windows 仅 11 25H2） | `ROCm/ROCm` `docs/about/include/os-support-table.md` |
| Windows 只 21 个组件、无 RCCL/rocprofiler | `ROCm/ROCm` `docs/compatibility/include/core-sdk-components-windows.rst`；TheRock `docs/development/windows_support.md` |
| pip 安装命令（`device-gfx1100`） | TheRock `RELEASES.md`；vLLM `docs/getting_started/installation/gpu.rocm.inc.md` |
| 索引布局（`whl-next` 从 10.1 起、旧 `whl-multi-arch`） | TheRock `docs/ci/s3_buckets.md`、`docs/packaging/legacy_multi_arch_releases.md` |
| PyTorch 2.12/2.12.1 存在；CI 用 rocm10.1/10.2 | `git ls-remote --tags https://github.com/pytorch/pytorch`；pytorch `.github/workflows/build-manywheel-images.yml` |
| vLLM 的 ROCm 轮子/GPU 列表/Python 3.14 陷阱 | vLLM `docs/getting_started/installation/gpu.rocm.inc.md`（HEAD 2026-11-27） |
| AITER RDNA experimental、CK/ASM 仅 CDNA | `ROCm/aiter` `README.md`（HEAD 2026-11-27） |
| CK 默认 `GPU_TARGETS` | `ROCm/composable_kernel` `README.md`（HEAD 2026-11-25） |
| hipBLASLt 支持 `gfx110x` | `ROCm/hipBLASLt` `README.md` |
| DeepSpeed 官方只列 MI100/MI200 | `deepspeedai/DeepSpeed` `README.md`（HEAD 2026-11-27） |
| bitsandbytes 官方支持 AMD | `bitsandbytes-foundation/bitsandbytes` `docs/source/installation.mdx`（HEAD 2026-11-27） |
| rocprofiler-compute 覆盖 Instinct、RDNA 开发中 | `ROCm/rocm-systems` `projects/rocprofiler-compute/docs/what-is-rocprof-compute.rst` |
| rocprofv3 用法、V1/V2 与 roctracer EOL | `rocm-systems` `projects/rocprofiler-sdk/README.md` + `source/docs/how-to/using-rocprofv3.rst` |
| RGP v2.7.1 仅 DX12/Vulkan、RX 7000、Win11+Ubuntu 24.04 | `GPUOpen-Tools/radeon_gpu_profiler` `README.md`（HEAD 2026-10-05）与 tags |
| Triton AMD 后端 / Gluon RDNA3 API | `triton-lang/triton` `docs/gluon/api/amd.rdna3.rst`；搜索证据：`third_party/amd/backend/compiler.py` |
| llama.cpp HIP 的 gfx1100 构建命令、Windows 差异 | `ggml-org/llama.cpp` `docs/build.md`（HEAD 2026-11-27） |
| 组件版本号（HIP 10.0.0 / rocBLAS 5.6.0 / RCCL 2.30.7 / rocprofiler-sdk 1.3.5…） | `ROCm/ROCm` `docs/compatibility/include/core-sdk-components-linux.rst`（版本表为 10.0.0 主线） |

**方法坑（记下来，以后省时间）**：
- 本机 `web_fetch` 对 `rocm.docs.amd.com`、`download.pytorch.org`、`raw.githubusercontent.com`、`github.com` 全部报 `resolves to a non-public IP address`（fake-IP 代理），**但 `git clone/ls-remote` 完全正常**。所以"读一手事实"的最短路径是 `git clone --depth 1 --filter=blob:none --sparse <repo>` + `git sparse-checkout set <docs 路径>`，几秒钟就能拿到官方文档原文，比搜索引擎可靠得多。
- `PowerShell` 里别用 `SC`、`SP` 当函数名（`Set-Content`/`Set-ItemProperty` 的别名会报"驱动器不存在"），用 `Do-SparseClone` 这类名字。
- 归档仓库的坑：`ROCm/rocprofiler-compute`、`ROCm/rocprofiler-sdk` 独立仓库最后提交停在 2025 年（内容已迁入 `ROCm/rocm-systems` 单仓），看新代码必须去 monorepo，否则会读到一年前的旧文档。

## 附录 B：需要同事/后续确认的开放问题

1. 那张 48GB 卡的确切型号（W7900 48GB / W7800 48GB / Dual Slot 版）与 `rocminfo` 输出的 target 字符串 → 决定全部编译参数。
2. 平台给的是 **Linux 还是 Windows** 实例 → 决定能否用 rocprofv3/RCCL（见 1.5）。若只有 Windows，第 4、5 节的大部分路径要改写。
3. 是否有 `sudo` / Docker 权限 → 决定能否用 `vllm/vllm-openai-rocm`、`lmsysorg/sglang` 官方镜像（比源码编译省 1–2 周）。
4. 分配的 ROCm 版本是否可升级到 10.2（若平台锁定 7.2.x，本文所有 pip 命令要换成 `whl-multi-arch` 旧索引，且 vLLM 只能用 `rocm72` 变体）。
5. 网络能否访问 `stable.repo.amd.com` / `wheels.vllm.ai` / `huggingface.co` → 决定是否需要提前离线拉轮子。
