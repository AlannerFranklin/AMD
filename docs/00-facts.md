# 资源事实清单：你手上到底是一张什么卡

> 核对日期：2026-11-28。本页只写**能落地**的事实，每条标了来源与置信度。
> 详细调研见 [research/amd-cloud.md](research/amd-cloud.md)（平台与接入）和
> [research/rocm-ecosystem.md](research/rocm-ecosystem.md)（软件栈）。

## 一句话

`developer.amd.com.cn` 给的不是一块插在机箱里的卡，而是 **AMD Radeon Cloud（中国站）的一台
容器化 GPU 实例**：按小时扣积分、单账号同时只能开 1 台、SSH 或浏览器 JupyterLab 进入、
镜像里预装好 ROCm + PyTorch。

所以真正要管理的资源是**积分（= GPU 小时）**，不是硬件。

## 这块 GPU

| 项 | 值 | 置信度 |
|---|---|---|
| 型号 | **AMD Radeon PRO W7900D 48GB**（双槽版 W7900，同芯片） | 高（AMD×Datawhale 官方教程明确写 W7900D 48G） |
| 架构 / LLVM target | RDNA 3 / Navi 31 / **`gfx1100`** | 高（ROCm 兼容矩阵收录） |
| 计算单元 | **96 CU**，组成 **48 个 WGP**（每 WGP 2 CU，每 CU 2 个 SIMD32） | 高 |
| 显存 | **48 GB GDDR6**，**864 GB/s**；6 MB L2 + **96 MB Infinity Cache** | 高 |
| 算力（官方峰值） | FP32 约 61 TFLOPS（boost）/ 53 TFLOPS（base）；FP16 **WMMA** 约 106–123 TFLOPS | 中（随频率） |
| 矩阵单元 | **只有 WMMA**（16×16×16，f16/bf16/int8/int4）。**没有 MFMA、没有 FP8/FP4、没有 sparse** | 高 |
| LDS（等价 shared memory） | **每 workgroup 64 KiB** | 高 |
| 波前大小 | **默认 wave32**（HIP 和 Triton 编译 gfx1100 都是 wave32），wave64 要显式开 `-mwavefrontsize64` | 高 |
| 实例规格 | 典型 **1 GPU · 16 核 · 55 GB 内存 · 1 积分/小时** | 高 |

> ⚠️ 最容易搬错的一条：网上"AMD 就是 wave64"的说法对 CDNA（MI 系列）成立，
> **对 gfx1100 不成立**。把 wave64 的假设照抄过来，会写出一批错一半结果的 kernel。

## 平台的游戏规则

| 规则 | 内容 | 对你的影响 |
|---|---|---|
| 计费 | 每张 GPU **1 积分/小时**，实例就绪后一两分钟扣第一个小时，之后每小时扣一次 | 启动即开始烧钱 |
| 闲置 | **闲置照扣**，与是否在用无关 | 必须"用完即销毁" |
| 余额不足 | 中国站不拦启动，但某个小时扣不出积分时**实例会被直接删除** | 数据会被吞掉 → 代码推 Git，产物放持久化 `/workspace` 并回传 |
| 并发 | 单账号**同时只能有 1 个实例** | 不能"先开一台挂着" |
| 积分来源 | 开发者积分兑换：**1 积分 = 1 小时**，每天最多兑 **20 小时**，优惠码 30 天有效 | 最多每天 20 GPU 小时 |
| 起步额度 | 新成员默认 100 开发者积分（≈100 GPU 小时） | 这就是你的全部预算 |
| 付费 | 不能充值 | 省着用是唯一选项 |

**时间预算换算**：100 小时 ÷ 每天 20 小时上限 = 理论上最快 5 天烧完。
按每周 12 小时算，能撑 **8 周**；按每周 8 小时算，能撑 **12 周**。
路线图按 **≈90 GPU 小时** 排（留 10 小时给意外）。

## 镜像（决定你开机后有什么）

| 镜像 | 上限版本 | 适合 |
|---|---|---|
| Base | ROCm 7.2.1 · torch 2.9.1 · vLLM 0.16.1 | 通用环境、算子开发 |
| PyTorch · Stable | ROCm 7.14.1 · torch 2.12.0 | **默认选这个**：训练/微调/跑模型 |
| PyTorch · Latest | ROCm 10.1.0 · torch 2.14.0 | 需要新特性时 |
| vLLM · Stable | ROCm 7.2.3 · torch 2.13.0 · vLLM 0.33.0 | 部署推理服务 |
| SGLang | ROCm 7.2.4 · torch 2.10.0 · SGLang 0.5.19 | 对比 vLLM 调度 |
| Unsloth | ROCm 7.2.4 · Unsloth 2026.7.2 | LoRA 微调 |
| llama.cpp | ROCm 7.2.4 · llama.cpp b9766 | GGUF 量化推理 |

镜像会原地更新，**开机后必须实测版本**（见 [01-playbook.md](01-playbook.md)）。

> **版本陷阱**：ROCm 主线已经到 **10.2**（TheRock 构建体系，包名变成 `amdrocm-*`，路径
> `/opt/rocm/core-10.x`）。网上绝大多数 AMD 教程还停在 6.x/7.0，安装命令和包名全过期。
> 云实例里**不要自己升级 ROCm、不要按网文装 PyTorch**——镜像里已经配好，镜像的版本就是你该用的版本。

## 数据与接入

- 工作区默认是**临时盘**，销毁即删。要留存必须启动时勾 **持久化 /workspace**（默认 25 GB，
  部分账号可选 100 GB；两种容量互不相通，**始终用同一种**）。
- `pip install` 的包**不随实例保留** → 放一份 `requirements.txt`，每次开机重装。**里面绝不能写 `torch`**
  （会装成 CUDA 版，GPU 直接消失）。
- 三种接入：浏览器 **JupyterLab**、**SSH**（`rcc instance ssh`，root 用户）、**`rcc` CLI**
  （`pip install amd-oneclick-sdk`，可在 Windows 本地管实例）。
- **SSH 禁了端口转发** → VS Code / Cursor 的 Remote-SSH 连不上。这不是配置问题，别浪费时间修。
- **Token Factory 免费**（不耗积分）：可以白嫖 deepseek / qwen / glm 等模型的 API 做上层应用，
  把积分全留给 GPU 任务。
- 对外暴露服务要用平台的 `rc-tunnel`（单端口、公网无鉴权，仅用于演示）。

## 48 GB 显存能装什么

权重显存 ≈ 参数量 × 每参数字节（FP16=2、int8=1、4bit≈0.55）。
KV Cache ≈ `2 × 层数 × KV头数 × head_dim × 字节 × 序列长度 × batch`。

| 模型 | FP16/BF16 | 4bit (AWQ/GPTQ) | 判断 |
|---|---|---|---|
| 7–8B | ~16 GB | ~5 GB | 轻松，可开长上下文 + 大 batch |
| 14B | ~28 GB | ~9 GB | 装得下，KV 空间偏紧 |
| 32B | ~64 GB | ~18 GB | **只能 4bit**，长上下文要算 KV |
| 70B | ~140 GB | ~40 GB | 4bit 勉强，KV 只剩几个 GB，32k 上下文基本别想 |
| MoE（如 30B-A3B 级） | 看激活/总参数 | 可以 | 单卡甜点区之一 |

LoRA 微调：7B/14B 用 BF16 LoRA 可行；32B 要 QLoRA 4bit；70B 别在单卡上试。

> 结论：**48 GB 的甜点区是"32B 以内推理优化 + 7~14B 微调 + 单卡 serving 调优"**，
> 不是"训大模型"，也不是"多卡并行"（只有 1 张卡，分布式策略只能纸面学）。

## 这份资料的可信度

- 平台规则、积分、镜像版本：出自 AMD 官方文档仓库 `amd-aim/radeon-cloud-docs`
  （<https://amd-aim.github.io/radeon-cloud-docs/zh-cn/>），2026-11 快照，**高**。
- 硬件参数与 gfx1100 微架构细节：出自 AMD 官方 RDNA3 kernel 优化资料
  （`amd-agi/agentkernelarena` 的 RDNA3/gfx1100 cheat sheet），**高**。
- 具体到你账号的规格、余额、镜像小版本：**只能开机实测**，文档不写。
## 实例硬限制（2026-11-28 实测，比官方文档更重要）

这些是文档里没写、但会直接把实例搞死的限制：

| 限制 | 表现 | 应对 |
|---|---|---|
| **`/workspace` 100 GiB 是硬上限** | 超过就被平台回收，实例直接消失 | 下载前 `df -h /workspace`；**一次只放一个模型** |
| **不能加 swap** | `swapon` 报 `Operation not permitted`（无 CAP_SYS_ADMIN） | 别建 swapfile，它只会白占几十 G 把盘打穿 |
| **不能 ptrace** | `py-spy` 报 `Permission denied` | 判活用 `/proc/<pid>/stat` 的 `utime` |
| **内存装不下 66 G 的 FP16 32B** | 现场量化卡在 `Loading weights 87%`，随后实例挂掉 | 用预量化 4bit 权重（19 G），见 [07-model-ids.md](07-model-ids.md) |
| **SSH 禁端口转发** | VS Code Remote-SSH 连不上 | 代码走 git 同步；单文件可用 jsdelivr |
| **GitHub 不稳定** | `GnuTLS recv error (-110)`，重试 2–3 次通常能过 | 配 `http.version HTTP/1.1`；不要用 ghfast 那类隧道代理（403） |
| **HuggingFace 慢/超时** | transformers 加载时无输出像卡住 | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`；数据/模型全走 ModelScope |

实测版本：`python 3.12` / `torch 2.10.0+rocm7.2.4` / `hip 7.2.53211` /
`trl 1.19.0` / `transformers 5.24.0` / `peft 0.22.0`，显卡 `gfx1100` 48.0 GB。
踩坑全记录见 [notes/2026-11-28-troubleshooting.md](notes/2026-11-28-troubleshooting.md)。