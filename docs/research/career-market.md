# GPU 方向岗位需求与面试考点调研（面向"用 48GB AMD 卡做项目转型"）

> 调研时间：2026-11-28 ｜ 调研员：career-scout ｜ 地域基准：中国大陆（辅以海外对照）
>
> **方法与可信度声明（请先读）**
> 1. 本文所有"岗位要求"来自公开招聘页面标题与 JD 关键词的聚合检索（字节、阿里、腾讯、京东、AMD、DeepSeek、昆仑芯、小鹏、猎聘/禾蛙等），检索工具为 `web_search`。
> 2. 本机 `web_fetch` 对全部域名返回 `resolves to a non-public IP address`（fake-IP 代理），**无法逐字抓取 JD 全文**，因此文中"JD 高频关键词"是按多个岗位标题与招聘平台标签归纳的，**属于归纳而非原文引用**。
> 3. 所有薪酬数字：有明确出处者标注来源与年份；无出处的区间一律标注 **（估算）**，并说明估算依据（岗位标题薪资锚点 + 行业薪酬报告 + 公开 offer 讨论）。
> 4. 与硬件/软件栈相关的细节（ROCm 版本、算子库可用性）以 `rocm-stack-scout` 的调研文档为准，本文不展开。

---

## 0. 结论先行（TL;DR）

1. **最值得投的 3 类岗位**：① 推理引擎/推理性能优化（vLLM / SGLang / TensorRT-LLM 方向，需求最大、迭代最快、转行最友好）；② GPU 算子/Kernel 开发（CUDA **与** HIP 双栈，技术护城河最深、面试最硬）；③ 异构计算/芯片软件栈适配（CANN / ROCm / 国产芯片，岗位稀缺、竞争者少、AMD 卡背景直接加分）。
2. **最关键的 3 个面试考点**：① 用 roofline + 带宽算清"这个算子该跑多快"，并能用 profiler 指标证明；② 手写并优化 memory-bound 算子（reduce / softmax / layernorm / decode-attention），把带宽利用率做到 70–85%；③ 推理系统的调度与 KV Cache（continuous batching、PagedAttention、chunked prefill、prefix cache）与量化对精度/吞吐的权衡。
3. **最能打动面试官的 1 个项目形态**：**"一个端到端、可复现、带加速比和瓶颈归属分析的真实推理优化项目"**——不是"我跑通了 FlashAttention"，而是"我把 Qwen-8B 在单卡上的 prefill/decode 各优化了 X%，每一层瓶颈都归因到 roofline 和 profiler 证据，并且改动进了上游/有可复现 benchmark"。三件套最稳：**1 个手写 kernel + 1 个端到端 serving 调优 + 1 个上游 PR/issue**。
4. **反自嗨红线**：只做"训练框架微调/LoRA 玩模型"不能算 GPU 方向；只做 HIP 会把路走窄（CUDA 岗位仍是多数）——AMD 卡应定位为"第二后端 + 差异化证据"，而不是唯一栈。

---

## 1. 岗位地图：6 类岗位的差异、公司、JD 关键词

### 1.1 六类岗位对比

| # | 岗位类别 | 核心职责 | 代表公司（含在招证据） | JD 高频关键词 | 与 48GB AMD 卡的适配度 | 简历上的人才密度 |
|---|---|---|---|---|---|---|
| A | **GPU 算子/Kernel 开发**（CUDA / HIP / 汇编） | 手写与优化高性能 kernel、算子库、融合算子 | NVIDIA、AMD、字节、阿里、腾讯、百度昆仑芯、寒武纪/摩尔线程/壁仞/沐曦、小鹏 | CUDA / HIP、shared memory、occupancy、bank conflict、warp、Tensor Core/Matrix Core、cutlass、elementwise/reduce/gemm 优化、Nsight Compute / rocprof | **高**：单卡就能做，且"第二后端"正是稀缺点 | 高，但真会写的人少 |
| B | **推理引擎 / 推理性能优化** | 引擎内核改造、调度器、KV Cache、批处理、投机解码、量化的端到端落地 | 字节（火山/Seed）、阿里（达摩院/淘天）、DeepSeek、Moonshot、腾讯、SGLang/vLLM 生态团队 | vLLM / SGLang / TensorRT-LLM、PagedAttention、continuous batching、chunked prefill、prefix cache、speculative decoding、TTFT/TPOT、吞吐 vs 延迟、KV cache 量化 | **最高**：单卡即可跑全链路，48GB 能装下 14B–32B 级模型做真实验证 | 极高（最卷的一类） |
| C | **训练框架 / 分布式训练** | 数据/模型/流水并行、通信优化、显存管理、训练稳定性 | 字节、阿里、DeepSeek、Moonshot、智谱、百度 | DP/TP/PP/EP、ZeRO/FSDP、NCCL/RCCL、comm-compute overlap、activation checkpointing、all-reduce/all-to-all | **中低**：多卡/多机是核心，单卡缺乏说服力（需用理论推导 + 模拟补） | 中 |
| D | **AI 编译器**（Triton / MLIR / TVM / Inductor） | 图优化、算子生成、codegen、后端 lowering | 字节、阿里、AMD（Compiler/Runtime 岗）、芯动科技、通芯人工智能 | Triton、TVM、MLIR、XLA、Inductor、算子融合、autotune、codegen、汇编级调优 | **中高**：Triton 在 AMD 后端可用，单卡可做 autotune 与融合实验 | 中，但门槛陡 |
| E | **异构计算 / 芯片软件栈** | 驱动/runtime、算子库移植、模型适配、性能达标交付 | 华为昇腾（CANN）、寒武纪、摩尔线程、沐曦、壁仞、昆仑芯、AMD ROCm | CANN / Ascend C、BANG、HIP、runtime、图编译、算子移植、精度对齐、性能达标 | **最高（差异化）**：AMD 上"把模型从跑不动跑到性能达标"就是这类岗的日常 | 低（竞争者最少） |
| F | **性能工程 / HPC** | 瓶颈分析、profiling 方法论、带宽/算力利用率 | AMD、NVIDIA、华为、云厂商、量化私募 HPC 岗 | roofline、Nsight Systems / rocprof / Omniperf、MPI、CUDA-aware MPI、kernel fusion、瓶颈定位 | **中高**：单卡 profiling 完全可做 | 中低 |

**检索到的在招锚点（2025–2026 抓到的岗位标题）**：AMD 上海 [Senior GPU Kernel Optimization Engineer](https://careers.amd.com/careers-home/jobs/91145?lang=en-us) 与 [AI Software System Engineer (Compiler/Runtime)](https://gogreen.careerarc.com/job-listing/amd-jobs-ai-software-system-engineer-compiler-runtime-52423024)；字节 [推理框架优化工程师-Data语音](https://jobs.bytedance.com/campus/position/7530662133869971719/detail)；阿里 [达摩院-大模型推理优化工程师-计算技术](https://talent-holding.alibaba.com/off-campus/position-detail?lang=zh&positionId=100022980007)；DeepSeek [大模型训练/推理框架工程师](https://app.mokahr.com/m/social-recruitment/high-flyer/140576?positionId=43f8551a-4235-4d5e-a9a7-44386cd79795)；小鹏 [【27届校招】算子库开发培训生](https://xiaopeng.jobs.feishu.cn/campus/position/7658239826629773614/detail)；芯动科技 [Triton 编译器工程师](https://www.liepin.com/job/1979342211.shtml)、[通芯人工智能 大模型底层算子与 Triton 编译器开发](https://www.liepin.com/job/1986256929.shtml)；京东 [大模型推理算子开发工程师](https://zhaopin.jd.com/web/job-info-detail?requementId=227890)；腾讯 [岗位详情](https://careers.tencent.com/m/jobdesc.html?postId=1958568465963044864)；禾蛙 [北京市算子开发工程师](https://hewa.cn/positionDetails/q9YumQALQXJbCY1X8o5pWQ_hw2_)；昆仑芯 [定制网申](https://kunlunxin.zhiye.com/zpdetail/151212790)。

### 1.2 最值得投的 3 类（按"转行者投入产出比"排序）

1. **B 推理引擎/推理优化**：岗位最多、最容易用单卡做出端到端证据、面试题最标准化（有大量公开八股与面经可对标）。劣势：卷，需要真懂系统而不只是调包。
2. **A GPU 算子/Kernel**：护城河最深、薪资上限最高、卡点在于"手写 + 性能数据"这两件事，恰好是 48GB 单卡能做的。劣势：面试机试会当场手写 kernel 并追问性能，糊不过去。
3. **E 异构计算/芯片软件栈**：竞争者最少，AMD/ROCm 背景直接对应"非 NVIDIA 后端适配"能力，国产芯片厂（昇腾/寒武纪/摩尔线程/沐曦/壁仞）常年缺"能把模型移植到自家卡并达标"的人。

> C 训练框架与 D 编译器建议作为**第二志愿**：前者单卡缺证据，后者门槛陡但一旦有了 Triton 级作品，竞争强度骤降。

---

## 2. 面试高频考点清单（分 5 层：必答 / 加分 / 杀手）

### 层 1：GPU 体系结构

- **必答**：SM/CU 内部结构（CUDA 的 SM：warp scheduler + register file + shared mem/L1；AMD 的 CU：4 个 SIMD16 + VGPR/SGPR + LDS + 标量单元），warp = 32 线程，**AMD wavefront = 64**；occupancy 的三类限制（寄存器/共享内存/最大 block 或 wave 数）；延迟隐藏靠"更多并发 warp"还是"更多 ILP"。
- **加分**：为什么增大 block size 不一定提高 occupancy；register spilling 的代价与如何用 `__launch_bounds__` / `-maxrregcount` 约束；L2 命中与 tile 复用的关系；**RDNA3（W7900）与 CDNA（MI300）的差异**（RDNA3 无 CDNA 的 MFMA 矩阵核心、无 FP8，warp/wave 组织与 LDS 容量不同）——能说清这一点的候选人极少，是 AMD 卡项目的独家加分项。
- **杀手**：给一段 kernel，问"在 48GB / 864GB/s 的卡上，理论最短耗时是多少，为什么你实测差 3 倍"；问 "shared memory 与 L1 共享同一块物理资源对 tile 设计的影响"。

### 层 2：性能模型（roofline / 带宽 / 算力）

- **必答**：算术强度 = FLOPs / Bytes；roofline 折点 = 峰值算力 / 峰值带宽；判断一个 kernel 是 compute-bound 还是 memory-bound；**用带宽算 decode attention 的 token/s 上限**（decode 阶段近似 GEMV，算术强度 ≈ 1，几乎必然带宽受限）。
- **加分**：实测带宽如何测（大块 strided copy、`hipMemcpy` vs kernel 版）；有效带宽 = 实际搬运字节 / 时间，与理论带宽的差距来源（sector 未打满、非合并访问、L2/DRAM 行冲突）；"优化前后 roofline 图上的点怎么移动的"。
- **杀手**：给一个算子，要求现场估算"做完整合后能快几倍、上限在哪、为什么"——答不出上限的人会被认为只会调参。

### 层 3：手写与优化具体算子（最硬的一层）

| 算子 | 面试官想看到的优化叙事 |
|---|---|
| reduce（sum/max） | warp 内 shuffle 归约 → warp 间 shared/LDS → 向量化 load（float4/half8）→ 一个 block 处理多段以避免尾部浪费；指出"避免 bank conflict 的 padding" |
| softmax | 两遍 vs online（running max + running sum）单遍；数值稳定性；与 layernorm 的融合；行内 warp 归约，行数不足如何提高并行度 |
| layernorm / RMSNorm | Welford 单遍、residual 融合、向量化 + 对齐、GQA 场景下 per-head 归一化 |
| GEMM | tile 形状与寄存器分块、双缓冲、异步拷贝（`cp.async` / AMD 侧 global→LDS）、split-K、wave/tile 级 MMA（WMMA/MFMA）、epilogue 融合（bias/激活） |
| attention | prefill（compute-bound，QK^T − softmax − PV 三段融合、causal 跳过、tile 沿 KV 方向切）；decode（memory-bound，KV 分块 + GEMV 改造 + KV head 共享 GQA/MQA）；FlashAttention 的 online softmax 与重算策略；分页 KV（PagedAttention）对 kernel 的额外间接寻址开销；**FlashDecoding 的 split-K 并行** |
| 量化算子 | W4A16 / INT8 / FP8 的 dequant 融合进 GEMM epilogue；group-wise 的 scale 索引（awq/gptq 的 zero-point 排布）；精度评测（perplexity / lm-eval）与掉点归因 |

- **必答**：至少能把 reduce 与 softmax 从 naive 写到"带宽 70%+"，能解释每一步的收益来源。
- **加分**：能说出"我试过但没用"的方案及其失败原因（面试官非常吃这一套，因为装不出来）。
- **杀手**：现场给 30 分钟写一个 fused softmax+dropout 或 causal attention 的单个 tile 版本。

### 层 4：推理系统与调度

- **必答**：先到先服务 vs continuous batching；PagedAttention 解决什么（KV 碎片与共享）；chunked prefill 如何改善 TPOT 抖动；prefix cache / radix attention；投机解码的接受率与加速比关系；量化对 TTFT/TPOT 的不同影响；TTFT / TPOT / 吞吐 三者的权衡与压测方法。
- **加分**：CUDA/HIP Graph 减少 launch 开销；sampler 的 GPU-CPU 同步代价；PD 分离（prefill/decode disaggregation）；KV cache 换出/换入与分层缓存。
- **杀手**：设计题——"单卡 48GB，要同时服务长上下文（32k）与高并发短请求，你怎么调度和量化取舍，指标怎么定义"。

### 层 5：分布式并行（单卡可用理论 + 小规模实验补）

- **必答**：DP/TP/PP/EP 分别切什么、通信原语是什么、显存怎么省；TP 的通信量 ≈ 2×(batch×seq×hidden) 每层两次 all-reduce；all-reduce 的 ring 与 tree 差异；ZeRO-1/2/3 与 FSDP 的分片粒度。
- **加分**：EP 的 all-to-all 在 MoE 下的带宽压力；通信-计算 overlap 的常见手段；NCCL 与 RCCL 的差异与踩坑。
- **诚实策略**：单卡做不了多卡实验时，**不要说"我做过 TP"**，改说"我用单卡模拟了切分后的通信量上界，并推导了 X 卡的效率折损"——面试官接受诚实推导，不接受虚构。

### 2.6 加分专节：CUDA ↔ HIP 差异（AMD 卡项目的必答题，不准备会被问穿）

| 维度 | CUDA | HIP / AMD | 面试落点 |
|---|---|---|---|
| warp 宽度 | 32，可写死 | **wavefront 64（CDNA）/ 32 或 64（RDNA）** | "我的代码不硬编码 32，用 `warpSize` 与 mask 自适应" |
| 线程束内通信 | `__shfl_sync` | `__shfl`（sync 语义不同，需显式同步） | 迁移时最容易踩的坑 |
| 共享内存 | `__shared__`，最大约 227KB/SM（H100） | LDS，约 64KB/CU（CDNA3），bank 也是 32×4B | tile 尺寸受 LDS 容量约束，比 CUDA 更早撞墙 |
| 矩阵指令 | WMMA / `mma.sync`（Tensor Core） | MFMA（CDNA）/ WMMA（RDNA3） | RDNA3 无 FP8，量化方案要换 |
| 异步拷贝 | `cp.async` / TMA | `buffer_load`/`global_load_lds` 等 | 双缓冲实现方式不同 |
| 工具链 | nvcc + Nsight Compute | hipcc + rocprof / Omniperf | 面试问"你怎么证明快了"，答案取决于工具 |
| 生态 | 全 | 部分算子库缺失，需自行补齐 | 这正是岗位机会所在 |

> 检索到的背景数据点：有分析称美国市场的 ROCm 专业工程师池子极小（标题即 ["The US ROCm Engineer Pool Is 61 People"](https://www.refolk.ai/blog/meta-amd-100b-rocm-engineer-pool-61)），佐证"非 CUDA 后端人才稀缺"这一判断——**这是把 AMD 卡写进简历的核心商业理由**，但要当成"差异化"用，不要当成"我只学 HIP 也行"的借口。

---

## 3. 门槛：应届/转行的真实标尺（分三档，可自查）

### 3.1 三档门槛

| 档位 | 目标 | 可验证的硬指标 | 对应能过什么 |
|---|---|---|---|
| **过简历筛** | 不被 30 秒淘汰 | ①1 个手写 kernel 仓库（含 README、一键复现脚本、与官方/PyTorch 的对比表格）；②1 个端到端推理服务 demo（含 TTFT/TPOT/吞吐曲线）；③GitHub commit 历史连续 3 个月以上 | 中小厂/芯片厂面试，大厂普通批 |
| **过技术面** | 扛住 40 分钟项目深挖 | ①能复述"我的 kernel 达到理论带宽 X%"，并解释剩下 (100−X)% 去哪了；②能现场调 profiler 指标（rocprof/NCU 截图或数字）讲一次优化；③能说出 2 个失败方案及原因；④能现场手写 reduce/softmax 并跑对 | 大厂 SP 流程、AMD/NVIDIA/字节/阿里 |
| **拿 SP / 稀缺档** | 让面试官主动加价 | ①合入上游的 PR（vLLM/SGLang/Triton/llama.cpp 等），哪怕是小 bug；②或一个被他人引用的 benchmark/工具仓库；③或在稀缺栈（ROCm/CANN/国产卡）上有"模型从跑不动到性能达标"的完整交付记录 | 抢人的团队、创业公司核心岗 |

### 3.2 "给 vLLM 提过 PR" 这件事的真实权重

- 招聘方的评估顺序是：**"这个 PR 里你定位到了什么别人没定位到的问题" > "PR 是否被 merge" > "PR 大小"**。一个 20 行、修了 ROCm 上 `sampler` 同步抖动的 PR，价值高于一个 200 行的格式重构。
- 提示：**别为了 PR 而 PR**。刷 typo/文档 PR 反而减分（面试官会直接问"讲讲这个改动解决了谁的什么痛点"）。
- 更可行的替代路径：**在 issue 区提供一份完整的复现 + profiling 定位 + 根因假设**，即使没提 PR，也能作为"我参与过上游"的证据，且成本低得多。

### 3.3 招聘方怎么看 GitHub（他们只花 1–2 分钟）

1. 先看 **README 前 20 行**：有没有"做了什么 / 比什么快多少 / 怎么一键复现"。没有 → 关掉。
2. 再看 **有没有对比基线**：只有自己的绝对数字（"1000 GB/s"）而无 basline（vs PyTorch / vs vLLM / vs 官方 kernel）→ 判定为不可信。
3. 再看 **commit 与 issue**：判断是否本人、是否持续、是否在真实问题上迭代。
4. 最后才看 star。**star 数几乎不影响技术面通过率**，但"仓库只有教学代码的复制粘贴"会显著减分。
5. 有作品集规范化要求的团队（如公开的 AI Infra 作品集毕业门槛：[open-infra-ai 作品集标准](https://github.com/open-infra-ai/open-infra-ai)），本质就是上表"过技术面"档的指标，可以拿来当自己的验收清单。

---

## 4. 薪酬区间与成长路径（粗略，标注来源年份）

> 全部为**区间估算**，单位：人民币。校招按"月薪 × 月数"，社招按"年总包"。检索到的硬数据点单独列出，其余标注（估算）。

### 4.1 硬数据点（有出处）

| 数据点 | 数值 | 来源与年份 |
|---|---|---|
| GPU 算子优化工程师（企业 J11504） | **20–25k/月** | 猎聘岗位页（2025），[链接](https://m.liepin.com/zpgpuszyhgcsw7gci/) |
| CUDA 软件工程师 | 平台薪资页聚合口径（区间随城市/经验浮动大） | 猎聘薪资页（2025），[链接](https://www.liepin.com/zpcudarjgcsz9z6/xinzi/) |
| 芯片工程师年薪 | **> 40 万** | 《人力资源白皮书》解读，eet-china（2026-02），[链接](https://www.eet-china.com/news/202602288777.html) |
| 半导体/AI 芯片人才薪酬趋势 | 复合型人才（算子 + 编译 + 系统）溢价明显 | 《2025 中国半导体行业人才市场与薪酬趋势报告》解读，china.com.cn（2025 年度报告），[链接](http://dicn.china.com.cn/2026-07/17/content_43463193.shtml) |
| 硬科技人才市场演进 | AI 相关岗需求结构性上行 | 科锐国际（2025-02），[链接](https://m.10jqka.com.cn/20250228/c666379042.shtml) |
| 算子开发人才缺口/薪资 | 有专门数据页（未抓取到正文） | 发现报告（2025），[链接](https://www.fxbaogao.com/q/2610046120993227) |

### 4.2 区间估算表

| 岗位 | 应届/0–1 年 | 3 年 | 5 年+ | 备注 |
|---|---|---|---|---|
| 推理引擎/推理优化（大厂） | 25–40k×15~16 ≈ **40–70 万**（顶尖 SSP 到 80–100 万） | 50–80k/月 ≈ **70–120 万** | **120–200 万**（含股票） | 估算；最卷也最贵 |
| GPU 算子/Kernel（大厂 & 芯片厂） | 22–35k×15~16 ≈ **35–60 万** | 45–75k/月 ≈ **65–110 万** | **110–180 万** | 估算；芯片厂普遍低于互联网大厂 10–20% |
| AI 编译器（Triton/MLIR） | 28–40k ≈ **45–65 万** | 50–80k/月 | **100–170 万** | 估算；供给极少 |
| 异构计算/国产芯片适配 | 20–32k ≈ **30–50 万** | 40–65k/月 | **80–140 万** | 估算；GPU 方向里门槛最低的入口之一 |
| AMD / NVIDIA 上海（外企） | 总包 **40–65 万** | 总包 **70–130 万** | 总包 **150–250 万** | 估算（含 RSU，波动大） |
| 性能工程/HPC | 22–35k ≈ **35–55 万** | 45–70k/月 | **90–150 万** | 估算；量化私募 HPC 可上浮 30–50% |

**口径提醒**：以上不含期权兑现风险差异；"大厂总包"里签字费/股票占比可达 30–40%，谈薪时要问清现金部分。**不要把这些数字写进简历或面试自我介绍**，作为自我定价参考即可。

### 4.3 成长路径（GPU 方向常见的三级台阶）

| 阶段 | 年限（估算） | 能力标志 | 典型产出 | 薪资带（估算） |
|---|---|---|---|---|
| **L1 单算子专家** | 0–2 年 | 独立把单个 kernel 做到带宽/算力 70%+，会用 profiler 定位 | 融合算子、量化 kernel、算子库补齐 | 35–70 万 |
| **L2 子系统负责人** | 2–5 年 | 能对一个模型/引擎的端到端指标负责（TTFT/TPOT/吞吐），能做取舍决策 | 推理引擎改造、量化方案落地、新硬件适配 | 70–130 万 |
| **L3 架构/技术负责人** | 5 年+ | 定义性能路线图、带队、跨软硬栈拍板 | 推理平台、编译器后端、芯片软件栈 | 130 万+ |

**转行者的现实路径**：几乎没人从 L2 起步。正确姿势是先用 3–6 个月**硬砸到 L1 的"真 L1"**（有数据、有瓶颈归因），再用 1–2 年补系统能力升 L2。

---

## 5. 核心映射表：岗位要求 → 项目产出 → 面试可讲的故事

> 用法：挑 3–5 行当作自己的项目 backlog；每行的"故事"要能撑 5 分钟并接受至少 3 层追问。

| # | 岗位要求（JD 关键词，归纳） | 项目产出（可在 48GB AMD 单卡完成，可验证） | 面试可讲的故事（一句话骨架 + 追问预案） |
|---|---|---|---|
| 1 | 精通 CUDA/HIP，熟悉 shared memory 与 occupancy 优化 | 手写 reduce/softmax：naive → warp shuffle → 向量化 + 多级归约，记录 4 版性能曲线；达到实测带宽 70–85% | 「我把 reduce 从 40 GB/s 优化到 ~700 GB/s（占实测带宽 80%），瓶颈拆成三段：访问不合并、warp 内没用 shuffle、尾部 block 空转。」追问预案：为什么用 2 级归约？wave64 下 mask 怎么处理？ |
| 2 | 熟悉 FlashAttention 原理并有实现经验 | 手写 FA2 前向（Triton 一份 + HIP/CUDA 一份），对齐 PyTorch 数值（误差 <1e-3），报告 prefill TFLOPS 与理论峰值占比 | 「causal 掩码的 tile 跳过让 prefill 少算近一半 QK^T，实测 +18%；online softmax 的 rescale 放在寄存器里避免二次读写。」追问：head_dim=128 时 LDS 不够怎么办？残差怎么处理？ |
| 3 | 熟悉 vLLM/SGLang 源码，能定位线上性能瓶颈 | 在 AMD 上跑通 vLLM/SGLang 服务 Qwen 级模型，用 profiler 定位一个真实瓶颈（如 sampler 同步、KV 换页开销、attention 后端选择），产出前后 TPOT 曲线 | 「vLLM 在 ROCm 上 TPOT p99 有周期抖动，我抓到是采样阶段 GPU-CPU 同步 + 调度器空转，把 X 改成 Y 后抖动下降 Z%。」追问：为什么不是 attention 慢？你排除了哪些可能？ |
| 4 | 有量化落地经验（INT8/FP8/W4A16） | 实现（或改造）W4A16 dequant-GEMM 融合 kernel；给出吞吐、显存、精度三维对比表（lm-eval 掉点） | 「W4A16 把 decode 的权重流量降到 1/4，token/s 提升 2.3×，精度掉 0.4 分；掉点主要来自 group size=128 的 scale 量化误差。」追问：为什么不用 FP8？zero-point 排布对访存的影响？ |
| 5 | 熟悉 GPU 体系结构与性能分析工具 | 一份"优化日志"：同一 kernel 的 5 次迭代，每次附 rocprof/NCU 关键指标截图与结论 | 「我每次只改一件事，先看 3 个指标：有效带宽、occupancy 限制项、stall 原因。第 3 次发现是 LDS bank conflict，padding 后 stall 从 40% 降到 12%。」追问：怎么区分 latency-bound 与 bandwidth-bound？ |
| 6 | 熟悉推理调度与 KV Cache | 从零实现（或大幅改造）一个 mini serving：continuous batching + PagedAttention + chunked prefill，压测曲线完整 | 「我把静态 batching 换成 continuous batching 后，短请求 P99 延迟从 800ms 降到 180ms，吞吐只掉 5%，因为…」追问：chunked prefill 的 chunk 怎么选？prefix cache 命中率怎么测？ |
| 7 | 能用 roofline 做性能上限估算 | 一份"瓶颈归属报告"：把模型端到端时间按算子拆开，每个算子标注 compute-bound/memory-bound 与理论上限、实际达成率 | 「端到端 100ms 里，decode attention 占 55% 且只跑到带宽的 40%——所以优化顺序应该是它，而不是别人都在调的 GEMM。」追问：你的拆分口径？测量误差多大？ |
| 8 | 熟悉 Triton / 编译器生态 | 用 Triton 写 3 个融合算子（RMSNorm+residual、RoPE、SwiGLU），做 autotune 并对比手写 kernel | 「Triton 版达到手写 CUDA 的 92%，但 autotune 的搜索空间是主要成本；我把 BLOCK/num_warps 的约束写成规则，把调优时间从 20 分钟压到 40 秒。」追问：Triton 生成的 PTX/AMDGCN 看过吗？ |
| 9 | 有异构后端适配经验（非 NVIDIA） | 把某个模型/算子移植到 AMD（ROCm），记录踩坑清单 + 性能达标报告；附 hipify 与手改的差异 | 「官方没有这个算子，我用 HIP 手写并做了精度对齐，性能达到基线 95%；关键坑是 wave64 下 warp 内归约的 mask 语义。」追问：为什么不用 hipify 直接转？ |
| 10 | 熟悉分布式并行（TP/PP/DP） | 单卡实验 + 通信量推导：给定模型与卡数，算出 TP 的 all-reduce 字节数与理论折损，并做小规模验证（若有多卡） | 「我推导 8 卡 TP=8 时每 token 的 all-reduce 流量是 X MB，占总时间 Y%；所以 batch 小于 Z 时 TP 反而不划算。」追问：为什么 TP 比 PP 更依赖互联带宽？ |
| 11 | 工程能力：可复现、可交付 | 一个"一键复现"的 benchmark 仓库：脚本 + 环境锁定 + 结果表 + 图表生成 | 「我这个仓库任何人 clone 后一条命令能复现全部表格，环境用容器锁定；评审者最常问的'你在什么配置下测的'被消掉了。」追问：测量方差怎么处理？warmup 做了几轮？ |
| 12 | 能读论文并复现 | 复现一篇 kernel 论文或一份开源 kernel 的关键结论（如 FlashDecoding 的 split-K），指出论文未提的坑 | 「论文说 split-K 提速 2×，我在 48GB 卡上只拿到 1.4×，原因是分块数超过 CU 数后调度开销上升，补偿手段是…」追问：你的复现与论文差异如何归因？ |

**这张表怎么用**：如果时间只够做 3 个，选 **#1/#2（手写 kernel 打底）+ #3/#6（端到端系统）+ #11（可复现交付）**；#9 是 AMD 卡的独家加分项，建议穿插进 #2 或 #3 里，而不是单独做一个"ROCm 跑通"项目（跑通不值钱，达标才值钱）。

---

## 6. 用 AMD 卡做项目的"加分位"与"雷区"

**加分位**
1. **第二后端证据**：同一 kernel 有 CUDA 与 HIP 两个实现且性能对比清晰 → 直接对应"异构适配/AI 编译器后端"岗位的 JD。
2. **稀缺性叙事**：能讲清"ROCm 生态某算子缺失，我怎么补的" → 对应 E 类岗位，且竞争者极少（参考上文 ROCm 人才池的公开说法）。
3. **48GB 显存红利**：单卡能装 32B 级模型 + 较长上下文 + 不量化做对照组 → 比别人多一个"非量化基线"，量化项目的说服力翻倍。
4. **可复现性**：AMD 环境更容易被别人复现失败，所以"环境锁定 + 容器 + 一条命令"在你的项目里价值更高（也是面试加分项 #11）。

**雷区**
1. **只做 HIP → 路窄**：CUDA 岗位仍是绝对多数，务必保持"CUDA 为主、HIP 为第二后端"的双栈叙事。
2. **把"跑通"当成果**：`pip install` + 能出 token 不是项目，是环境配置。所有产出必须有对比基线与瓶颈归因。
3. **忽视 RDNA3 的硬件短板**：W7900 属 RDNA3，没有 CDNA 的 MFMA 大矩阵核心与 FP8 → 不要规划"FP8 大 GEMM 打满算力"这类做不出来的目标，把重心放在 **memory-bound 优化与推理系统**上（这是它的强项区）。
4. **虚构分布式经验**：单卡就老实讲单卡 + 推导，被追问细节时虚构会直接出局。

---

## 7. 如果只有 3 个月：最该做的 3 个项目

> 假设每周可投入 25–30 小时，总计约 300–360 小时。三个项目**按顺序做，不要并行**。

### 项目一（第 1–5 周，约 120h）：memory-bound 算子优化套件 —— 打通"手写 + 量化性能"的基本功

- **做什么**：在一个仓库里实现 reduce、softmax、layernorm/RMSNorm、以及 decode 阶段的 attention（GEMV 型）。每个算子 3 个版本：naive / 优化 / 最优，配 profiler 数据。
- **验收指标（写进 README 的表）**：reduce 有效带宽 ≥ 70% 实测带宽；softmax 与 RMSNorm ≥ 65%；decode attention ≥ 60%；每个版本都有"为什么变快"的一段归因。
- **简历一句话**：「手写并优化 6 个 memory-bound 算子，在 Radeon PRO W7900 上把有效带宽利用率从 ~15% 提到 70–85%，逐版归因至合并访问/向量化/多级归约/bank conflict。」
- **为什么是它**：这是 A 类岗位的**入场券**，也是面试机试的原题池；同时它训练的"性能归因"能力会被 B/E/F 类岗位共用。

### 项目二（第 6–10 周，约 110h）：单卡推理服务端到端调优 —— 打通"系统 + 指标"

- **做什么**：在 W7900 上部署 Qwen 级 8B–14B 模型（vLLM 或 SGLang，ROCm 后端），做三件事：①量化方案对比（FP16 / INT8 / W4A16）；②KV Cache 与批处理参数扫描（batch、chunk size、prefix cache）；③一次真实的 kernel 级或调度级改造。
- **验收指标**：TTFT / TPOT / 吞吐 三条曲线（含并发 1→64）；至少一个改动带来 ≥15% 的指标提升，且能指认瓶颈；一张"成本对比表"（本卡 vs 同价位云 GPU）。
- **简历一句话**：「在单张 48GB AMD 卡上端到端调优 8B 模型推理，通过量化 + KV Cache 策略 + 调度改造把并发吞吐提升 X%，TPOT p99 从 A ms 降到 B ms，全部指标可一键复现。」
- **为什么是它**：B 类岗位的**主战场**；也是唯一能让面试官相信你"能对线上指标负责"的证据。

### 项目三（第 11–13 周，约 60h）：上游参与 + 交付包装 —— 打通"可信度"

- **做什么**：在项目一/二基础上，向 vLLM/SGLang/Triton（或其 ROCm 后端）提交 1 个真实 issue 复现报告或小 PR；同时把前两个项目合并成一个"作品集"：统一 README、论文式结果表、图表、复现脚本、环境容器。
- **验收指标**：issue/PR 有链接且有人回应（哪怕是维护者确认）；作品集在陌生机器上 30 分钟内可复现核心表格。
- **简历一句话**：「定位并修复上游 X 在 ROCm 下的 Y 问题（PR #N），产出可复现 benchmark 作品集。」
- **为什么是它**：这是把"过技术面"推到"拿 SP / 稀缺档"的唯一杠杆，且成本远低于再做一个项目。

**三个月不做什么**：不碰训练框架（缺证据）、不碰编译器 codegen（门槛陡且 3 个月难出成果）、不做第 4 个项目。

---

## 8. 如果是 1 年：按季度排的计划

| 季度 | 主题 | 关键产出（可验收） | 里程碑判断 |
|---|---|---|---|
| **Q1** | 地基：体系结构 + 手写算子 | 完成第 7 节项目一；通读 CUDA/HIP 编程模型与一份 profiling 教程；产出 6 个算子的性能表 | 能不看资料写出 reduce/softmax 并讲清每步收益；能独立用 profiler 定位 stall 原因 |
| **Q2** | 系统：推理引擎深挖 | 完成项目二；读 vLLM 源码核心链路（调度器 → block manager → attention backend → sampler），画出调用图与时序图；提 1 个 issue | 能画出 vLLM 一次请求的完整生命周期；能解释 PagedAttention 的 block 表结构 |
| **Q3** | 广度：量化 / 编译器 / 分布式（三选二） | ①量化：一个完整的 W4A16 或 INT8 落地报告（吞吐+精度）；②Triton：3 个融合算子 + autotune 优化；③分布式：单卡推导 + 若有多卡则小规模 TP 实验 | 拥有一项"别人不好抄"的深度；简历上出现第二个差异化关键词 |
| **Q4** | 求职：包装 + 面试 + 投递 | 作品集定稿（项目三）；3 篇"项目复盘"长文（可发技术社区，兼作背调材料）；模拟面试 ≥10 次；投递 40–60 家（梯度投递） | 能脱稿讲 5 分钟项目 + 扛住 3 层追问；拿到 ≥3 个面试转正流程 |

**季度间纪律**：每季度末做一次"反自嗨自查"（见第 9 节）；如果某季度产出里**没有任何可对比的数字**，视为该季度失败，下季度不扩新方向而是补齐证据。

---

## 9. 反自嗨自查清单（每季度用一次）

**红灯（出现即停下改方向）**
- 我的项目结论里没有任何"和谁比、快多少"的对比。
- 我说不清自己项目里 top-3 耗时算子的名字与其 bound 类型。
- 我的"优化"主要是换依赖版本 / 换量化格式 / 调 batch size。
- 我的项目在别人机器上跑不起来。

**黄灯（说明深度不够）**
- 性能提升说不清归因（"可能是 cache 好了"）。
- 从没看过 profiler 的关键指标面板。
- 没读过所依赖框架的源码（只调 API）。
- 没失败过（说明没试过边界方案）。

**绿灯（可以投了）**
- 每个项目都有"理论上限 / 实际达成 / 差距原因"三件套。
- 能举出 2 个自己试过但放弃的方案及原因。
- 有一个非 NVIDIA 后端的真实交付记录。
- 有一份别人能一键复现的仓库，且有陌生人 star/issue。

---

## 10. 参考来源（均为检索到的公开页面，2025–2026）

**招聘 JD / 岗位页**
1. AMD — Senior GPU Kernel Optimization Engineer：https://careers.amd.com/careers-home/jobs/91145?lang=en-us
2. AMD 上海 — AI Software System Engineer (Compiler/Runtime)：https://gogreen.careerarc.com/job-listing/amd-jobs-ai-software-system-engineer-compiler-runtime-52423024
3. 字节跳动 — 推理框架优化工程师（Data 语音，校招）：https://jobs.bytedance.com/campus/position/7530662133869971719/detail
4. 阿里巴巴 — 达摩院 大模型推理优化工程师：https://talent-holding.alibaba.com/off-campus/position-detail?lang=zh&positionId=100022980007
5. DeepSeek（幻方）— 大模型训练/推理框架工程师：https://app.mokahr.com/m/social-recruitment/high-flyer/140576?positionId=43f8551a-4235-4d5e-a9a7-44386cd79795
6. 腾讯 — 岗位详情：https://careers.tencent.com/m/jobdesc.html?postId=1958568465963044864
7. 京东 — 大模型推理算子开发工程师：https://zhaopin.jd.com/web/job-info-detail?requementId=227890
8. 小鹏汽车 — 【27 届校招】算子库开发培训生：https://xiaopeng.jobs.feishu.cn/campus/position/7658239826629773614/detail
9. 芯动科技 — Triton 编译器工程师（J12482）：https://www.liepin.com/job/1979342211.shtml
10. 通芯人工智能 — 大模型底层算子与 Triton 编译器开发：https://www.liepin.com/job/1986256929.shtml
11. 百度昆仑芯 — 招聘详细：https://kunlunxin.zhiye.com/zpdetail/151212790
12. 禾蛙 — 北京市 算子开发工程师：https://hewa.cn/positionDetails/q9YumQALQXJbCY1X8o5pWQ_hw2_
13. NVIDIA — 深度学习计算团队招聘（知乎转述）：https://zhuanlan.zhihu.com/p/1985403323415823939

**薪酬与行业报告**
14. 猎聘 — GPU 算子优化工程师（J11504，20–25k）：https://m.liepin.com/zpgpuszyhgcsw7gci/
15. 猎聘 — CUDA 软件工程师薪资：https://www.liepin.com/zpcudarjgcsz9z6/xinzi/
16. eet-china —《人力资源白皮书》：芯片工程师年薪超 40 万（2026-02）：https://www.eet-china.com/news/202602288777.html
17. china.com.cn —《2025 中国半导体行业人才市场与薪酬趋势报告》解读：http://dicn.china.com.cn/2026-07/17/content_43463193.shtml
18. 科锐国际 — AI 时代硬科技人才市场演进（2025-02）：https://m.10jqka.com.cn/20250228/c666379042.shtml
19. 发现报告 — 中国 AI 芯片算子开发人才缺口与薪资：https://www.fxbaogao.com/q/2610046120993227
20. 牛客 — 盘点国内头部高薪 AI 公司和岗位（应届薪资参考）：https://www.nowcoder.com/discuss/913848780057772032
21. refolk.ai — "The US ROCm Engineer Pool Is 61 People"：https://www.refolk.ai/blog/meta-amd-100b-rocm-engineer-pool-61

**面试题 / 学习路线**
22. 阿里云开发者社区 — AI 面试八股文 09-8：LLM 推理优化面试题：https://developer.aliyun.com/article/1772431
23. cptz.space — AI Infra 面试题（一）GPU、通信与性能基础：https://cptz.space/posts/aiinfra-interview-level-1-gpu-performance/
24. Wondercv — AI Infra 工程师面试题库：https://www.wondercv.com/mianshi/ai-infra-engineer-interview-questions-fc6ff7fe9c1e
25. LeetCUDA — CUDA Kernel 面试背题笔记：https://github.com/xlite-dev/LeetCUDA
26. open-infra-ai — AI Infra 作品集与"毕业门槛/面试证据标准"：https://github.com/open-infra-ai/open-infra-ai
27. StaffML — 面向 ML Systems 工程师的面试题库（论文，2025）：https://mlsysbook.ai/staffml/downloads/StaffML-Paper.pdf
28. 知乎 — GPU 并行计算工程师人才缺口讨论：https://www.zhihu.com/question/318758024

**图片/数据缺口（后续可补）**
- 未获取到任何 JD 全文（`web_fetch` 被 fake-IP 代理拦截），因此"JD 高频关键词"为归纳结论，若需引用原句，请在网络可用时重抓上表 1–13 条链接。
- 未获取到平台级薪酬统计正文（仅标题级锚点），故 4.2 表整体为区间估算，建议后续用至少 3 家招聘平台的薪资页交叉校准。
