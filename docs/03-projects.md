# 项目规格：三个必须做出来的东西

> 选项目只有一个标准：**产出能不能变成面试时讲了 15 分钟对方还在追问的东西。**
> "跑通 vLLM"不能；"同样一段代码在两种架构上差 1.8 倍，我查出来是因为 WMMA 与 VALU 串行"能。
>
> 总计 **≈75 GPU 小时** + 本地时间，对应 [roadmap](04-roadmap.md) 的 12 周。

---

## P0 · 地基（3 小时）

**目标**：把不确定的东西全部变成确定的事实，写进仓库。

**产出**
- `docs/ledger.md` 第一行：设备卡（型号、gfx、CU 数、显存、ROCm/torch/triton 版本）
- `docs/probe.md`：实测显存带宽与 FP32 吞吐，附理论峰值和占峰值比
- 外部依赖结论：HF / hf-mirror / 魔搭 哪个通、有没有 docker、有没有 sudo

**验收**：换一次实例（销毁再开）能在 15 分钟内把环境恢复到可跑状态。

**为什么不跳过**：后面每一次"这个结论是不是真的"都要回到这里。地基不牢，后面全是猜。

---

## P1 · CUDA → HIP 六算子迁移与 RDNA3 对标（35 小时，第 1–5 周）

**这是主项目。** 你已经有 NVIDIA 侧的完整基线（[cuda-kernel-optimization](../../cuda-kernel-optimization/README.md)），
把它搬到 gfx1100 上重做，等于用别人的卡验证自己的能力，而且这件事**只有你手上有现成素材**。

**范围**（按优先级，做不完就砍最后两个）

| 算子 | 要做的事 | 价值 |
|---|---|---|
| matmul | FP32 SIMT 迁移 + **WMMA 重写** + rocWMMA 对照 | ★★★★★ 唯一能证明懂矩阵单元 |
| histogram | shared 原子 + grid-stride 迁移，复现 87% 峰值 | ★★★★ 原子路径差异 |
| reduction | v0–v6 阶梯迁移，验证收益排序是否变化 | ★★★★ 结论反差好讲 |
| vector_add | 分 IC 内 / 跨档 / 纯 DRAM 三档重测 | ★★★ 口径严谨性 |
| softmax | 两次归约复用 | ★★ 快速完成感 |
| scan | Blelloch / Hillis-Steele 迁移 | ★★ 对照组 |

**步骤**
1. `hipify-perl` 批量翻译，让它先能编译通过（别管性能）
2. 修五处：`__ballot` 的 64 位掩码、`__launch_bounds__`、LDS 尺寸、grid 口径（48 WGP 不是 96 SM）、
   `--save-temps` 看 VGPR
3. 逐个算子重做 roofline：峰值换成 **864 GB/s / 61 TFLOPS FP32 / 106 TFLOPS WMMA**
4. matmul 用 WMMA 重写，`llvm-objdump -d | grep v_wmma` 验证指令真的生成
5. 出双卡对照表，写差异归因

**验收**（详见 [02-porting.md](02-porting.md#3-交付物与验收标准)）
- 六算子跑通 + CPU 对拍通过
- 每个最佳版本给出占峰值百分比，峰值来源写清
- matmul 至少一个版本确认生成 `v_wmma`
- 至少一处"与 Ada 结论相反"的实测发现 + 归因

**简历句**

> 将 6 个手工优化 GPU 算子从 CUDA 迁移至 ROCm/HIP，在 Radeon PRO W7900（gfx1100，48 GB，96 CU）
> 上重建 Roofline；histogram 达 DRAM 峰值 8x%，matmul 用 RDNA3 WMMA 实现达 xx TFLOPS；
> 定位 gfx11 WMMA 的 wave32 lane 复制布局与 192 VGPR 上限为主要差异来源，相关笔记已公开。

**面试故事骨架**
> 问：你在这个项目里最难的地方是什么？
> 答：WMMA 的第一版结果差一半且不报错。我先用 CPU 对拍缩小到"只有 D 的后半行错"，
> 回到 ISA 文档发现 wave32 下 lane 16–31 必须复制 lane 0–15 的 A/B —— 这是 gfx11 独有的，
> gfx12 和 CDNA 都不是这个布局。改完对照 `v_wmma` 反汇编才确认走的是矩阵路径。
> 这件事让我后来看任何"移植某优化到新架构"的 PR 都会先去查 fragment 布局。

---

## P2 · 48 GB 单卡推理优化（30 小时，第 6–9 周）

**目标**：证明你能把一个真实模型服务**调快**，并且能量化每一步的贡献。
这是需求量最大的岗位（推理优化）的直接对口项目。

**形态**：单卡 48 GB，模型选 **Qwen3-8B**（先跑通）+ **Qwen3-32B-AWQ 4bit**（真战场）。
8B 用来建立方法论，32B 用来看 48 GB 的边界。

**步骤**
1. **基线**：vLLM 起服务，固定 prompt 集（长短各半、输入 512/4k、输出 128/1k），
   测 **TTFT / TPOT / 吞吐(tok/s) / 显存峰值**。用 `vllm bench serve` 或自己写压测脚本。
2. **归因**：用 rocprofv3 的 kernel trace 看时间花在 prefill 还是 decode；
   算一遍每 token 的理论显存流量，判断是 memory-bound 还是 compute-bound。
3. **五个旋钮逐个拧，每次只动一个**：
   - `--max-model-len` / `--gpu-memory-utilization` / KV block 大小
   - **chunked prefill**（`--enable-chunked-prefill`）
   - **prefix caching**（`--enable-prefix-caching`）
   - **量化**：AWQ / GPTQ 4bit，对比精度（用固定 eval 集）
   - **attention backend / kernel 库**：`hk-dsl`（Radeon 专用 kernel 替换，官方文档专门给了用法）
4. **换引擎对比**：SGLang 镜像起同模型，同口径压测，对比调度差异。
5. **出报告**：一张表，每行一个改动，列"TTFT/TPOT/吞吐/显存"四列 + 相对基线倍数。

**验收**
- 至少 **3 个旋钮**有可复现的加速比（写清测试条件）
- 至少 **1 个反直觉发现**（例如某个"优化"反而变慢，并解释为什么）
- 报告能让别人按步骤复现

**简历句**

> 在 48 GB 单卡（ROCm/Radeon）上对 Qwen3-8B / 32B-AWQ 做端到端 serving 调优：
> 通过 chunked prefill + prefix cache + 量化 + Radeon 专用 kernel 库，TTFT 降低 xx%、
> 吞吐提升 xx%；用 kernel trace 与显存流量模型定位 decode 阶段为 memory-bound，
> 并给出每步改动的独立贡献。

**雷区**：不要只报"吞吐提升 2 倍"——要报"在输入 4k/输出 1k、并发 32 的条件下"。
条件缺失的数字，面试官会当成编的。

**另一个坑**：**别自己 `pip install vllm`**。ROCm 的 vLLM 轮子目前只给 Python 3.14，
版本不对时会**静默回退到 CUDA 轮子**，然后报 `libcudart.so` 找不到。
直接用平台的 **vLLM · Stable / vLLM · Latest 镜像**，里面已经配好。

---

## P3 · 上游贡献（10 小时，第 10–11 周）

**目标**：拿到一个**可点开的链接**。招聘方看 GitHub 只做一件事：看有没有和别人的协作痕迹。

**选一个方向，做最小可行贡献**

| 方向 | 具体形态 | 难度 |
|---|---|---|
| ROCm 文档 | 中文文档错字/失效命令/缺失的坑（`radeon-cloud-docs`、ROCm docs） | 低，但证明你读得懂文档 |
| Triton AMD backend | 复现一个 gfx1100 上的编译错误 → 提 issue（带最小复现） | 中 |
| vLLM ROCm | 复现一个 ROCm 上的报错 → 提 issue/PR | 中 |
| `hk-dsl` | 性能 scorecard 上补一组你的实测数据 | 中 |
| 本仓库 | 把三个脚本在真实例上跑通并修好 | 低，但**必须做** |

**验收**：至少 1 个 merged PR 或 1 个被 maintainer 回复的 issue（issue 也算，但 PR 更好）。

**为什么值得**：`docs/` 里那份"踩坑记录"如果能变成上游 issue 的第一个最小复现，
你就从"用户"变成"贡献者"。这一步的成本只有 10 小时，收益是简历上多一个链接。

---

## 如果只有 40 小时（应急版）

砍成一条线：**P0（3h）→ P1 只做 matmul + reduction（18h）→ P2 只做 8B 基线 + chunked prefill/prefix cache 两个旋钮（15h）→ P3 只提一个 issue（4h）**。

产出依然完整：一个 WMMA 项目、一个 serving 调优表、一个上游链接。
**这已经超过 90% 声称"熟悉 GPU"的候选人。**

---

## 不要做的三件事

1. **别在单卡上做"分布式训练"项目。** 只有 1 张卡，TP/PP/DP 只能纸面推演，面试一问细节就露。
2. **别从零训模型。** 48 GB 训不出有意义的 LLM，浪费积分。
3. **别做"我用 vLLM 跑通了 Qwen"这种项目。** 那是教程，不是项目。有数字、有归因、有反直觉发现的才是。
