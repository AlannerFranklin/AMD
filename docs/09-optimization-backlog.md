# 问题清单与优化路线（2026-11-28 汇总）

> 这一天在 4 个实例上遇到的**全部问题**，按"现象 / 证据 / 假设 / 优化方向"记录。
> 每一条都是后续可做的项目——尤其是 B 组，直接对应 GPU 算子/推理优化岗的面试内容。
>
> 优先级：**P0 = 挡住跑通**，**P1 = 影响速度/结论**，**P2 = 影响可复现与体验**。

---

## A. 加载与启动

### A1 现场量化 32B 不可行（P0，已定性）

- **现象**：`Loading weights 87%` 停住，随后实例挂掉。
- **证据**：32B FP16 权重 66 G（17 分片）；内存探针能干净吃到 40 G，仍不够；`free` 显示的是宿主 503 G，不代表容器可用。
- **结论**：**32B 必须用预量化 bnb-4bit（19 G）**。这不是偏好，是硬约束。
- **优化方向**：流式量化（逐层 dequant→quant→释放）、把 FP16 权重放磁盘 + mmap 逐层读、
  或干脆在别处量化好再用。

### A2 预量化 4bit 加载异常慢（P0，**已定位：多线程物化死锁**）

- **定论（2026-11-28 23:4x，用 `faulthandler` 抓到栈）**：
  ```
  主线程:  transformers/core_model_loading.py:1138 materialize_tensors   ← 在等 future
  4× worker: core_model_loading.py:1465 _materialize_copy                ← 全卡在这里
  ```
  同时显存从 05:16 起**一直停在 17.7 G 不再增长**，持续 20+ 分钟。
  → 结论：**不是慢，是 transformers 5.x 的多线程模型物化在 ROCm 上死锁/极度串行**。
- **修复尝试（按顺序）**：
  1. `LEGACY_LOAD=1`（`low_cpu_mem_usage=False`）走旧式顺序加载，绕开该线程池
  2. 仍不行 → 用 Unsloth 的 `FastLanguageModel.from_pretrained` 替代 transformers 加载
  3. 再不行 → 自写分片 loader：按 safetensors 分片逐个 `.to("cuda")`
- **附带价值**：这是一个**可上报的上游 bug**（transformers + ROCm），带最小复现即可提 issue/PR——
  正好是"上游贡献"那条路最现成的素材。

- **现象**：`from_pretrained` 10+ 分钟不返回；但 `rocm-smi` 已显示 VRAM 17.7 G（权重其实到位了）。
- **证据**：`utime` 每 10 秒稳定 +1000（1 核跑满）；日志停在 `[底座]`，没有 `[显存] 加载完底座权重`。
- **假设**：771 个张量逐个 H2D 拷贝 + ROCm 同步开销；`device_map={"":0}` 走的是逐模块路径。
- **优化方向**（按成本排序）：
  1. `DEVICE_MAP=auto` 换加载路径（已支持，未验证）
  2. `max_memory` + 分片 `low_cpu_mem_usage`
  3. 把权重预拷贝到节点本地盘/NVMe（减少首读）
  4. 用 `safetensors` 直接 mmap + 自行组装（绕开 transformers 的逐张量流程）
- **量化指标**：从启动到 `加载完` 的耗时；目标是 2 分钟以内。

### A3 进度条在非 TTY 下自动禁用（P0，已缓解）

- **现象**：`Loading weights 0/771` 永远不动，与"卡死"无法区分。
- **证据**：tqdm 在 `stderr` 不是终端时自动 `disable`，只打印创建时的一行。
- **已做的缓解**：`SFTConfig(disable_tqdm=False)`、`LOG_STEPS=1` 每步一行 loss、`run.sh` tee 到 `/workspace/logs/`。
- **优化方向**：用 `script -q -fc "<cmd>" console.log` 假造 pty，让 tqdm 真正刷新并落盘（下次启动标准做法）。

### A4 GitHub 从实例不可靠（P2）

- **现象**：`git clone/pull` 报 `GnuTLS recv error (-110)`，重试 2–3 次通常成功。
- **反例**：`ghfast.top` 代理返回 `CONNECT tunnel failed, response 403`（不支持 git 隧道）。
- **优化方向**：单文件走 `cdn.jsdelivr.net/gh/<user>/<repo>@<commit>/<path>`；
  长期方案是把仓库镜像到 ModelScope / Gitee，或每次把代码打成 tar 放对象存储。

---

## B. 训练速度（最有价值的一组）

### B1 32B QLoRA 单步 > 5 分钟（P1，**核心课题**）

- **现象**：`logging_steps=5` 时 25 分钟还没出第一行 loss。
- **证据**：GPU 100% 占用、CPU 1 核跑满、`utime` 稳定增长——在算，不是卡死。
- **估算**：每步约 1.9e14 FLOPs（32B × 1024 token × 6）；这张卡可用 bf16 约 30–50 TFLOPS
  → 理论上 **4–6 秒/步**，实测 **300 秒/步 ≈ 峰值的 2%**。**差的是软件栈，不是硬件。**
- **假设**：RDNA3 上 bitsandbytes 的 4bit 反量化没有针对性 kernel，每次 forward 都要把权重解压一遍。
- **优化方向**：
  1. **先测**：`torch.profiler` 看时间落在 `dequantize_4bit` / `gemm` / 上千个小 kernel（launch 开销）
  2. **不写 kernel 的**：`attn_implementation="sdpa"`、sequence packing、`torch.compile`、减少重算
  3. **换 kernel**：Triton 写融合 "dequant + matmul"（不物化 bf16 权重）；`torchao` int4 weight-only
  4. **针对这张卡**：gfx11 原生支持 **int4 WMMA**（`__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32`），
     用 int4 做 GEMM、epilogue 乘 group scale（GPTQ/AWQ 那套），彻底绕开反量化
- **可交付结论**：把"300 s/步 → X s/步"的优化过程和数字写进文章/简历。这是别人没有的实测。

### B2 步数口径混乱（P2）

- **现象**：日志说 63 步，但实际有 63×8=504 次 microbatch（`accum=8`），"多久跑完"无法判断。
- **优化方向**：日志同时打印 `optimizer_step / microbatch_count / s_per_microbatch`。

### B3 数据过长导致有效吞吐低（P1）

- **现象**：COIG-CQIA 的 `coig_pc` 子集样本极长（实体标注任务，单条上千字），中位数未知但明显远超冒烟数据。
- **优化方向**：换更适合 SFT 的子集、按长度过滤、**sequence packing**（把短样本拼满，消除 padding 浪费）。

---

## C. 平台限制

### C1 `/workspace` 100 GiB 是硬上限（P0，已定性）

- **现象**：盘满后**实例直接被回收**，不是报错，是整个机器消失。
- **已做的缓解**：`run.sh` 可用空间 < 8 G 直接拒绝启动；发现 `swapfile` 会警告。
- **规范**：**一次只放一个模型**；下载前 `df -h /workspace`。

### C2 不能 swapon / 不能 ptrace（P2，已定性）

- `swapon` → `Operation not permitted`（无 CAP_SYS_ADMIN）→ 别建 swapfile，只会占盘。
- `py-spy` → `Permission denied` → 判活改用 `/proc/<pid>/stat` 的 `utime`。
- **优化方向**：把判活封装成 `tools/alive.sh <pattern>`，以后一条命令看"在不在算"。

### C3 单实例 + 闲置计费（P2）

- 单账号同时只能 1 台；闲置照扣；余额不足实例被删。
- **优化方向**：用 `rcc` CLI 把"启动→跑→回传→销毁"脚本化（`tools/rc.ps1` 已有雏形）。

---

## D. 代码与版本兼容

### D1 trl / transformers 5.x API 变动（P0，已解决）

- `warmup_ratio` 被移除、`max_seq_length` → `max_length`、`gradient_checkpointing` → `activation_checkpointing`、
  `torch_dtype` → `dtype`。
- **已做**：`SFTConfig` 参数按当前版本动态构造，并打印 `[兼容] 已跳过：[...]`。
- **优化方向**：加一个最小兼容测试脚本（不加载模型，只构造 config），换镜像时先跑它。

### D2 预量化仓库自带的 quantization_config 被忽略（P2）

- **现象**：`UserWarning: the model you're loading already has a quantization_config attribute`。
- **含义**：脚本里传的 bnb 参数没用上，实际用的是仓库里的配置。
- **优化方向**：从仓库 `config.json` 读 `quantization_config`，不要硬编码；并据此选加载参数。

### D3 COIG-CQIA 需要子集名（P2，已解决）

- `Config name is missing` → 传 `--config coig_pc`（或 wiki/zhihu/finance…）。
- **优化方向**：`prep_data.py` 在缺 config 时自动列出可选子集并重试。

---

## E. 可复现性

### E1 每次换实例都要重装环境（P1）

- pip 安装不保留、`/workspace` 之外全丢。
- **优化方向**：`requirements.txt` + 一条 `tools/bootstrap.sh`（已有）；长期用平台的 **Custom Images** 自建镜像。

### E2 训练产物随实例销毁而丢（P1）

- `run_meta.json` 和 LoRA 适配器只在 `/workspace`。
- **优化方向**：训练结束自动 `git add` + push 到本仓库（适配器 < 1 G，可放对象存储或 Git LFS）。

---

## 建议的动手顺序

| 顺序 | 做什么 | 收益 | 预估 |
|---|---|---|---|
| 1 | `torch.profiler` 定位 32B 慢在哪（B1 第 1 步） | 决定后续所有优化方向 | 30 分钟 |
| 2 | `script` 假造 TTY + `LOG_STEPS=1`，把观测补全（A3） | 之后不再误判卡死 | 10 分钟 |
| 3 | 换 `DEVICE_MAP=auto` 重测加载耗时（A2） | 加载从 10+ 分钟降到分钟级 | 1 小时 |
| 4 | 14B BF16 LoRA 跑通全量（作为可用基线） | 有一个真能跑完的对照组 | 1–2 小时 |
| 5 | Triton 融合 dequant+GEMM（B1 第 3 步） | 32B 训练提速数倍，可写文章 | 数天 |
| 6 | int4 WMMA GEMM（B1 第 4 步） | 针对 gfx1100 的原创优化 | 1–2 周 |

**第 1、2 步是今天就能做的，成本最低、信息量最大。**
