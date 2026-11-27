# AMD 中国开发者云（Radeon Cloud）与那张 48GB 卡 · 调研报告

> 调研日期：2026-11-28 ｜ 调研人：amd-cloud-scout（task-1）
> 证据标记约定：**【已证实】**= 有官方文档/产品页/权威仓库原文明示；**【待确认】**= 官方口径模糊、或需登录/需实测才能定；**【推测】**= 由已知事实推断。
> 说明：本机 web_fetch 因 fake-IP 代理对多数域名返回 "non-public IP"，本文事实主要通过 **git clone 官方文档仓库**、**直连抓取页面**、**搜索摘要** 三条路径获得；抓不到的页面（知乎/微信/B站）只做线索登记，不作为结论依据。

---

## 0. 结论速览（TL;DR）

1. **这张卡几乎可以确定是 AMD Radeon PRO W7900D 48GB**（RDNA3 / Navi 31 / `gfx1100`），置信度 **约 85%**；备选是同芯片同显存的 **Radeon PRO W7900 48GB（含 Dual Slot 版，10%）** 和 **Radeon PRO W7800 48GB（5%）**。三者对写代码的人来说差别很小（同一个 `gfx1100` 目标、都是 48GB、内存带宽都是 864 GB/s）。**【已证实 + 推测】**
2. 资源形态不是"给你一张实体卡"，而是 **AMD Radeon Cloud 中国站的容器化 GPU 实例**：登录 `developer.amd.com.cn` → 进 `developer.amd.com.cn/radeon` → 选镜像/规格 → 启动 → 用 **浏览器 JupyterLab** 或 **SSH** 连进去。实例里是 **Linux + ROCm + PyTorch**，不是 Windows。**【已证实】**
3. 计费单位是"积分"：**每张 GPU 每小时 1 积分**；新成员默认 **100 开发者积分 = 100 小时**（1 积分换 1 小时，每天最多兑换 20 小时，券 30 天有效）。**【已证实】**
4. 硬限制要提前记住：**一个账号同时只能有 1 个实例**、`/workspace` 默认 **25GB**（部分账号 100GB，要启动时选"持久化"）、**SSH 不支持端口转发/隧道**（VS Code Remote、Cursor Remote 连不上）、**实例闲置也扣积分**、**积分用完实例被直接删除**。**【已证实】**
5. 对"算子 / 推理优化 / AI Infra"求职来说，这是一块**够用且对口**的练手卡（96 CU、48GB、HIP/Triton/rocprof 齐全），但它是 **RDNA3 而不是 CDNA**：**没有 MFMA、没有 FP8/BF8/FP4、没有多卡集合通信可练**。简历上要写"RDNA3/gfx1100 上的 WMMA/Triton 优化 + vLLM 部署调优"，不要写"MI 系列/CDNA 优化经验"。**【已证实（硬件特性）+ 推测（求职映射）】**

---

## 1. developer.amd.com.cn 到底是什么平台

### 1.1 定性

**AMD AI 开发者计划中文站**（中国区官方站点，Vue 单页应用），围绕三件事：**开发者积分体系**、**AMD Radeon Cloud（云 GPU）**、**Token Factory（托管模型 API）**。**【已证实】**（[官方文档·平台介绍](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/introduction/)、[文档仓库](https://github.com/amd-aim/radeon-cloud-docs)）

它**不是** AMD Developer Cloud（后者是全球站，托管在 DigitalOcean / Vultr，提供 **Instinct MI300X 192GB**，与本次的 48GB 卡无关）。两者的区别见 §2.4。**【已证实】**（[AMD Developer Cloud 中文页](https://www.amd.com/zh-cn/developer/resources/cloud-access/amd-developer-cloud.html)）

### 1.2 两个站点（账号/积分/Key 互不通用）

| 站点 | 入口 | 账号体系 | 能否用 Token Factory |
|---|---|---|---|
| **中国站**（本次资源所在） | `https://developer.amd.com.cn/radeon/` | AMD AI 开发者计划（微信 / 手机号 / 邮箱 / 魔搭 / CSDN / GitHub） | ✅ 只有中国站有 |
| 全球站 | `https://radeon-global.anruicloud.com/` | 邮箱登录 | ❌ |

> 来源：[官方文档·平台介绍](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/introduction/)。注意：老教程里出现的 `radeon.anruicloud.com` 是早期中国站域名（[CSDN/AtomGit 教程](https://gitcode.csdn.net/6a2c2a7910ee7a33f27beb77.html)），现在以 `developer.amd.com.cn/radeon` 为准。

### 1.3 提供哪些资源

**【已证实】**（[官方文档·平台介绍](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/introduction/)、[Quickstart](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/quickstart/)、[积分](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/credits/)、[开发者计划](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/developer-program/)）

| 资源 | 内容 | 是否消耗积分 |
|---|---|---|
| **GPU 实例（Notebook）** | 带 1 块或多块 Radeon GPU 的容器，JupyterLab + SSH，规格含 GPU 数/CPU 核/内存 | ✅ 1 积分/GPU/小时 |
| **GPU 实例（模型 API）** | 同样是实例，用 vLLM 把模型部署成 OpenAI 兼容接口 | ✅ 同上 |
| **Token Factory** | 平台托管的模型（DeepSeek-V4-Flash、Qwen3.8-27B、GLM、MiniCPM 等），OpenAI 兼容 API | ❌ 免费，有每日 pts 上限 |
| **镜像 / 模板库（Gallery）** | Base、PyTorch、vLLM、SGLang、Unsloth、llama.cpp、ComfyUI 等预装环境 | 随实例计费 |
| **持久化存储** | `/workspace`（25GB，部分账号 100GB） | 不单独计费，但实例运行时照扣 |
| **积分体系** | 完善资料/课程/活动→开发者积分→兑换算力券 | — |
| **中文支持** | 官方技术支持微信群、`member-service@mail.developer.amd.com.cn` | — |

补充（**【待确认】**）：搜索摘要显示活动期口径为"注册即送 **100 小时**中国区算力"，另有教程称通过魔搭登录首次可得"10 个运行时"，两者不是同一活动口径；以登录后 **积分与用量** 页实际余额为准。

---

## 2. "48GB 显存" 到底是哪张卡

### 2.1 结论与置信度

| 判断 | 卡 | 置信度 | 依据 |
|---|---|---|---|
| **主判断** | **AMD Radeon PRO W7900D 48GB**（RDNA3, `gfx1100`） | **≈85%** | Datawhale × AMD 官方合作教程明确写"基于 **AMD Radeon PRO W7900D** 等专业级 GPU"、"W7900D(48G) 云端 GPU 资源"（[hello-gpu 云算力文档](https://github.com/datawhalechina/hello-gpu/blob/main/docs/cloud/amd-radeon-cloud/index.md)、[渲染版](https://datawhalechina.github.io/hello-rocm/zh/cloud/amd-radeon-cloud)）；AMD 该型号确有 48GB 版本（[产品页](https://www.amd.com/zh-cn/products/graphics/workstations/radeon-pro/w7900d.html)）；ROCm 兼容矩阵已收录 W7900D（[matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)） |
| 备选 A | Radeon PRO **W7900 48GB** / W7900 Dual Slot（同 `gfx1100`） | ≈10% | 掘金教程称"48GB Radeon PRO W7900"（[链接](https://juejin.cn/post/7674134920392392714)）；对开发者无实质差异 |
| 备选 B | Radeon PRO **W7800 48GB** | ≈5% | 同为 48GB/`gfx1100`，但只有 70 CU、45.2 TFLOPS，平台不太可能拿它做旗舰（[产品页](https://www.amd.com/zh-cn/products/graphics/workstations/radeon-pro/w7800-48gb.html)） |
| 基本排除 | Instinct MI210（64GB）、MI300X（192GB）、Radeon AI PRO R9700（32GB） | — | 显存容量对不上；MI 系列在另一个产品线（AMD Developer Cloud / 第三方云） |

> **实操建议**：进机器第一条就 `rocminfo | grep "Marketing Name"`。如果打印 `AMD Radeon PRO W7900D`，主判断成立；如果是 `AMD Radeon PRO W7900` 也别改代码——两者都是 `gfx1100`、都是 48GB、带宽都是 864 GB/s，只是 W7900D 是**降频版**（FP32 53 vs 61.3 TFLOPS）。

### 2.2 候选型号规格对比

**【已证实】**（规格来自 AMD 中文产品页；ROCm 支持级别来自 ROCm 兼容矩阵/系统要求）

| 型号 | 架构 / LLVM target | 显存 | 显存带宽 | CU | FP32 峰值 | FP16 矩阵峰值 | 板卡功耗 | ROCm 官方支持 |
|---|---|---|---|---|---|---|---|---|
| **Radeon PRO W7900D** | RDNA3 / `gfx1100` | **48GB** GDDR6 ECC | 864 GB/s | 96 | 53 TFLOPS | 106 TFLOPS | 295W | ✅（矩阵已收录） |
| Radeon PRO W7900（含 Dual Slot） | RDNA3 / `gfx1100` | 48GB GDDR6 ECC | 864 GB/s | 96 | 61.3 TFLOPS | 122.6 TFLOPS | 295W | ✅ |
| Radeon PRO W7800 48GB | RDNA3 / `gfx1100` | 48GB | 864 GB/s | 70 | 45.2 TFLOPS | 90.4 TFLOPS | 260W | ✅ |
| Radeon AI PRO R9700 | RDNA4 / `gfx1201` | 32GB | — | — | — | — | — | ✅ |
| Instinct MI210 | CDNA2 / `gfx90a` | 64GB HBM2e | 1.6 TB/s | 104 | 22.6 TFLOPS(FP32) | 181 TFLOPS(FP16) | 300W | ✅ |
| Instinct MI300X | CDNA3 / `gfx942` | 192GB HBM3 | 5.3 TB/s | 304 | — | ~1300 TFLOPS(FP16) | 750W | ✅ |

要点：
- W7900D 与 W7900 的差异**只在频率**（[XFastest 报道，2025-12-01](https://news.xfastest.com/156539/radeon-pro-w7900d%e4%b8%8a%e7%b7%9a/)）：96 CU / 6144 SP / 96 个光追加速器 / 192 个 AI 加速器 / 96MB Infinity Cache / 384-bit / 48GB ECC / 双 8pin / 280mm 三槽。
- Instinct 两行的数值是公开参考规格，仅用于量级对比（本文未逐项核对 MI 产品页）；Radeon 三行数值来自 AMD 中文产品页。
- AMD W7800 48GB 产品页脚注（W7000 系列通用）：*"Radeon PRO W6000 和 W7000 系列显卡（及更新型号）不适用也不推荐在数据中心使用"（GD-239）*。Radeon Cloud 是把它放进了**云工作站/开发环境**，不是数据中心推理集群——这也解释了为什么它比 MI 系列便宜、能免费给开发者用。

### 2.3 ROCm 支持级别：官方支持，但有边界

**【已证实】**
- ROCm **10.2.0 兼容矩阵**（页面日期 2026-08-26）的 Radeon GPU 列表里明确出现 **`AMD Radeon PRO W7900D (gfx1100)`**，与 W7900/Dual Slot/W7800 48GB 同列（[matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)）。
- ROCm **7.14.0 系统要求**页的"Supported GPUs"表把 **Radeon PRO W7900 / W7900 Dual Slot** 标为 ✅（官方分发完整支持），但该页当时**尚未列 W7900D**（[system requirements](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html)）→ 说明 W7900D 是较新加入名单的型号；**Radeon 卡在 ROCm 上属于"官方支持"，不是"社区支持"**，但只支持 **Ubuntu 24.04.4 / 22.04.5、RHEL 10.1 / 9.7**（Radeon 系限定）。
- 云平台镜像自带 ROCm + ROCm 版 PyTorch，用户**不需要自己装驱动**（容器内无内核驱动层）——这一条极大降低了入门门槛。

### 2.4 为什么"48GB"能直接排除 AMD Developer Cloud

**【已证实】** AMD 全球的 **AMD Developer Cloud (ADC)** 只有 **Instinct MI300X**（单卡 192GB / 8 卡 1536GB，经 DigitalOcean、Vultr 提供，附 100 美元信用额），文档和 FAQ 里没有任何 48GB 卡（[AMD 中文页](https://www.amd.com/zh-cn/developer/resources/cloud-access/amd-developer-cloud.html)）。所以"48GB"这条线索把范围锁死在 **Radeon PRO W7000 系列的 48GB 型号**。

---

## 3. 怎么接进来用（接入方式 / 预装环境 / 中文教程）

### 3.1 三条使用路径

| 路径 | 适用 | 入口 | 是否要实例 |
|---|---|---|---|
| **A. Notebook 实例（主路径）** | 写代码、跑训练/推理、profiling | 控制台首页 → 选镜像/规格 → 启动 → JupyterLab 或 SSH | 要，按小时扣积分 |
| **B. 模型 API 实例** | 用 vLLM 部署自己的模型，拿 OpenAI 兼容端点 | 控制台 → 部署类型选"模型 API" → 填模型与命令 | 要，同样扣积分 |
| **C. Token Factory** | 只想调模型、写 Agent 应用 | `developer.amd.com.cn/radeon/tokenfactory` 拿 API Key | 不要，免费 |

来源：[平台介绍](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/introduction/)、[Quickstart](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/quickstart/)。

### 3.2 SSH 接入（最重要的 5 个细节）

**【已证实】**（[官方文档·SSH](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/ssh/)）

1. **公钥必须在启动实例之前加好**（设置 → SSH 密钥，最多 10 把）。事后加不生效，得销毁重建。
2. 启动后实例卡片会先显示"正在配置 SSH — 请稍后再连接"，就绪后给出 `ssh root@<host> -p <port>`；**登录用户是 `root`**。
3. **只支持密钥登录**，不支持密码。
4. **不支持 `ssh -L/-R/-D` 端口转发和跳板机** → **VS Code Remote、Cursor Remote、JetBrains Gateway 都用不了**；普通终端、`scp`、`sftp`、`rsync`、`rcc instance ssh` 正常。
5. 主机密钥会变，报 `REMOTE HOST IDENTIFICATION HAS CHANGED` 时按卡片给的命令 `ssh-keygen -R "[host]:port"` 清掉旧记录。

Windows 侧生成密钥（PowerShell 可直接用）：

```powershell
ssh-keygen -t ed25519 -C "amd-radeon-cloud"
Get-Content "$HOME\.ssh\id_ed25519.pub" | Set-Clipboard   # 粘贴到平台"设置 → SSH 密钥"
```

### 3.3 预装镜像（决定你"开箱即有什么"）

**【已证实】** 稳定镜像会原地滚动更新，下表是 2026-11 文档记录的当前构建（[镜像文档](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/images/)）：

| 镜像 | 主要版本 | 适合 |
|---|---|---|
| **Base** | ROCm 7.2.1 · Python 3.12 · PyTorch 2.9.1 · vLLM 0.16.1 | 通用 ROCm 环境 |
| **PyTorch · Stable** | ROCm 7.14.1 · Python 3.12 · PyTorch 2.12.0 | 训练/微调/跑模型（**推荐默认**） |
| **PyTorch · Latest** | ROCm 10.1.0 · Python 3.12 · PyTorch 2.14.0 | 要尝鲜 |
| **vLLM · Stable** | ROCm 7.2.3 · PyTorch 2.13.0 · vLLM 0.33.0 | 自己 `vllm serve` |
| **vLLM · Latest** | ROCm 10.0.0 · vLLM 0.33.0 | 尝鲜 |
| **SGLang** | ROCm 7.2.4 · PyTorch 2.10.0 · SGLang 0.5.19 | 用 SGLang 部署 |
| **Unsloth · Fine-tuning** | ROCm 7.2.4 · PyTorch 2.10.0 · Unsloth 2026.7.2 | LoRA/QLoRA 微调 |
| **llama.cpp** | ROCm 7.2.4 · llama.cpp b9766 | 跑 GGUF |
| **ComfyUI** | ROCm 7.14.1 · PyTorch 2.12.0 · ComfyUI 0.45.0 | 图像/视频生成 |

> 镜像版本随构建滚动，**以进机器后 `pip list` 为准**。官方明确警告：**不要 `pip install torch`**，会把 ROCm 版 PyTorch 换成 CUDA 版，GPU 立刻不可见（[镜像文档](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/images/)）。
> 另有 Radeon 专属优化包 **hk-dsl**（`pip install -U hk-dsl`），把 vLLM/SGLang 的部分 kernel 换成 Radeon kernel，需 vLLM 0.9.21+/SGLang 0.9.22+；日志出现 `[hk] vLLM routes on: ...` 即生效（[镜像文档](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/images/)、[性能 scorecard](https://vivienfanghuagood.github.io/hk-dsl/performance/scorecard/)）。

### 3.4 控制台流程（中国站）

**【已证实】** ① 登录 `developer.amd.com.cn`（微信/手机/邮箱/魔搭）→ ② 首页"我的权益/完善信息"领开发者积分 → ③ `points/redeem` 用积分换优惠码 → ④ 进 `developer.amd.com.cn/radeon`，右上头像 →"积分与用量"→"兑换积分"，粘贴优惠码 → ⑤ 首页选"部署类型 Notebook / 镜像 PyTorch·Stable /（自定义里）持久化 `/workspace`"→ 启动 → ⑥ 打开 Notebook 或 SSH；用完**销毁实例**（[开发者计划文档](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/developer-program/)、[Quickstart](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/quickstart/)）。

老界面（经典版）里入口叫 **Profile → My Templates / Credits Available → Redeem Credits**；新版里是首页启动表单 + "积分与用量"（[经典版对照](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/resources/classic-ui/)）。掘金教程即按老界面写的（[SSH 三步教程](https://juejin.cn/post/7674134920392392714)），步骤不同但逻辑一致。

### 3.5 CLI（`rcc`）——适合脚本化

**【已证实】**（[CLI 文档](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/cli/instances/)、[Quickstart](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/quickstart/)）

```bash
python3 -m pip install amd-oneclick-sdk
rcc auth login          # 浏览器授权
rcc status              # 账号 + 积分 + 实例状态
rcc catalog list        # 我这个账号能用的镜像/资源池/规格（JSON 里能直接看到 GPU 型号与显存）
rcc instance add-key    # 登记 SSH 公钥
rcc instance create     # 交互式创建（--env/--pod-type/--resource-template 可脚本化）
rcc instance ssh        # 直接 SSH
rcc instance logs / status --watch
rcc instance delete --yes
```

> `rcc catalog list` 是**第 0 条值得跑的命令**：它输出的 resource_template 就是"我这个账号能申请到几张卡、什么卡"，比在网页上猜更准。**【待确认】**（需登录账号才能跑）。

### 3.6 中文实战教程（可直接照做）

| 教程 | 链接 | 讲什么 | 证据强度 |
|---|---|---|---|
| Datawhale × AMD《Hello ROCm》云算力章节 | [hello-gpu/docs/cloud](https://github.com/datawhalechina/hello-gpu/blob/main/docs/cloud/amd-radeon-cloud/index.md)｜[渲染版](https://datawhalechina.github.io/hello-rocm/zh/cloud/amd-radeon-cloud) | 注册→兑换→进工作区→跑第一个 ROCm 任务；明确写硬件是 **W7900D 48G** | 强（官方合作课程） |
| Datawhale × AMD Hello ROCm Part1（CSDN/AtomGit 转载） | [链接](https://gitcode.csdn.net/6a2c2a7910ee7a33f27beb77.html) | 实测记录：`amd-smi` 检查、切腾讯云/阿里云 pip 镜像、`modelscope download`、升级 vLLM 后跑 Gemma4、`vllm serve`/`vllm chat` | 强（带截图步骤） |
| 掘金《三步用 SSH 把 48GB 显卡接入笔记本》 | [链接](https://juejin.cn/post/7674134920392392714) | Windows 生成密钥→平台加公钥→启动实例→用 ModelScope 上的脚本起 sshd→配置 `radeon-cloud` 别名 | 中（2026-08-16，界面偏旧） |
| 掘金《用 AMD Radeon Cloud 免费跑 ComfyUI》 | [链接](https://juejin.cn/post/7708476073831530538) | ComfyUI 镜像开箱流程（也侧面确认 48GB 卡） | 中 |
| 知乎《在 AMD 上跑 LingBot VLA》 | [链接](https://zhuanlan.zhihu.com/p/2088808066225534357) | 在 Radeon Cloud 上跑具身 VLA 模型 | 弱（**403 未打开**，仅检索线索） |
| B 站《AMD GPU 跑 Qwen3.8-27B 性能实测》 | [链接](https://www.snm0516.aisee.tv/video/BV1DMbv69EN3/) | 48GB 卡上 27B 推理实测 | 弱（未打开，仅线索） |
| RDNA3/gfx1100 内核优化速查（AMD AKA 项目） | [cheatsheet](https://github.com/amd-agi/agentkernelarena/blob/a8666be4067f2ce7d398ac055cf3ef7b48fd408d/src/prompts/cheatsheet/RDNA3_architecture.md) | wave32、48 WGP、WMMA 布局、64KB LDS、6MB L2、rocprofv3 —— **算子方向最有价值的英文速查** | 强（AMD 官方项目仓库） |

---

## 4. 使用限制与坑（配额 / 权限 / 网络 / Docker）

### 4.1 计费与配额（**【已证实】**，[积分](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/credits/)、[实例](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/instances/)、[FAQ](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/resources/faq/)）

- **1 积分 / GPU / 小时**，规格示例：`1 GPU · 16 核 · 55GB · 1 积分/小时`。实例就绪后 1~2 分钟内扣第一小时，之后每小时扣一次。
- **中国站不会拦截余额不足的启动，但扣不出第一小时就立刻删实例**；开跑前先看余额。
- **闲置也扣费**，只有"销毁"才停；别靠"超时回收"。
- **一个账号同时只能 1 个实例**（要换镜像/规格必须先销毁）。
- 积分来源：开发者积分 1:1 换小时，**每天最多 20 小时**；优惠码 **30 天有效**、兑换后积分 **90 天有效**；券不记名，泄露不补发。
- 新成员默认 **100 开发者积分**（≈100 小时）；活动/课程/魔搭激励可累加（宣传口径最高 1000+ 小时，**【待确认】**）。

### 4.2 存储与数据（**【已证实】**，[保存数据](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/storage/)）

- 默认是**临时工作区**，实例一销毁**全部删除**；要留存必须在启动时（自定义里）选**持久化 `/workspace`**，运行中不能改。
- 持久化容量 **25GB，部分账号可选 100GB**，两块存储互相看不见——一直用同一种容量。
- **只有 `/workspace` 保留**：`pip` 装的包、`$HOME` 下文件、系统里改的东西，下次全没。每次启动后 `pip install -r /workspace/requirements.txt`（**里面不要写 torch**）。
- 大数据集/模型权重很快吃满 25GB，用 `du -sh /workspace/*`、`df -h /workspace` 盯。

### 4.3 权限：是 root，但别指望 Docker

- **【已证实】** 登录用户是 `root`（SSH 文档、自装 sshd 步骤都以 root 执行）→ **sudo 不是问题**，你本来就是 root。
- **【待确认】** 官方文档**全篇没有出现 Docker**；实例本身就是平台容器，且平台提供"经典版 → Custom Images"自建镜像（[经典版对照](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/resources/classic-ui/)）→ **大概率没有 Docker daemon、不支持 docker-in-docker**。用 §5 的第 10 条命令 30 秒内可验证。工程上应改用 **conda/uv/venv** 隔离环境，而不是容器。

### 4.4 网络（**【待确认】为主**）

- **已证实**：官方文档教你 `apt-get update && apt-get install openssh-server`（说明有外网/软件源）、`pip install -U hk-dsl`（PyPI 可达）、镜像里能 `pip install -r requirements.txt`；平台"模型 API"部署支持 **Hugging Face（镜像）** 与 **ModelScope** 两种权重来源（[部署模型服务](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/serve-model/)）→ 说明**平台侧有 HF 镜像通道**。
- **已证实的坑**：官方多处提示"网络慢"（SSH 安装超时、镜像拉取失败）；国内实测教程一律建议**换 pip 镜像**（腾讯云/阿里云）并用 **ModelScope** 下权重（[CSDN 教程](https://gitcode.csdn.net/6a2c2a7910ee7a33f27beb77.html)）。
- **待确认**：容器内**直连 huggingface.co 是否通、速度多少**、`git clone github.com` 是否顺。建议预案：`export HF_ENDPOINT=https://hf-mirror.com`、`pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/`、模型走 ModelScope。**不要**把"能直连 HF"写进你的方案假设里，先用 §5 第 9 条实测。

### 4.5 其他常见坑

| 坑 | 后果 | 规避 |
|---|---|---|
| 先启动后加 SSH 公钥 | 该实例永远没 SSH | 先加公钥再启动；或销毁重建 |
| `pip install torch` / `pip install vllm` 覆盖 | PyTorch 变 CUDA 版，`torch.version.hip` 变 `None`，GPU 不可见 | 用镜像自带版本；确需升级 vLLM 时按官方/教程用 `--index-url .../rocm/` |
| 用 SSH 端口转发开 JupyterLab / 连 VS Code | 连不上（平台禁 `-L/-R/-D`） | 用控制台 JupyterLab；对外服务用 `rc-tunnel`（仅 HTTP/WS、单端口、公网无鉴权） |
| 以为实例会"闲置自动停" | 积分被空烧 | 用完立刻销毁；结果写进 `/workspace` |
| 把 Token Factory 的 Key/模型名当实例 API 用 | 401 / 404 / 模型名不存在 | 实例 API 的 base URL、Key、`--served-model-name` 都从**实例卡片**取，重启会变 |
| 忘记勾"持久化"就存了模型 | 销毁即全丢，重下 30 分钟 | 启动即选持久化，先建目录 |

`rc-tunnel` 细节见[隧道文档](https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/tunnel/)：域名形如 `rc-<random>.radeon.firstdg.ai`，每 pod 只能暴露 1 个端口，**不提供鉴权**，别把无认证的管理页/notebook 暴露出去。

---

## 5. 拿到机器后 30 分钟内该跑的 10 条验证命令（Linux 为主）

> 目标：**30 分钟内把"卡是不是真的、能跑什么、缺什么"三件事问清楚**，并留下一份基线记录放进 `/workspace/env-baseline.md`。
> 全部在**实例里的终端**（JupyterLab Terminal 或 SSH）执行；`$` 开头是命令，下面是预期输出。

### 命令 1 — 我是谁、在哪台机器上（0:00–0:02）

```bash
id; hostname; uname -r; cat /etc/os-release | head -3; nproc; free -g
```

预期：`uid=0(root)`；`Ubuntu 24.04.x`（Radeon 系 ROCm 只官方支持 Ubuntu 24.04.5/22.04.5、RHEL 10.1/9.7）；看到 CPU 核数（常见规格 16 核）与内存（示例规格 55GB）。
**意义**：确认是 root（不需要 sudo）、确认发行版与规格，后面所有"能不能装"的判断都基于这一行。

### 命令 2 — 显卡本身（0:02–0:05，最关键的一条）

```bash
rocm-smi
# 如果 rocm-smi 不存在：
amd-smi
```

预期：一张卡，`Marketing Name` 类似 **AMD Radeon PRO W7900D**（或 W7900 / W7800 48GB），`VRAM Total` ≈ **48GB (48,000+ MB)**，温度/功耗/时钟正常。
**意义**：这是"48GB 到底是哪张卡"的**唯一权威答案**；同时确认驱动层已把卡暴露给容器。

### 命令 3 — gfx 架构与 CU 数（0:05–0:07）

```bash
rocminfo | grep -E "Marketing Name|gfx[0-9]+|Compute Unit|Uuid" | head -20
```

预期：`gfx1100`（RDNA3）；`Compute Unit: 96`；`Marketing Name: AMD Radeon PRO W7900D`（或同类）。
**意义**：`gfx1100` 决定了你**能写什么 kernel**（wave32、WMMA、无 MFMA/FP8）；CU=96 是后面算 occupancy/roofline 的基数。若显示 `gfx1201`（RDNA4）说明是 R9700 那类卡，结论要改。

### 命令 4 — 编译器工具链（0:07–0:10）

```bash
hipcc --version; hipconfig --platform; which rocprofv3 rocprof 2>/dev/null; rocprofv3 --version 2>/dev/null | head -3
```

预期：`HIP version: 7.x`（与镜像 ROCm 版本一致）、`platform: amd`；`hipcc`、`rocprofv3` 都在 PATH。
**意义**：算子方向的第一道门槛——没有 `hipcc`/`rocprof` 的实例只能做推理部署，做不了 kernel 优化。缺了先记下来，再决定换不换镜像。

### 命令 5 — PyTorch 是否真的能用 GPU（0:10–0:13）

```bash
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/1024**3)"
```

预期：`2.12.0 7.14.x True AMD Radeon PRO W7900D 47.98`（数字随镜像）。
**意义**：`torch.version.hip` 非 None 才是 ROCm 版 PyTorch；`total_memory` ≈48 说明整卡给你；若 `False` 或 `hip=None`，先查是不是被 `pip install torch` 污染。

### 命令 6 — 实测算力与显存分配（0:13–0:18）

```bash
python -c "
import torch,time
a=torch.randn(8192,8192,device='cuda',dtype=torch.float16); b=torch.randn(8192,8192,device='cuda',dtype=torch.float16)
torch.cuda.synchronize(); t=time.time()
for _ in range(20): c=a@b
torch.cuda.synchronize(); dt=(time.time()-t)/20
print('FP16 TFLOPS', round(2*8192**3/dt/1e12,1), '| free/total GB', [round(x/1024**3,1) for x in torch.cuda.mem_get_info()])
"
```

预期：FP16 约 **50–100 TFLOPS**（W7900D 矩阵峰值 106，纯 GEMM 通常能到 50%~80%）；free/total ≈ 48GB 减去上下文。
**意义**：这是你**自己的基线数字**——以后做算子优化、量化、vLLM 调优，都是跟这个数比。同时也验证大显存分配不会 OOM。

### 命令 7 — 存储与持久化是否生效（0:18–0:21）

```bash
df -h /workspace; ls -la /workspace; mount | grep -Ei "workspace|nfs|ceph|fuse" | head -5; pwd
```

预期：`/workspace` 挂载成功（25G 或 100G），`pwd` 显示 `/workspace`（新实例默认就在这）。
**意义**：确认你启动时勾了"持久化"；没勾的话现在就把成果路径改到别处并**立刻重建实例**（否则销毁即丢）。

### 命令 8 — 镜像里到底装了什么（0:21–0:24）

```bash
python - <<'EOF'
import importlib.metadata as m
for n in ["torch","vllm","triton","transformers","sglang","unsloth","hk-dsl"]:
    try: print(n, m.version(n))
    except Exception: print(n, "-")
EOF
pip list 2>/dev/null | grep -Ei "^(torch|vllm|triton|transformers|sglang|unsloth|hk-dsl) "
```

预期：得到 torch/vLLM/Triton 的**真实**版本（比文档表格准）；做推理优化至少要有 vLLM；做算子要有 triton。
**意义**：官方文档明说"版本以实例内为准"；把这一行结果贴进 `env-baseline.md`。

### 命令 9 — 外网可达性（0:24–0:27）

```bash
for u in https://huggingface.co https://hf-mirror.com https://pypi.org https://github.com https://www.modelscope.cn; do printf "%s -> " "$u"; curl -sS -m 10 -o /dev/null -w "%{http_code} %{time_total}s\n" "$u" || echo FAIL; done; git ls-remote https://github.com/ROCm/ROCm.git HEAD
```

预期：pypi/modelscope 200 且快；huggingface.co 可能超时/慢——那就用 `hf-mirror.com` + `HF_ENDPOINT`，或改走 ModelScope；`git ls-remote` 能打印 SHA 说明 GitHub 通（慢也可接受）。
**意义**：决定你的**模型下载与依赖安装策略**，直接影响第一个实验能不能在 1 小时内跑起来。

### 命令 10 — Docker / 权限边界（0:27–0:30）

```bash
docker info 2>&1 | head -5; ls -l /var/run/docker.sock 2>&1; sudo -n true && echo "sudo ok"; cat /proc/1/cgroup | head -3
```

预期：大概率 `docker: command not found` 或 `Cannot connect to the Docker daemon`；`sudo ok`；`/proc/1/cgroup` 显示容器（cgroup v2 下可能是 `0::/`）。
**意义**：确认"能不能用容器工作流"。不能的话，**所有实验用 conda/uv 隔离 + 持久化 `/workspace` 存 environment.yml**，别把时间浪费在 docker-in-docker 上。

> **可选第 11 条（做推理必跑）**：`vllm serve <模型> --max-model-len 8192` 起服务 + `curl localhost:8000/v1/models` 自测；或用 `rc-tunnel` 暴露给浏览器看。**可选第 12 条（做算子必跑）**：`rocprofv3 --kernel-trace -o /workspace/prof python your_kernel.py`，确认 profiling 产出。

### 5.1 30 分钟时间盒

| 时间 | 动作 | 判据 |
|---|---|---|
| 0–5 min | 命令 1、2 | 卡在、型号/显存对 |
| 5–13 min | 命令 3、4、5 | `gfx1100` + `hipcc` + `torch.cuda.is_available()==True` |
| 13–21 min | 命令 6、7 | 基线 TFLOPS 有数 + `/workspace` 持久化 |
| 21–30 min | 命令 8、9、10 | 版本、外网、Docker 三件事有定论，写进 `/workspace/env-baseline.md` |

### 5.2 Windows 差异（重要）

| 项 | 云端实例（Linux） | 你的 Windows 本机 |
|---|---|---|
| `rocm-smi` | ✅ 可用（首选） | ❌ 不存在；Windows 侧 ROCm 走 **HIP SDK**，用 `hipInfo` / `amd-smi`；`rocminfo` 可能没有 |
| PyTorch + ROCm | ✅ 镜像自带 | ⚠️ **ROCm 版 PyTorch 官方 wheel 只发 Linux**；Windows 上要么 WSL2（等于用 Linux），要么 DirectML/ZLUDA 等非官方路径 → **别在本机折腾，SSH 到云端** |
| SSH 客户端 | — | PowerShell 自带 `ssh`/`scp`；VS Code Remote **不可用**（平台禁端口转发），用终端 + `scp` 同步文件 |
| 路径/换行 | `/workspace` | 用 `scp -P <port> root@<host>:/workspace/` 上传；注意 CRLF 脚本问题（`dos2unix` 或 VS Code 设 LF） |
| 生成密钥 | — | `ssh-keygen -t ed25519 -C "laptop"`（PowerShell 直接可用，见 §3.2） |

---

## 6. 这块 48GB 卡怎么用于"算子 / 推理优化 / AI Infra"求职

> 本节是**推断**（基于 §2 的硬件事实），不是官方说法。

### 6.1 能练 / 不能练

| 能练（对口简历） | 不能练（别写） |
|---|---|
| HIP / Triton kernel（`gfx1100`、wave32、WMMA 16×16×16 FP16/BF16/INT8/INT4） | CDNA MFMA / `v_mfma_*` 指令（gfx11 不支持，编译不过） |
| 用 96MB Infinity Cache / 6MB L2 / 64KB LDS 做 tiling 与 roofline 分析 | FP8/BF8、MXFP4、scaled dot、AITER 的 CDNA kernel（gfx11 无 FP8） |
| `rocprofv3 --kernel-trace` 做 dispatch 级 profiling、occupancy 调参 | 多卡集合通信（RCCL）、8 卡并行（通常只给 1 卡） |
| vLLM/SGLang 部署 + 量化（AWQ/GPTQ/GGUF）+ 吞吐/延迟调优 + hk-dsl | 数据中心级 MIG/虚拟化、InfiniBand 网络栈 |
| 48GB 单卡能塞下的模型尺寸规划、KV cache 估算（AI Infra 核心技能） | "MI300X/CDNA 优化经验"（这段经历是 Radeon/RDNA3） |

来源：RDNA3/gfx1100 速查（[AKA cheatsheet](https://github.com/amd-agi/agentkernelarena/blob/a8666be4067f2ce7d398ac055cf3ef7b48fd408d/src/prompts/cheatsheet/RDNA3_architecture.md)）；WMMA 说明（[GPUOpen RDNA3 WMMA](https://gpuopen.com/learn/wmma_on_rdna3/)）。

### 6.2 48GB 显存能装什么（推算，需实测）

| 模型规模 | FP16/BF16 | INT8/FP8 | 4bit（AWQ/GPTQ） |
|---|---|---|---|
| 7–8B | ✅ 轻松（~16GB） | ✅ | ✅ |
| 14B | ✅（~28GB） | ✅ | ✅ |
| 24B | ⚠️ 极限（~48GB，无 KV 余量） | ✅ | ✅ |
| 27–32B | ❌（~54–64GB） | ✅（~27–32GB） | ✅ |
| 70B | ❌（~140GB） | ❌（~70GB） | ✅ 紧张（~35–40GB，小 batch / 短上下文） |

> 按"2 bytes/参数 + 10~20% 开销"估算；KV cache 随上下文/batch 线性增长，实际以 `torch.cuda.mem_get_info()` 为准。**结论：这块卡最适合"32B 量化推理 + 7~14B 全量微调/LoRA + 算子开发"，不适合 70B 全精度、不适合多卡训练。**

### 6.3 100 小时怎么花（建议）

1. **10h 熟悉**：JupyterLab + SSH + 基线（§5），跑通 vLLM 部署 Qwen 系列，量一遍 tok/s、TTFT。
2. **30h 算子**：HIP/Triton 从 elementwise → softmax → GEMM/GEMV → flash-attention 片段，每次用 `rocprofv3` 记录 → 产出一篇可复现的优化笔记（简历材料）。
3. **30h 推理优化**：vLLM + hk-dsl、量化对比、batch/长度扫描、KV cache 预算表，产出一张性能表。
4. **20h 复现+复盘**：把 2~3 个开源 ROCm 例子（[ROCm examples](https://github.com/ROCm/ROCm)）跑通，整理成 GitHub repo（放 `/workspace` 并 push 到自己的仓库）。
5. **10h 缓冲**：镜像重建、环境折腾、踩坑。

---

## 7. 待确认清单（拿到机器/登录后逐条消掉）

| # | 疑问 | 验证方式 | 影响 |
|---|---|---|---|
| 1 | 卡的准确型号 | §5 命令 2/3（`rocm-smi`、`rocminfo`） | 结论置信度从 85% → 100% |
| 2 | 账号实际可用规格（几张卡/多少核/多少内存） | `rcc catalog list` 或启动表单"规格" | 决定能做多大模型/是否有多卡 |
| 3 | 实际积分余额与剩余小时 | 右上头像"积分与用量" / `rcc status` | 决定实验排期（100h？10h？） |
| 4 | 容器内是否有 Docker | §5 命令 10 | 决定用 conda/uv 还是容器 |
| 5 | 直连 HF / GitHub 的可用性与速度 | §5 命令 9 | 决定模型下载策略（ModelScope/hf-mirror） |
| 6 | 是否有真 `sudo`/`apt` 权限（root 之外的约束） | §5 命令 10 + `apt-get update` | 决定能否装系统级依赖（如 `rocprofiler` 额外包） |
| 7 | 平台镜像的 ROCm/PyTorch/vLLM 真实版本 | §5 命令 8 | 决定能否用 vLLM 0.33 / hk-dsl |
| 8 | 超时回收时长 | 启动表单"超时回收"字段 | 决定长任务是否会被杀 |
| 9 | 100GB 持久化是否对本账号开放 | 启动表单"持久化工作区容量" | 决定能否存多个模型 |
| 10 | Token Factory 是否也在额度内、模型清单 | `GET /v1/models` | 决定是否可零成本做 Agent 侧实验 |

---

## 8. 来源清单

**官方（AMD / ROCm / 平台文档）**
1. AMD AI 开发者计划中文站 — https://developer.amd.com.cn/
2. Radeon Cloud 中国站控制台 — https://developer.amd.com.cn/radeon/
3. AMD Radeon Cloud 官方文档（中文；仓库 `amd-aim/radeon-cloud-docs`）— https://amd-aim.github.io/radeon-cloud-docs/zh-cn/introduction/ ｜ https://github.com/amd-aim/radeon-cloud-docs
4. 官方文档·实例 — https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/instances/
5. 官方文档·SSH — https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/ssh/
6. 官方文档·镜像 — https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/images/
7. 官方文档·存储 — https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/storage/
8. 官方文档·积分 — https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/credits/
9. 官方文档·开发者计划 — https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/developer-program/
10. 官方文档·隧道 — https://amd-aim.github.io/radeon-cloud-docs/zh-cn/guides/tunnel/
11. 官方文档·FAQ / 疑难排查 — https://amd-aim.github.io/radeon-cloud-docs/zh-cn/resources/faq/ ｜ https://amd-aim.github.io/radeon-cloud-docs/zh-cn/resources/troubleshooting/
12. 官方文档·CLI — https://amd-aim.github.io/radeon-cloud-docs/zh-cn/cli/instances/
13. AMD Radeon PRO W7900D 产品页 — https://www.amd.com/zh-cn/products/graphics/workstations/radeon-pro/w7900d.html
14. AMD Radeon PRO W7800 48GB 产品页 — https://www.amd.com/zh-cn/products/graphics/workstations/radeon-pro/w7800-48gb.html
15. AMD Developer Cloud（MI300X，另一条产品线）— https://www.amd.com/zh-cn/developer/resources/cloud-access/amd-developer-cloud.html
16. ROCm 10.2.0 兼容矩阵（2026-08-26，含 W7900D）— https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html
17. ROCm 7.14.0 系统要求（Supported GPUs）— https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html

**中文教程 / 社区**
18. Datawhale × AMD hello-gpu 云算力章（W7900D 48G）— https://github.com/datawhalechina/hello-gpu/blob/main/docs/cloud/amd-radeon-cloud/index.md ｜ https://datawhalechina.github.io/hello-rocm/zh/cloud/amd-radeon-cloud
19. Datawhale × AMD Hello ROCm Part1（CSDN/AtomGit）— https://gitcode.csdn.net/6a2c2a7910ee7a33f27beb77.html
20. 掘金·SSH 三步接入 48GB 卡（2026-08-16）— https://juejin.cn/post/7674134920392392714
21. 掘金·Radeon Cloud 跑 ComfyUI — https://juejin.cn/post/7708476073831530538
22. XFastest·W7900D 上线报道（2025-12-01）— https://news.xfastest.com/156539/radeon-pro-w7900d%e4%b8%8a%e7%b7%9a/
23. 知乎·在 AMD 上跑 LingBot VLA（未打开，403，仅线索）— https://zhuanlan.zhihu.com/p/2088808066225534357
24. B 站·AMD GPU 跑 Qwen3.8-27B 实测（未打开，仅线索）— https://www.snm0516.aisee.tv/video/BV1DMbv69EN3/

**工程参考**
25. RDNA3/gfx1100（W7900）内核优化速查（AMD AKA 项目）— https://github.com/amd-agi/agentkernelarena/blob/a8666be4067f2ce7d398ac055cf3ef7b48fd408d/src/prompts/cheatsheet/RDNA3_architecture.md
26. Triton on RDNA3 速查 — https://github.com/amd-agi/agentkernelarena/blob/a8666be4067f2ce7d398ac055cf3ef7b48fd408d/src/prompts/cheatsheet/triton_rdna3_cheatsheet.md
27. GPUOpen·RDNA3 WMMA 指南 — https://gpuopen.com/learn/wmma_on_rdna3/
28. GPUOpen·Occupancy 解释 — https://gpuopen.com/learn/occupancy-explained/

---

*本文件仅覆盖"资源是什么、怎么接进来、能/不能干什么"。具体两周上手路线、简历与项目组合，另见 `docs/research/` 下其它文件。*
