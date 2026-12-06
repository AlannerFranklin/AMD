# AMD · 48 GB ROCm 实战仓库

> 用 AMD 给的那张 **Radeon PRO W7900 48GB（`gfx1100`）** 云实例，把 **GPU 算子 / 推理优化**
> 这条路走成可验证、可展示、可面试的成果。
>
> 配套的那个仓库是 [cuda-kernel-optimization](../../cuda-kernel-optimization/README.md)（NVIDIA 侧，
> 已经做到 DRAM 峰值 87%）——**这里是它的 AMD 对照组**，不是从零开始的新手作业。

---

## 当前进度（2026-11-28）

| 环节 | 状态 | 证据 |
|---|---|---|
| 实例与工具链 | ✅ | `torch 2.10.0+rocm7.2.4` / `hip 7.2.53211` / `gfx1100` 48 G |
| 1.5B 冒烟（链路验证） | ✅ | loss 4.62→0.95，峰值 2.07 G，2.67 s/it（[笔记](docs/notes/2026-11-28-qlora-smoke.md)） |
| 32B 预量化 4bit 加载 | ✅ | 显存 ≈17.7 G，GPU 100%，进入训练循环 |
| **32B QLoRA 完整 epoch** | ✅ | 63 步 / 32 分 13 秒 / 30.69 s/it / 峰值 24.15 GB（COIG 500 条） |
| **Glaive 函数调用微调（8156 条）** | ✅ | **1020 步 / 8h18m / 29.31 s/it / 峰值 23.67 GB**；严格 schema **0%→93.05%**（906 题全量，[报告](docs/notes/2026-11-29-glaive-finetune-result.md)） |
| **14B vs 32B / 选择能力 / 吞吐** | ✅ | 14B 96.5% ≥ 32B 95.0%（3 候选）；bs2 训练 −29% 精度不变；14B 推理 12.1 vs 32B 3.4 tok/s（[报告](docs/notes/2026-12-02-day4-results.md)） |
| **定向过采样消融** | ✅阴性 | 过采样 3× 后准确率 **0.9350 → 0.9350**（完全无效）；据错误分类定位到"数据规范问题"，推出 `normalize_targets.py`（[报告](docs/notes/2026-12-03-oversampling-negative.md)） |
| **评估口径修正（宽容口径）** | ✅ | gold 约定不一致 → 严格口径低估；宽容口径下 **32B 0.947 / 14B 0.944**（差 0.3 pt，噪声内）（[报告](docs/notes/2026-12-04-tolerant-metric.md)） |
| 关键结论 | — | **32B 必须用预量化 4bit（19 G）**；现场量化 66 G FP16 会撑爆内存；训练吞吐 ≈ 80 token/s（≈15% 峰值） |

踩坑全记录：[docs/notes/2026-11-28-troubleshooting.md](docs/notes/2026-11-28-troubleshooting.md)
· 当日决策日志：[docs/notes/2026-11-28-session-log.md](docs/notes/2026-11-28-session-log.md)

---

## 🚀 开机一条命令（睡觉版）

```bash
cd /workspace && for i in 1 2 3 4 5; do git clone -q https://github.com/AlannerFranklin/AMD.git AMD && break; sleep 5; done
nohup bash /workspace/AMD/projects/p3-structured/run_all.sh > /dev/null 2>&1 &
```

自检 → 依赖 → 模型 → 数据 → **审计** → 基线 → 训练 → 评估 → **自动报告 + 推 Git**，约 2.5 小时。
细节见 [docs/12-one-command.md](docs/12-one-command.md)。

---

## ⭐ 明天从这里开始

**新实例开机 → 照 [docs/11-tomorrow-start-here.md](docs/11-tomorrow-start-here.md) 一步步做。**
里面有：启动表单怎么选、为什么必须用临时盘（持久盘只有 25 GiB，放不下模型）、
从零到"微调前后对照"的完整命令、决策树、关机前三件事、以及今天所有被证伪的判断。

---

## 30 秒读懂现在的局面

| 你以为的 | 实际的 |
|---|---|
| 我得到了一张 48GB 显卡 | 你得到的是 **按小时计费的云实例**：1 GPU = 1 积分/小时，新号 **≈100 小时**，单账号同时只能开 1 台，闲置照扣，余额不足会**直接删掉实例** |
| 我要学 ROCm | 你已经有 CUDA 算子优化的完整功底（六个算子、roofline、ncu、SASS）。**该做的是把已有资产搬到第二后端，做出跨架构对照**，而不是重学一遍基础 |
| 我要"往 GPU 方向发展" | 需求量最大的是**推理优化**；护城河最深的是**算子**；竞争者最少但被低估的是**异构/国产卡软件栈适配**——你的 AMD 经历恰好是第三类的最强证据，也是前两类的加分项 |

**一句话策略**：把这张卡当成"第二后端"，产出一份**别人没有的跨架构对照证据**；
CUDA 仍是主战场，ROCm 是你的差异化武器，不是替代品。

---

## 今天就能做的三件事（不花积分）

1. **读懂规则**：[docs/00-facts.md](docs/00-facts.md) —— 这张卡是什么、积分怎么烧、48 GB 能装什么。
2. **装好本地 CLI**（Windows）：
   ```powershell
   python -m pip install amd-oneclick-sdk
   rcc --version
   .\tools\rc.ps1 status          # 余额 + 有没有忘了销毁的实例
   ```
   > 本机 PATH 上的 `rcc` 可能是 Anaconda 里 R 语言的同名编译器；`tools/rc.ps1` 会自动绕开它。
3. **读完路线**：[docs/04-roadmap.md](docs/04-roadmap.md)（12 周，78 GPU 小时，逐周检查点）。

## 开机后第一件事

```bash
bash /workspace/AMD/tools/bootstrap.sh      # 装依赖、拉代码、打印环境卡
python /workspace/AMD/tools/probe.py        # 设备卡 + 实测带宽/算力，对照理论峰值
```

细节与踩坑见 [docs/01-playbook.md](docs/01-playbook.md)。**用完立刻销毁实例**，这条比任何优化都值钱。

---

## 主计划（详见 [docs/05-plan-300h.md](docs/05-plan-300h.md)）

额度 300–500 小时，目标是 **32B 微调 + 70B 量化部署**。主线是 48 GB 单卡的 LLM 工程闭环：

| 阶段 | 内容 | 小时 |
|---|---|---|
| S0 | 环境验证、probe 基线 | 8 |
| S1 | 官方课程刷分（只认真学量化 + LLM 架构 + 智能体入门） | 12 |
| S2 | **32B QLoRA 微调**（公开数据集） | 60 |
| S3 | **70B 4bit 单卡部署**（边界实测） | 60 |
| S4 | 量化与精度权衡（≤14B 自量化 + 32B/70B 现成权重） | 45 |
| S5 | 服务化压测（vLLM vs SGLang） | 35 |
| S6 | 跨架构算子对照（可选，只做 matmul WMMA） | 12 |
| S7 | Agent × kernel 探索（可选，AMD AKA 方向） | 40 |
| S8 | ROCm 认证 + 作品集 | 15 |

**能力边界先算清**：32B BF16 = 64 GB 装不下 → 只能 QLoRA；70B 4bit ≈ 40 GB 能部署 →
但自己做量化的上限是 ≤14B。详见 [05-plan-300h.md §2](docs/05-plan-300h.md)。

> 旧的 100 小时方案（[03-projects.md](docs/03-projects.md) + [04-roadmap.md](docs/04-roadmap.md)）
> 保留作应急版：只够 1/3 时间时的砍法。

---

## 目录

```
docs/
  00-facts.md        这张卡是什么、积分经济学、48GB 容量表
  01-playbook.md     用卡手册：八步会话、三种工作姿势、省积分、踩坑表
  02-porting.md      CUDA→HIP 差异清单（九条硬差异）+ 逐算子迁移卡
  03-projects.md     【旧】100 小时版三个项目（应急用）
  04-roadmap.md      【旧】100 小时版 12 周排期
  05-plan-300h.md    ★ 主计划：300 小时、能力边界、课程策略、阶段验收
  07-model-ids.md    已验证可用的模型仓库（32B/70B/14B，含大小与用途）
  09-optimization-backlog.md  ★ 问题清单与优化路线（每条都可做成项目）
  10-rocm-certified.md  ★ ROCm 官方认证：5 模块 + 500 积分 + 你的备考路线
  11-tomorrow-start-here.md  ★★ 新实例启动手册（明天先看这个）
  ONEPAGER.md        一页纸速览（发给手机看的那份）
  ledger.md          积分台账（每次会话记一行）
  notes/             随手笔记（写文章和简历的原料）
  research/          三份调研原文：平台与接入 / ROCm 生态 / 岗位与面试考点
tools/
  rc.ps1             本地：实例生命周期（Windows）
  bootstrap.sh       实例内：依赖 + 代码 + 环境卡
  probe.py           实例内：实测带宽与算力
  vram_probe.py      实例内：测容器实际可用显存
  artifacts.sh       实例内：每天打包/恢复中间产物（不传模型）
  save_adapter.sh    实例内：归档 adapter + manifest + sha256（三要素绑定）
  env_snapshot.py    实例内：记录确切软件版本（可复现性最后一环）
  eval_progress.sh   实例内：一步查看评估进度
  alive.sh           实例内：判进程在算还是卡死（不依赖进度条）
  watch_training.sh  实例内：另一个终端实时看训练进度
projects/            P1/P2 的代码（待开工）
```

## 调研原文（都是带来源的）

- [docs/research/amd-cloud.md](docs/research/amd-cloud.md) —— 平台是什么、48GB 是哪张卡（置信度 85%）、
  怎么接进来、6 类硬限制、10 条验证命令。
- [docs/research/rocm-ecosystem.md](docs/research/rocm-ecosystem.md) —— ROCm 版本与支持矩阵、框架栈成熟度、
  profiler 现状、哪些方向"坑多缺人容易出成果"、可跑仓库清单。
- [docs/research/career-market.md](docs/research/career-market.md) —— 6 类岗位对比、五层面试考点、
  三档门槛标尺、**"岗位要求 → 项目产出 → 面试故事"12 行映射表**、薪资区间、反自嗨自查。

## 两条别踩的线

1. **别把 AMD 当唯一栈。** 只做 HIP 会把路走窄——CUDA 岗位仍是多数。这张卡的定位是"第二后端 + 差异化证据"。
2. **别做"跑通型"项目。** "我用 vLLM 跑起了 Qwen"不是项目。有数字、有归因、有反直觉发现的才是。

---

## 关于这份文档的诚实说明

- 平台规则、镜像版本、积分规则出自 AMD 官方文档仓库（2026-11 快照），可信度高；
  但**你账号实际拿到什么规格、多少余额、镜像小版本，只能开机实测**。
- 硬件参数（96 CU / 864 GB/s / 无 MFMA / LDS 64 KiB / wave32 默认）出自 AMD 官方 RDNA3 优化资料。
- `tools/` 下三个脚本**未在真实实例上验证过**（本机是 Windows + RTX 4070 Ti Super）。
  首次使用按报错修，修完提 PR 到这个仓库——**这本身就是第一份"能干活"的证据**。
