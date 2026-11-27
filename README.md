# AMD · 48 GB ROCm 实战仓库

> 用 AMD 给的那张 **Radeon PRO W7900 48GB（`gfx1100`）** 云实例，把 **GPU 算子 / 推理优化**
> 这条路走成可验证、可展示、可面试的成果。
>
> 配套的那个仓库是 [cuda-kernel-optimization](../../cuda-kernel-optimization/README.md)（NVIDIA 侧，
> 已经做到 DRAM 峰值 87%）——**这里是它的 AMD 对照组**，不是从零开始的新手作业。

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

## 三个项目（详见 [docs/03-projects.md](docs/03-projects.md)）

| 项目 | 一句话 | GPU 小时 | 为什么值得做 |
|---|---|---|---|
| **P1 · CUDA→HIP 六算子迁移与 RDNA3 对标** | 把 [cuda-kernel-optimization](../../cuda-kernel-optimization/README.md) 搬到 gfx1100，重做 roofline，含 **WMMA 重写 matmul** | 37 | 你手上有现成素材，别人抄不走；面试能讲"为什么同一段代码在两种架构上差 1.8 倍" |
| **P2 · 48 GB 单卡推理优化** | Qwen3-8B / 32B-AWQ 端到端 serving 调优，每步独立加速比 | 30 | 对口需求量最大的岗位，48 GB 刚好能装 32B 4bit 做真实验证 |
| **P3 · 上游贡献** | 一个 merged PR 或一个被 maintainer 回复的 issue | 10 | 简历上唯一能"点开看"的证据 |

应急版（只有 40 小时）：matmul + reduction 的 WMMA 迁移 + 8B 推理两个旋钮 + 一个 issue。

---

## 目录

```
docs/
  00-facts.md        这张卡是什么、积分经济学、48GB 容量表
  01-playbook.md     用卡手册：八步会话、三种工作姿势、省积分、踩坑表
  02-porting.md      CUDA→HIP 差异清单（九条硬差异）+ 逐算子迁移卡
  03-projects.md     三个项目的范围、步骤、验收、简历句、面试故事
  04-roadmap.md      12 周排期与每周检查点
  ledger.md          积分台账（每次会话记一行）
  notes/             随手笔记（写文章和简历的原料）
  research/          三份调研原文：平台与接入 / ROCm 生态 / 岗位与面试考点
tools/
  rc.ps1             本地：实例生命周期（Windows）
  bootstrap.sh       实例内：依赖 + 代码 + 环境卡
  probe.py           实例内：实测带宽与算力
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
