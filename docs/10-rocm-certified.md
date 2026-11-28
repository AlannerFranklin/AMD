# ROCm Certified：认证信息与你的备考路线

> 页面核对日期：2026-11-28 ｜ 来源：<https://developer.amd.com/rocm-certified/>

## 事实

| 项 | 内容 |
|---|---|
| 费用 | **免费**（属于 AMD AI Developer Program，注册即用） |
| 层级 | **Associate（现在可考）** → Professional（Coming Q1'27）→ Expert（Coming Soon） |
| 考试形式 | **Docker 化的 AMD GPU 实验** + 各模块测评 + 认证考试 |
| 奖励 | **Credly 数字徽章**（可挂 LinkedIn）+ **500 ADP Points** |
| 线下场次 | AMD AI DevDay：Austin 2026-10-29、Seoul Q4 2026、**Hong Kong 2026-11-29**（讲师授课 + 动手实验 + 现场考试） |

## Associate 的五个模块

| # | 模块 | 与你现在做的事的重叠度 |
|---|---|---|
| 1 | ROCm Orientation, Setup, and GPU Architecture Fundamentals | ★★★ 你今天已经踩过一部分（ROCm 版本、gfx 代号、驱动） |
| 2 | AMD Instinct Architecture | ★★ Instinct 是 CDNA，你的卡是 RDNA3，**有差异**（见下） |
| 3 | ROCm Libraries and AI Frameworks | ★★★ vLLM / PyTorch-ROCm 那套 |
| 4 | **HIP Programming and CUDA Porting** | ★★★★★ **这就是你 `cuda-kernel-optimization` 仓库的迁移版** |
| 5 | **Performance Optimization and Profiling** | ★★★★★ 你今天在做的：roofline、瓶颈归因、profiler 缺失下的判活 |

**结论：模块 4 和 5 你几乎是"带着作品去考试"。**

## 为什么值得现在做

1. **500 ADP Points**：如果按"1 开发者积分 = 1 GPU 小时"的老规则，这相当于 **500 小时算力**——
   等于把额度从 300 直接翻到 800。这是所有收益里最实的一项，且只需要考过。
2. **Credly 徽章可验证**：简历上比"熟悉 ROCm"强得多，是招聘方点得开的链接。
3. **额外学习成本低**：五个模块里三个跟你的现有工作重叠。
4. **Hong Kong 11/29 线下**：如果能去，in-person 课程 + 现场考试 + 认识 AMD 的人——比线上多一层价值。

## 一个必须注意的差异（也是面试谈资）

课程和考试围绕 **AMD Instinct（CDNA）**：有 MFMA、有 FP8、wave64。
你的卡是 **Radeon PRO W7900（RDNA3/gfx1100）**：**无 MFMA、无 FP8、默认 wave32**。

所以：
- 概念、工具链、HIP 编程、profiling 方法**通用**
- 但 **MFMA / FP8 / wave64 相关的实操你在自己卡上做不了**
- 反过来：**"课上是 CDNA，我在 RDNA3 上踩到了这些不同点"** 是很好的面试素材，
  而且你今天已经有实证（wave32 布局、无 MFMA 导致只能用 WMMA、显存边界）

## 建议排期

| 时间 | 做什么 |
|---|---|
| 本周 | 注册 AI Developer Program，进 AI Academy，报名 Associate；把 5 个模块目录过一遍，标出与你已有知识重合的部分 |
| 2 周内 | 只用 3–5 小时/模块，**跳过你已经会的**（模块 1/4/5 大部分可快进），重点补模块 2（Instinct 架构） |
| 之后 | 做模块测评 + Docker labs，然后约考 |
| 可选 | 关注 Hong Kong 11/29 的 DevDay；若去，提前把模块过完，现场直接考 |

## 待确认（拿到账号后核实）

- [ ] 500 ADP Points 的**兑换规则**：是否等同"500 GPU 小时"？兑换入口在哪？
- [ ] Associate 考试是线上还是必须绑定线下场次
- [ ] 考试是否要求跑通 Docker labs（需要 GPU 环境——你正好有）
- [ ] 有效期与补考政策

> 把这几项确认后填回来，这份文档就是完整的备考计划。
## 账号现状（2026-11-28 核实，浏览器实看）

| 项 | 状态 |
|---|---|
| 报名 | ✅ **You're enrolled**（Associate） |
| 进度 | **0 / 5 个模块，0%**；模块 1 显示 "In progress" |
| 课程平台 | **academy.amd.com**，底层是 **NetExam** LMS（有 Cloudflare 人机验证，自动化浏览器进不去，需本人操作） |
| 线下场次（可见） | Austin 10/29、Seoul Q4、**Hong Kong 11/29**、Paris 12/12、London Q1'27 |

### 关键澄清：学完课程 ≠ 拿证

页面原文把验证拆成三层：**Docker-based AMD GPU labs → module assessments → certification exam**，
而徽章与 500 ADP Points 的条件是 **"Pass the exam"**。

### 进 NetExam 后必须确认的三件事

- [ ] 每个模块末尾是否有 assessment（要逐个通过）
- [ ] **Docker labs 怎么提供**：平台给云端环境，还是自己要准备 Docker + AMD 卡？
      （Radeon Cloud 实例大概率没有 docker，这条最可能卡人）
- [ ] 认证考试的预约入口与形式（线上 or 必须绑线下场次）