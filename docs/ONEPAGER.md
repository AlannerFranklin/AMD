> 📌 额度已上调到 300–500 小时，主计划改为 [05-plan-300h.md](05-plan-300h.md)（32B 微调 + 70B 量化部署）。本页是一页纸摘要。

# 一页纸：48GB AMD 卡怎么用

> 完整版在仓库 `E:\AMD`（已初始化本地 Git，`git push -u origin main` 即可上传）。
> 这页只留最关键的判断，手机上看完就能动手。

## 1. 你手上的是什么

不是一块插在机箱里的卡，是 **AMD Radeon Cloud（中国站）的一台云实例**：

- 型号 **Radeon PRO W7900D 48GB**（`gfx1100`，96 CU，864 GB/s，无 MFMA 只有 WMMA）
- 计费 **1 GPU = 1 积分/小时**，新号 ≈ 100 小时，每天最多兑 20 小时
- 单账号**同时只能开 1 台**，**闲置照扣**，余额不足时实例会被**直接删掉**
- SSH 禁端口转发 → VS Code Remote 连不上，代码用 Git 同步

所以真正要管的是**积分**，不是显卡。

## 2. 三个判断

**① 你的起点比你想的高。**
`cuda-kernel-optimization` 那个仓库已经把六个算子推到峰值 87%、有 roofline、有 ncu、有 SASS。
你缺的不是基础，是**第二后端**。

**② 最高杠杆的做法：把那个仓库搬到 gfx1100 上重做一遍。**
这是别人抄不走的素材：同一个人、同一段代码、两种架构、能解释为什么差。
面试里"为什么同一段代码在 Ada 和 RDNA3 上差 1.8 倍"这种问题，答得出来就是资深，答不出来就是新手。

**③ 岗位排序（按需求/竞争比）。**
推理优化 > GPU 算子 > 异构与国产卡适配。
你的 AMD 经历是第三类的最强证据，也是前两类的加分项——但**别把所有筹码压在 AMD 上**，
CUDA 仍是主战场。

## 3. 12 周（≈78 GPU 小时）

| 周 | 做什么 | 产出 |
|---|---|---|
| W0 | 开机验证、probe 基线 | 设备卡 + 实测带宽/算力 |
| W1–2 | 六算子 hipify 迁移，reduction/histogram 复现 | 编译通过 + 对拍通过 |
| W3 | matmul FP32 迁移、寄存器调优 | 占峰值百分比 |
| W4 | **WMMA 重写 matmul**（主力） | `v_wmma` 反汇编证据 |
| W5 | 双卡对照大表 + 报告 | 项目 P1 完成 |
| W6–8 | vLLM + Qwen3-8B/32B 推理调优 | TTFT/TPOT/吞吐 每步加速比 |
| W9 | SGLang 对照 + 结论 | 项目 P2 完成 |
| W10–11 | 上游 issue/PR + 仓库打磨 | 一个能点开的链接 |
| W12 | 不开机：写文章、改简历、模拟面试 | 三条数字化简历句 |

## 4. 今天做的三件事（不花积分）

1. 装 CLI：`python -m pip install amd-oneclick-sdk`，然后 `rcc credits status`
   （注意：本机 PATH 上的 `rcc` 可能是 Anaconda 里 R 语言的同名程序，仓库里的
   `tools\rc.ps1` 会自动绕开它）
2. 读 `docs/00-facts.md`（规则）和 `docs/04-roadmap.md`（排期）
3. 开机后先跑 `bash /workspace/AMD/tools/bootstrap.sh` + `python tools/probe.py`

## 5. 两个雷，踩了就白烧

- **永远别 `pip install torch`**：会把镜像的 ROCm 版换成 CUDA 版，PyTorch 立刻看不到 GPU。
- **永远别忘销毁实例**：`rcc instance delete --yes`。闲置一晚 = 8 小时没了，
  而 100 小时的预算撑不了几个晚上。

---

配套文档（都在仓库 `docs/` 里）：
`00-facts.md` 资源事实与容量表 · `01-playbook.md` 用卡手册与踩坑 ·
`02-porting.md` CUDA→HIP 九条硬差异 · `03-projects.md` 三个项目规格 ·
`04-roadmap.md` 逐周检查点 · `research/` 三份带来源的调研原文
