# 用卡手册：100 小时怎么不烧在环境上

> 你的预算就是 **≈100 GPU 小时**（每天最多兑 20，券 30 天过期）。同样的 100 小时，
> 有人烧在 `pip install` 和"实例又没了"上，有人能做出三个带数字的项目。差别全在流程。

## 先记住四条硬规则（血泪版，比官方文档重要）

1. **`/workspace` 100 GiB 是硬上限，超了实例直接被回收。** 下载前 `df -h /workspace`，一次只放一个模型。
2. **不要建 swapfile。** 容器 `swapon` 会失败，但文件已经写好了，白占几十 G——上次就是这么把盘打穿的。
3. **32B 只能用预量化 4bit 权重（19 G）**，现场量化 66 G 的 FP16 会卡在加载 87% 然后挂。模型清单见 [07-model-ids.md](07-model-ids.md)。
4. **判活看 CPU 时间，不看进度条。** `Loading weights 0/771` 停住可能其实正在训练。
## 心法：三条，背下来

1. **本地写代码，云上只跑。** 编辑、调语法、改 CMake、写报告——全在 Windows 上做。
   云端只做"必须要有 GPU 才能做的事"：编译、跑、测。**别在 JupyterLab 里逐行调试 Python。**
2. **一次开机 = 一批任务。** 单账号同时只能开 1 台，闲置照扣。开机前把要跑的东西列成清单，
   一次跑完，结果落盘，销毁。
3. **任何没落到 `/workspace` 或 Git 的东西，都会消失。** 不是"可能"，是"一定"。

## 标准会话：八步，照抄

```powershell
# 0) 预检（不花钱，本地跑）
rcc credits status           # 余额够不够这次会话
rcc instance status          # 有没有忘了销毁的实例（有就立刻删）
git -C E:\AMD status -sb     # 代码推上去了吗

# 1) 启动实例（勾持久化 /workspace）
rcc instance create          # 交互式：PyTorch · Stable + 1 GPU

# 2) 进环境
rcc instance ssh             # 或浏览器点「打开 Notebook」

# 3) 一键初始化（每次开机都要跑，包不保留）
bash /workspace/AMD/tools/bootstrap.sh

# 4) 跑
python tools/probe.py                 # 首发：确认设备与实测峰值
bash projects/p1-hip-kernels/run_all.sh

# 5) 结果落盘
cp -r results/* /workspace/results/   # 一定要在 /workspace 下
git add -A && git commit && git push  # 代码与报告走 Git 最稳

# 6) 回传（可选，产物大时才用）
scp -P <port> root@<host>:/workspace/results/*.csv E:\AMD\results\

# 7) 销毁 —— 最关键的一步
rcc instance delete --yes
rcc instance status          # 必须确认没有 running

# 8) 记账（见下文 ledger）
```

配套脚本：

| 文件 | 在哪跑 | 作用 |
|---|---|---|
| [`tools/rc.ps1`](../tools/rc.ps1) | 本地 Windows | 封装 `rcc`：`status/up/ssh/down`，`down` 前强制确认 |
| [`tools/bootstrap.sh`](../tools/bootstrap.sh) | 实例内 | 建目录、装依赖（不装 torch）、拉代码、打印环境卡 |
| [`tools/probe.py`](../tools/probe.py) | 实例内 | 打印设备卡 + 实测显存带宽 + FP32 吞吐，和理论峰值对账 |

> 三个脚本都**没在真实实例上验证过**（本机是 Windows + RTX 4070 Ti Super，连不进 Radeon Cloud）。
> 首次使用按报错修，修完把改动用 PR 提到本仓库——这本身就是"能干活"的证据。

## 三种工作姿势，选哪个

| 姿势 | 怎么做 | 适合 | 缺点 |
|---|---|---|---|
| **A. 浏览器 JupyterLab** | 控制台「打开 Notebook」 | 首次摸索、看图表、跑 notebook | 改多个文件很痛苦 |
| **B. SSH 终端** | `rcc instance ssh`，用 `vim`/`nano` | 跑脚本、看日志、编译 | 无 IDE 补全 |
| **C. 本地 IDE + Git 同步**（推荐） | 本地 VS Code 写，`git push`，实例里 `git pull` | **所有正式项目** | 改一行也要 commit |

**为什么不能用 VS Code Remote-SSH**：平台的 SSH **禁了端口转发**，Remote-SSH 的数据通道建不起来。
别去改配置、别换插件，这条路是封的。姿势 C 是官方给的正解：代码在 GitHub 上流动，不依赖隧道。

## 首次使用：30 分钟验证清单

按时间盒分四段。**全部通过再开始烧积分做正事。**

**0–5 分钟：确认卡是什么**

```bash
rocm-smi                                    # 应看到 48GB 显存
rocminfo | grep -E "Marketing Name|gfx|Compute Unit" | head -20
# 期望：AMD Radeon PRO W7900(D) / gfx1100 / 96 CU
```

**5–13 分钟：确认软件栈**

```bash
hipcc --version
python --version
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
# 期望：2.x.x+rocmX.Y / 'X.Y...' / True
pip list | grep -Ei "vllm|sglang|triton|transformers|flash"
nproc; free -g; df -h /workspace        # 16 核 / 55G / 25G 持久盘
```

**13–21 分钟：确认能编译、能测**

```bash
cd /workspace && git clone https://github.com/AlannerFranklin/AMD.git amd 2>&1 | tail -2
cd amd && python tools/probe.py
# 期望：matmul 实测吞吐接近理论值的 60%+；显存带宽 700 GB/s 以上（大数组档）
```

**21–30 分钟：确认外部依赖（决定后面怎么拿模型）**

```bash
time curl -sI https://huggingface.co | head -1        # 直连 HF 通不通
time curl -sI https://hf-mirror.com | head -1         # 镜像通不通
time curl -sI https://www.modelscope.cn | head -1     # 魔搭通不通
which docker && docker ps                             # 有没有 docker（大概率没有）
echo $HF_ENDPOINT                                     # 有没有预设镜像
```

把这四条的结果记进 `docs/ledger.md`，以后每次开机都省一遍重试。

## 省积分的六个动作

1. **小数据先调通。** 用 N=1M 调 kernel 正确性，最后一轮才跑 N=1G 出正式数据。
2. **模型权重放 `/workspace`，别每次重下。** 25 GB 放得下 1–2 个 7B/14B；32B 4bit 要 18 GB。
   下载完 `du -sh /workspace/*` 看一眼，别把盘塞满导致跑一半失败。
3. **`requirements.txt` 不带 `torch`。** 写了就会装 CUDA 版，GPU 直接消失（官方文档专门警告过）。
4. **结果只回传 CSV/JSON/PNG，不回传模型和日志。** 日志在实例里 `grep` 完再决定要不要拉。
5. **开跑前 `rcc instance status` 二次确认没有僵尸实例。** 忘记销毁是最大的浪费——一晚能烧 8 小时。
6. **免费的先白嫖。** Token Factory 不耗积分，能调 deepseek/qwen/glm。做应用层、造测试数据、
   做 LLM-as-judge 评估，全走 Token Factory，积分只留给 GPU 上的事。

## 踩坑表（都是会真实发生的）

| 现象 | 原因 | 处理 |
|---|---|---|
| `torch.cuda.is_available()` 变 False | 手贱 `pip install torch` 装了 CUDA 版 | 重开实例；`requirements.txt` 里删掉 torch |
| 实例突然消失、数据没了 | 余额不足，扣不出积分被直接删 | 代码推 Git、产物放持久化 `/workspace`；每天兑换一次 |
| 重新开机代码没了 | 没勾持久化，或换了 25G/100G 另一档容量 | 启动表单固定同一档；代码始终走 Git |
| 磁盘写满、跑一半失败 | 25 GB 被模型权重 + 日志塞满 | `du -sh /workspace/*`；权重用完删；日志别囤 |
| VS Code Remote 连不上 | SSH 禁端口转发 | 改用 Git 同步（姿势 C） |
| `pip install flash-attn` 编译失败 | 上游按 CUDA 写，AMD 上要用别的实现 | 用 Triton FA / CK / 镜像自带 / `hk-dsl` |
| `rocprofv3 --pmc` 全是 0 | 共享实例的 amdgpu perf level 不支持 | 只用 `--kernel-trace` 拿时长；计数器读不到就标"待验证" |
| 起不来，报 no matching node | 资源池满了 | 换资源池/更小规格，或隔一会儿再开 |

## 记账：不记账一定会超支

每次会话结束往 [`docs/ledger.md`](ledger.md) 加一行。一个月后你能看出时间到底花在哪——

| 日期 | 用途 | GPU 小时 | 余额 | 产出 |
|---|---|---|---|---|
| 2026-11-28 | 环境验证 + probe | 1.0 | 100 | 设备卡、带宽基线 |
| | | | | |

**关键指标不是"用了多少小时"，是"每小时产出多少条可复现的数字"。**
一周下来如果每小时产出低于 1 条，说明流程有问题，不是卡的问题。
