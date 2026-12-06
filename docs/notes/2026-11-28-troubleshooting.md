# 2026-11-28 实例踩坑记录（都是真事）

> 一天之内换了 4 个实例、崩了 2 次。这份是**症状 → 原因 → 处理**的原始记录，
> 比任何教程都值得先读，因为下一个人（包括未来的你）大概率会踩同一批坑。

## 一、实例为什么会死（唯一硬约束：磁盘 100 GiB）

| 症状 | 原因 | 处理 |
|---|---|---|
| 训练跑到一半实例直接消失 | **`/workspace` 超过 100 GiB，被平台回收** | 下载前先 `df -h /workspace`；一次只放一个模型 |
| 盘从 96 G 直接到 100% 然后挂掉 | 我建议建了 32 G `swapfile`，而容器**不给 swapon 权限**，文件白占 32 G | `rm -f /workspace/swapfile`；**别建 swap** |

**磁盘账本**（100 GiB 总量）：

| 项 | 占用 |
|---|---|
| 32B BF16 权重（17 分片） | ≈ 66 G ← 就是它把盘顶满的 |
| 32B bnb-4bit 权重（4 分片） | ≈ 19 G ← 正确选择 |
| 70B AWQ/GPTQ | ≈ 40 G |
| 14B BF16 | ≈ 28 G |
| 1.5B（冒烟用） | ≈ 3 G（用完删） |
| LoRA 适配器 | < 1 G |

## 二、32B 加载为什么卡死（内存，不是显存）

| 症状 | 观察到的证据 | 原因 |
|---|---|---|
| `Loading weights 87%` 停住，最后实例挂掉 | — | 32B 的 **FP16 权重 66 G 要先进内存再量化**，实例内存撑不住 |
| 换预量化 4bit 后仍有 `Loading weights 0/771` 不动 | 状态栏 **VRAM 36.9%（≈17.7 G）、GPU 100%、RAM 69%**；`utime` 10 秒涨 1001 ticks | **其实已经在训练**，只是 tqdm 在这个环境不刷进度条 |

**结论**：32B 在这台机器上唯一可行的路径是 **加载已经量化好的 bnb-4bit 权重（19 G）**，
不要现场量化 66 G 的 FP16。判断"在不在跑"用 CPU 时间，不要看进度条。

## 三、网络

| 症状 | 原因 | 处理 |
|---|---|---|
| `git clone` 报 `GnuTLS recv error (-110)` | 实例访问 GitHub 不稳定 | 重试 3–5 次基本能过；`git config --global http.version HTTP/1.1` |
| 给 git 配 `ghfast.top` 代理后全部失败 | 该镜像 **403 CONNECT tunnel failed**，不支持 git 隧道 | `git config --global --unset url."https://ghfast.top/https://github.com/".insteadOf` |
| 需要单个文件时 | — | jsdelivr：`https://cdn.jsdelivr.net/gh/<user>/<repo>@<commit>/<path>`（用 commit 号避免 CDN 缓存旧版） |
| `transformers` 加载时无明显输出、疑似卡住 | 去 huggingface.co 做在线检查，超时前一直等 | `export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`（模型已本地时无副作用） |
| 下数据/模型慢 | HF 慢 | 全部走 ModelScope：`modelscope download --model <id> --local_dir <dir>`（几十到一百多 MB/s） |

## 四、代码/版本（都已在脚本里兼容，记录下来备查）

| 报错 | 原因 | 处理 |
|---|---|---|
| `ValueError: Config name is missing`（COIG-CQIA） | 多子集数据集必须给 config | `prep_data.py --config coig_pc`（其他可选：wiki / zhihu / finance / segmentfault / douban / exam / logi_qa / xhs / wikihow / ruozhiba） |
| `SFTConfig.__init__() got an unexpected keyword argument 'warmup_ratio'` | trl 1.19 / transformers 5.24 改了参数名 | 脚本改成**按当前版本接受的参数动态构造**，并打印 `[兼容] 已跳过：['max_seq_length']` |
| `torch_dtype is deprecated` | transformers 5.x 改名 `dtype` | 无视，不影响 |
| `gradient_checkpointing is deprecated`（v6 移除） | 未来改名 `activation_checkpointing` | 当前仍生效，只是警告 |

**本实例实测版本**：

```
python 3.12 | torch 2.10.0+rocm7.2.4.git3d3aa833 | hip 7.2.53211
trl 1.19.0 | transformers 5.24.0 | peft 0.22.0
gfx1100 | 48.0 GB 显存
```

## 五、容器权限（别在这些上面浪费时间）

| 想做的事 | 结果 | 结论 |
|---|---|---|
| `swapon` | `Operation not permitted` | 没有 CAP_SYS_ADMIN，无法加 swap |
| `py-spy dump` | `Permission denied (os error 13)` | ptrace 被禁，改用 `/proc/<pid>/stat` 的 `utime` |
| VS Code Remote-SSH | 连不上 | SSH 禁端口转发，用 git 同步代码 |

**替代方案**：判活看 CPU 时间，不要看进度条：

```bash
P=$(pgrep -f train_qlora.py | head -1)
cat /proc/$P/stat | awk '{print "utime="$14}'; sleep 10; cat /proc/$P/stat | awk '{print "utime="$14}'
# 10 秒涨 ~1000 = 一个核跑满 = 在算
```

## 六、这次得到的正确顺序（下次照这个来）

1. `df -h /workspace` + 确认只放一个模型
2. 用 **预量化 4bit 权重**（19 G），不碰 66 G FP16
3. `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 再跑
4. 不看进度条，看 `utime` 和状态栏的 GPU/VRAM
5. 每 5 步一行 loss，第一行要等 3–8 分钟，**别中断**
---

## GPU 进入坏状态（第三次，2026-12-06）

**症状**：任何 `torch.ones(..., device="cuda")` 都挂住不返回，但 `rocm-smi` 仍显示 GPU 100% 占用。

**这次怎么触发的**：`tools/bench_infer.py`（transformers.generate 加载 14B 4bit + adapter 做批量推理）
在阶段 A 卡住，日志 9 小时没更新；`pkill` 掉进程后 GPU 就再也没恢复。

**判断方法（10 秒）**：

```bash
python -c "import torch; print(torch.ones(4096, device='cuda').sum().item())"
```

秒回 `4096.0` = 好的；挂住要 Ctrl-C = 坏了。

**处理**：`rocm-smi --gpureset -d 0` 值得试一次（容器里通常没权限），否则**只能重建实例**。

**教训**：

1. **推理类脚本（加载大模型 + generate）在这张卡上不可靠**，必须有进度输出，
   否则挂死无法察觉。`bench_infer.py` 就缺这一条。
2. 长任务要分阶段打日志：本次阶段 A 挂死，导致后面 B/C 全部没跑到。
   **价值低的阶段应放到最后**，别放在开头。
3. `pkill`（SIGTERM）不保证能安全收尾；对停在 kernel 里的进程，杀完 GPU 可能就废了。