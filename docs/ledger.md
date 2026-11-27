# 积分台账

> 每次会话结束加一行。一个月后你能看出时间到底花在哪。
> 自动记账：`.\tools\rc.ps1 down -Yes -Hours 4 -Note "P1 WMMA 第一版"`
>
> **关键指标不是"用了多少小时"，是"每小时产出多少条可复现的数字"。**

| 日期 | 用途 | GPU 小时 | 余额 | 产出 |
|---|---|---|---|---|
| | | | | |

## 待消掉的不确定项（开机后逐条填）

- [ ] 实际规格：`___ GPU · ___ 核 · ___ GB 内存 · 1 积分/小时`
- [ ] `rocm-smi` 报的显存：___ GB
- [ ] `rocminfo` 报的型号 / gfx：________ / ________
- [ ] `torch.__version__` / `torch.version.hip`：________ / ________
- [ ] 镜像里有没有 vLLM / SGLang / Triton：________
- [ ] 持久化 `/workspace` 容量：___ GB（25 还是 100）
- [ ] HuggingFace 直连：通 / 不通；镜像方案：________
- [ ] 有没有 docker：有 / 没有
- [ ] SSH 端口转发：确认不可用（VS Code Remote 走不通）
- [ ] Token Factory API Key 是否已拿到：是 / 否
