# projects/

真正要跑起来的代码放这里。两个目录，对应 [docs/03-projects.md](../docs/03-projects.md)：

```
p1-hip-kernels/    # P1：六个算子的 HIP 实现 + WMMA matmul
  vector_add/  reduction/  scan/  histogram/  matmul/  softmax/
  build.sh          # 一条命令编译全部
  run_all.sh        # 一条命令跑全部并输出对比表
  results/          # 每次运行的 CSV（进 Git 的那份要小）

p2-serving/        # P2：单卡推理优化
  serve.sh          # 起 vLLM / SGLang（固定参数）
  bench.sh          # 固定 prompt 集压测，输出 TTFT/TPOT/吞吐
  prompts/          # 长短各半的固定测试集（保证跨次可复现）
  results/          # 每个旋钮一组 CSV
```

## 开工纪律

1. **先能对拍，再谈性能。** 每个 kernel 第一版必须有 CPU 参考实现和误差阈值。
2. **一配置一文件。** `results/<日期>-<配置>.csv`，文件名里写清所有变量（不要叫 `result2.csv`）。
3. **同一组实验一次跑完。** 实例按小时计费，跨会话重测的绝对值不可比。
4. **大产物不进 Git。** CSV 小可以进；模型、日志、`build/` 一律 `.gitignore`。
