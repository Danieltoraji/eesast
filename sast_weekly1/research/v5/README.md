# v5 图表复算（7_articlev5）

本目录是 `article/7_articlev5.md` 所用数值图表的脚本与缓存数据；成图仍放在 `article/figures/v5/` 供正文直接引用。

| 文件 | 内容 |
| --- | --- |
| [`make_figures.py`](make_figures.py) | 生成 §4.2 同谷剖面、§5.2 三张分支演化图、§5.3 错误分支概率图 |
| [`plot_dual_figures.py`](plot_dual_figures.py) | 生成 §5.1 的两张正交近似候选图（`d=0.25 m, θ=30°`） |
| [`data/`](data/) | 剖面残差数组缓存、5.3 的逐格概率表；`profile_theta*.npz` 在删掉后会重算 |

从仓库根目录重跑：

```text
python research/v5/make_figures.py
python research/v5/plot_dual_figures.py
```

`make_figures.py` 的 5.3 输入是 `research/experiments/noise_grid_summary.csv` 的 `clear_dMM10_n` 与 `default_bad_clear_dMM10_n` 两列（400 次/格）；它只重绘图和导出概率表，不重跑 Monte Carlo。其余两张图由本脚本直接计算。
