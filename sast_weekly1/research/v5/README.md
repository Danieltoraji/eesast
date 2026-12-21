# v5 图表复算（7_articlev5）

本目录是 `article/7_articlev5.md` 所用数值图表的脚本与缓存数据；成图仍放在 `article/figures/v5/` 供正文直接引用。

| 文件 | 内容 |
| --- | --- |
| [`make_figures.py`](make_figures.py) | 生成 §4.2 同谷剖面、§5.2 三张分支演化图、§5.3 错误分支概率图与错支位置偏移图 |
| [`compute_position_offsets.py`](compute_position_offsets.py) | 用与 5.3 相同的 seed 重跑 56 格 × 400 次 Monte Carlo，导出“错支时的光心位置偏移”统计 |
| [`plot_dual_figures.py`](plot_dual_figures.py) | 生成 §5.1 的两张正交近似候选图（`d=0.25 m, θ=30°`） |
| [`data/`](data/) | 剖面残差数组缓存、5.3 的逐格概率表与错支位置偏移表；`profile_theta*.npz` 在删掉后会重算 |

从 `sast_weekly1/` 目录（与 `article/` 同级）重跑：

```text
python research/v5/compute_position_offsets.py   # 重建错支位置偏移 CSV，约 20 秒
python research/v5/make_figures.py
python research/v5/plot_dual_figures.py
```

`make_figures.py` 的 5.3 概率图输入是 `research/experiments/noise_grid_summary.csv` 的 `clear_dMM10_n` 与 `default_bad_clear_dMM10_n` 两列（400 次/格）；错支位置偏移图输入是 `data/wrong_branch_position_offset.csv`（由 `compute_position_offsets.py` 用同一批 trials 重算出的 `|o_D−o_true|` 中位数）。`make_figures.py` 本身不重跑 Monte Carlo；其余图由图内数值直接计算。
