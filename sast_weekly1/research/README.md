# solvePnP 默认模式复核 — 导航

> **最终文章：** [`../article/7_articlev5.md`](../article/7_articlev5.md) · [`../article/7_articlev5.pdf`](../article/7_articlev5.pdf)。本目录与 `v5/` 保存对应的复核报告、实验与图表数据。

先读：[`solvePnP_default_mode_review.md`](solvePnP_default_mode_review.md)（结论、流程图与逐项对照）。

| 文件 | 内容 |
| --- | --- |
| [`solvePnP_default_mode_review.md`](solvePnP_default_mode_review.md) | 主报告：默认流程、第四章审查、数字与修订记录 |
| [`../article/6_articlev4.md`](../article/6_articlev4.md) | 已按复核修订的文章（§4.1–4.4、G.3–G.6、D.25） |
| [`figures/solvepnp_default_flow.png`](figures/solvepnp_default_flow.png) / [`.svg`](figures/solvepnp_default_flow.svg) | 行为级流程图（`draw_solvepnp_flow.py` 生成） |
| [`flow/flow_notes.md`](flow/flow_notes.md) | OpenCV 5.0.0 默认路径逐行源码审计（含 4.3.1 逐条核对） |
| [`audit/ch4_claim_audit.md`](audit/ch4_claim_audit.md) | 对 6_articlev4.md 的 4.3/4.4/G.5 逐条审查与反例 |
| [`experiments/report.md`](experiments/report.md) | N=1000 带噪对照：默认 solvePnP vs IPPE 候选 vs LM 极小 |
| [`math/ch4_math_audit.md`](math/ch4_math_audit.md) | 4.1–4.3 公式、最小二乘、候选/极小口径的独立复算 |

复核使用的 OpenCV 5.0.0 源码快照（commit `40738fb16ceddb5fb3fea747585f7ce6abb0605b`）只保存在本机，未随仓库分发；可按 [opencv/opencv 5.0.0](https://github.com/opencv/opencv/tree/5.0.0) 获取。

在 `sast_weekly1/` 下重跑要点：`python research/draw_solvepnp_flow.py`；`python research/experiments/exp_noise.py`；`python research/audit/probe_default_mc3.py`；`python research/math/exp12.py`。

v5 重排的图脚本与数据见 [`v5/README.md`](v5/README.md)。
