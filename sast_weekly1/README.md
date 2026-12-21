# sast_weekly1 目录导览

> **最终文章：** [📖 排版版 PDF（34 页）](article/7_articlev5.pdf) · [LaTeX 源码](article/7_articlev5.tex) · [Markdown 终稿](article/7_articlev5.md)

这里是《机器人定位老不好？快试试这个》的完整工作区：终稿、排版、插图、数值复核、前期调研和讲义都在这里。**最终发布版只认 `article/7_articlev5.*`**，其余同名带数字的文件是历史稿。

## article/：终稿、排版和写作过程

| 文件 | 作用 |
| --- | --- |
| [`7_articlev5.md`](article/7_articlev5.md) | **最终文字内容**。以后改稿先改这里；数学、图注、表格都在源文件内 |
| [`7_articlev5.tex`](article/7_articlev5.tex) | 由 `build_tex.py` 生成的 XeLaTeX 源码（不要手改） |
| [`7_articlev5.pdf`](article/7_articlev5.pdf) | 由上面源码编译出的 A4 排版版，34 页，带目录、书签、可点击链接 |
| [`build_tex.py`](article/build_tex.py) | Markdown → LaTeX 生成器；`--pdf` 还会调用 XeLaTeX 三次并更新 PDF |
| [`latex_template.tex`](article/latex_template.tex) | XeLaTeX 文档模板：封面、字体、章节/提示框/表格样式、页眉页脚等 |
| [`figures/v5/`](article/figures/v5/) | 终稿使用的图（PNG/SVG 成对）。`fig1_1_normalized_plane.png` 与 `fig1_2_intrinsics_mapping.png` 是给 XeLaTeX 用的同源栅格副本 |
| [`figures/`](article/figures/) | 第 1 章两枚 SVG，以及第 4 章旧稿用图（`ch4_*`） |
| [`image.png`](article/image.png) | 第 0 章“机器人直角转弯”关卡手绘原图的独立文件；终稿采用 `figures/v5/ch0_level_map.png` |

### 历史稿与审稿

按时间顺序：`1_outline.md`（初始大纲）→ `2_article.md`（第一份完整初稿）→ `3_articlev1.md`、`4_articlev2.md`、`5_articlev3.md`、`6_articlev4.md`（逐版修改）→ **`7_articlev5.md`（定稿）**。它们只用于追溯写作过程，不要与终稿混用。

- [`审核意见.md`](article/审核意见.md)：对大纲、初稿和 v1 的审核。
- [`6_articlev4_审稿意见.md`](article/6_articlev4_审稿意见.md)：对 v4 前半部分的专项审稿。
- [`数学探索_已知K_PnP.md`](article/数学探索_已知K_PnP.md)：围绕“已知内参时点数、解数与临界构型”的数学探索工作稿。

### 第 4 章配套脚本（旧稿数值复核）

`ch4_common.py` 是公共几何/RMS 函数；`check_knownk.py`、`check_multipoint.py`、`check_local_minima.py` 做点数/秩、极小值等数值检查；`plot_ch4_dual_figures.py`、`plot_ch4_landscape.py`、`plot_ch4_risk_map.py` 生成旧稿图（其中 `plot_ch4_risk_map.py` 会写出 `ch4_misselection_map.csv`）。这些脚本对应 `6_articlev4.md` 的章内算式；终稿的图与数据另见 `research/v5/`。

## research/：复核、审计和复现

先看 [`research/README.md`](research/README.md) 和 [`research/v5/README.md`](research/v5/README.md)。

| 位置 | 作用 |
| --- | --- |
| [`solvePnP_default_mode_review.md`](research/solvePnP_default_mode_review.md) | 对 OpenCV 默认 `solvePnP` 流程的主复核报告 |
| [`flow/`](research/flow/) | OpenCV 5.0.0 默认路径的源码审计与行为流程 |
| [`audit/`](research/audit/) | 对旧稿断言的逐条审查、反例和探针脚本 |
| [`experiments/`](research/experiments/) | 带噪对照实验的脚本、CSV 汇总和实验报告 |
| [`math/`](research/math/) | 公式、最小二乘和候选/极小口径的独立复算 |
| [`figures/`](research/figures/) | `solvePnP` 默认流程图（PNG/SVG） |
| [`v5/`](research/v5/) | **终稿数值图表的生成脚本与缓存数据**：同谷剖面、分支演化、错误分支概率和位置偏移 |
| `research/*.py` | 按主题命名的探索/复算脚本（含 `tmp_*` 临时探针）；不是发布版主入口 |

复核使用 OpenCV 5.0.0（commit `40738fb16ceddb5fb3fea747585f7ce6abb0605b`）。本地的 `research/opencv-5.0.0/` 是未分发的源码快照，可由 [opencv/opencv 5.0.0](https://github.com/opencv/opencv/tree/5.0.0) 取得。

## 讲义/：同题 68 页讲义

独立的 LaTeX 讲义：`main.tex` 组装 `part0.tex`–`part4.tex` 与 `appendix.tex`，产物为 [`main.pdf`](讲义/main.pdf)（68 页）；说明见 [`讲义/README.md`](讲义/README.md)。`单目相机看平面标签-讲义.pdf` 是同一版的改名副本，`单目相机看平面标签-从线性代数到噪声下的位姿歧义.pdf` 是 73 页旧版，以 `main.pdf` 为准。

## 前期调研与选题资料

- [`可行性评估.md`](可行性评估.md)：最初另一个选题（vibe coding）的可行性评估，后来放弃。
- [`选题候选.md`](选题候选.md)：换题时按往期栏目风格整理的候选清单。
- [`apriltag-选题评估.md`](apriltag-选题评估.md)：最终选定 AprilTag / 单目位姿歧义方向的依据。
- [`apriltag-ipple-ambiguity/`](apriltag-ipple-ambiguity/)：早期研究材料。含可行性报告 `01-…`、原理详解 `02-…`、写作指导 `03-…`、严格数学推导 `04-数学推导.tex` / `.pdf`，以及验证脚本与 `figures/`、`figures_5cm/`。
- [`refs/`](refs/)：调研时保存的 6 篇往期 SAST Weekly 摘录（`ref01`–`ref06`）和外部资料摘录（`ext01`–`ext03`）。[`fetch_refs.ps1`](fetch_refs.ps1) 是抓取脚本。

## 重建

从本目录运行：

```powershell
python article/build_tex.py --pdf
```

需要 Python 3.10+ 和带 `ctex` 的 XeLaTeX（模板设置 `fontset=windows`，需要 Windows 中文字体）；生成过程的中间文件放在 `article/build_tex/`，不纳入版本控制。内容源是 `article/7_articlev5.md`，改完 Markdown 后重新运行即可。

图表复算：按 [`research/v5/README.md`](research/v5/README.md) 运行 `compute_position_offsets.py`、`make_figures.py` 和 `plot_dual_figures.py`。根目录的 [README](../README.md) 给出仓库总览和 PDF 阅读入口。
