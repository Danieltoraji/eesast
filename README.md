# SAST Weekly｜机器人定位老不好？快试试这个

**从数学原理和数值计算出发，探究机器人定位漂移的原因。**

### [📖 阅读排版版 PDF（34 页，推荐）](sast_weekly1/article/7_articlev5.pdf)

[LaTeX 源码](sast_weekly1/article/7_articlev5.tex) · [Markdown 原稿](sast_weekly1/article/7_articlev5.md) · [sast_weekly1 目录导览](sast_weekly1/README.md) · [图表与数据复现](sast_weekly1/research/v5/README.md)

一块 5 cm 的 AprilTag 贴在场地墙上，单目相机只看到四个带噪声的角点。为什么同一个 `solvePnP` 有时给出正常位姿，有时会沿着谷底慢慢漂，有时却会突然跳到另一支错误分支？

本文从相机模型和线性代数讲起：先说明无噪声、点位一般的理想情形下 PnP 为什么可以唯一求解，再把噪声放回来，用重投影误差地形解释**同一分支内的平移–旋转简并**和**不同分支之间的误选**，最后用 56 格 × 400 次的 Monte Carlo 展示两种错误的概率与后果，并给出工程上的应对办法。只要了解矩阵的乘法和秩就可以读；超纲的推导可以跳过。

## 仓库地图

| 位置 | 作用 |
| --- | --- |
| [`sast_weekly1/article/7_articlev5.pdf`](sast_weekly1/article/7_articlev5.pdf) | 最终文章的排版版：A4，34 页，带目录、书签和可点击链接 |
| [`sast_weekly1/article/7_articlev5.tex`](sast_weekly1/article/7_articlev5.tex) | 同一文章的 XeLaTeX 源码 |
| [`sast_weekly1/article/7_articlev5.md`](sast_weekly1/article/7_articlev5.md) | Markdown 终稿与内容真源；改稿改这里 |
| [`sast_weekly1/article/build_tex.py`](sast_weekly1/article/build_tex.py) | Markdown → LaTeX 生成器；`--pdf` 会再调用 XeLaTeX 并更新 PDF |
| [`sast_weekly1/article/latex_template.tex`](sast_weekly1/article/latex_template.tex) | 封面、版式、提示框、图表与标题样式等 XeLaTeX 模板 |
| [`sast_weekly1/article/figures/`](sast_weekly1/article/figures/) | 文章插图；终稿用图在 [`figures/v5/`](sast_weekly1/article/figures/v5/) |
| [`sast_weekly1/research/`](sast_weekly1/research/) | 公式复核、行为审计、实验数据与成图脚本；先看 [研究导航](sast_weekly1/research/README.md) |
| [`sast_weekly1/讲义/`](sast_weekly1/讲义/) | 同一主题的 68 页讲义，独立的 LaTeX 工程；见 [讲义说明](sast_weekly1/讲义/README.md) |
| [`sast_weekly1/apriltag-ipple-ambiguity/`](sast_weekly1/apriltag-ipple-ambiguity/) | 前期选题调研、原理详解与独立数学推导 |
| [`sast_weekly1/refs/`](sast_weekly1/refs/) | 调研时保存的往期文章和数据摘录 |
| [`tools/xiumi/`](tools/xiumi/) | 本地 Markdown → 秀米草稿排版工具；见 [工具说明](tools/xiumi/README.md) |

工作区里的旧版本、审稿意见、早期探索和每个脚本/数据文件的作用，集中在 **[sast_weekly1/README.md](sast_weekly1/README.md)**。

## 重建 PDF

需要 Python 3.10+、XeLaTeX（MiKTeX/TeX Live 的 ctex 宏包及常用包）和 Windows 中文字体（模板使用 `fontset=windows`）。从仓库根目录运行：

```powershell
python sast_weekly1/article/build_tex.py --pdf
```

脚本会先从 Markdown 重新生成 `7_articlev5.tex`，再直接调用 XeLaTeX 三遍，最后把 PDF 写回 `sast_weekly1/article/7_articlev5.pdf`。中间文件和预览在 `sast_weekly1/article/build_tex/`，已在 `.gitignore` 中忽略。

`7_articlev5.tex` 是生成文件，不要直接手改；内容以 `7_articlev5.md` 为准。在 Linux/TeX Live 上，可把 `latex_template.tex` 中的 `fontset=windows` 改成 `fontset=fandol` 以使用 TeX Live 自带中文字体。

文章中的数值图与缓存数据可由 [`sast_weekly1/research/v5/README.md`](sast_weekly1/research/v5/README.md) 的步骤重跑（需要 NumPy、SciPy、Matplotlib、OpenCV）。

## 许可

本仓库暂未指定开源许可证；文章与自制图表的版权归原作者所有，转载、复用或再分发前请先与作者联系。文中引用的论文、OpenCV 资料和链接，权利归各原作者所有。
