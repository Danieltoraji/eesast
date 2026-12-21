# -*- coding: utf-8 -*-
"""Render the behavior-level flowchart for OpenCV 5.0.0 solvePnP default mode."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'Noto Sans SC', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'mathtext.fontset': 'dejavusans',
    'font.size': 11.5,
})

INK='#10233f'; SLATE='#475569'; BLUE='#155e9c'; BLUE_BG='#eaf3fb';
AMBER='#a44a00'; AMBER_BG='#fff7e8'; TEAL='#0f6b61'; TEAL_BG='#eaf8f5';
PURPLE='#4c3a91'; PURPLE_BG='#f4f0ff'; GRID='#cbd5e1'; GREY='#64748b'; LIGHT='#f8fafc'

fig, ax = plt.subplots(figsize=(15.6, 28.0))
ax.set_xlim(0, 100); ax.set_ylim(200, 0); ax.axis('off')

def box(cx, top, w, h, title, body=None, fc='white', ec=SLATE, lw=1.5, ts=12.0, bs=10.8, bold_title=True):
    p = FancyBboxPatch((cx-w/2, top), w, h, boxstyle='round,pad=0.25,rounding_size=1.0',
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    if body:
        ax.text(cx, top + h*0.33, title, ha='center', va='center', color=INK, fontsize=ts,
                fontweight=('bold' if bold_title else 'normal'), zorder=3)
        ax.text(cx, top + h*0.67, body, ha='center', va='center', color=INK, fontsize=bs,
                linespacing=1.45, zorder=3)
    else:
        ax.text(cx, top+h/2, title, ha='center', va='center', color=INK, fontsize=ts,
                fontweight=('bold' if bold_title else 'normal'), linespacing=1.4, zorder=3)
    return (cx, top, w, h)

def diamond(cx, cy, w, h, text):
    pts = [(cx, cy-h/2), (cx+w/2, cy), (cx, cy+h/2), (cx-w/2, cy)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=AMBER_BG, edgecolor=AMBER, lw=1.8, zorder=2))
    ax.text(cx, cy, text, ha='center', va='center', color=INK, fontsize=11.0, linespacing=1.35, zorder=3)

def arrow(x1,y1,x2,y2, color=SLATE, lw=1.6, style='-|>', ls='-', rad=0.0, ms=12):
    a = FancyArrowPatch((x1,y1),(x2,y2), arrowstyle=style, mutation_scale=ms, linewidth=lw,
                        color=color, linestyle=ls, connectionstyle=f'arc3,rad={rad}',
                        shrinkA=0, shrinkB=0, zorder=1)
    ax.add_patch(a)

def label(x,y,t,color=SLATE,size=10.6,ha='center',va='center',weight='normal',bg=None):
    kw = dict(ha=ha,va=va,color=color,fontsize=size,fontweight=weight,zorder=6)
    if bg: kw['bbox']=dict(facecolor=bg,edgecolor='none',pad=2.0)
    ax.text(x,y,t,**kw)

# Header
ax.text(50, 2.8, 'solvePnP() 默认模式：行为级求解流程', ha='center', va='center', fontsize=23, fontweight='bold', color=INK)
ax.text(50, 7.1, 'OpenCV 5.0.0  ·  默认参数 useExtrinsicGuess=false，flags=SOLVEPNP_ITERATIVE  ·  不含代码、异常处理与数学推导',
        ha='center', va='center', fontsize=12.0, color=SLATE)
ax.plot([4, 96], [9.5, 9.5], color=GRID, lw=1.1)

# Main vertical chain
box(50, 12.0, 72, 8.0, '① 入口：调用 cv2.solvePnP，未给外参初值',
    '输入：N 对 3D–2D 点（本文 N=4）、相机内参、畸变系数', fc=LIGHT, ts=12.6, bs=11.0)
arrow(50, 20.3, 50, 24.0)
box(50, 24.0, 72, 9.4, '② 通用入口求出解列表；包装层只取第 0 个解',
    '默认调用走 SOLVEPNP_ITERATIVE；本路径最后只产生 1 个解', fc=LIGHT, ts=12.6, bs=11.0)
arrow(50, 33.7, 50, 37.2)
box(50, 37.2, 72, 8.2, '③ 用数据构造初值：去畸变 → 点云判共面 → 拟合',
    '像素点按 K 与畸变系数化为归一化像平面坐标', fc=LIGHT, ts=12.6, bs=11.0)
arrow(50, 45.7, 50, 49.0)

# decision
diamond(50, 55.4, 46, 13.0, '④ 3D 点是否近似共面？\n（中心化点云 SVD：$\\sigma_3/\\sigma_2<10^{-3}$）')
arrow(50, 62.2, 50, 66.0)
label(52.0, 64.0, '是', color=AMBER, weight='bold', size=12.0)
box(24.5, 66.0, 42, 6.2, '平面路径：建立点云局部平面坐标', fc=BLUE_BG, ec=BLUE, ts=11.8)
arrow(24.5, 72.5, 24.5, 75.0, color=BLUE)
box(24.5, 75.0, 42, 8.6, '用全部点最小二乘拟合单应 H', '默认 method=0：不用 RANSAC；4 点时只做 DLT，无后续 H 精化', fc=BLUE_BG, ec=BLUE, ts=11.8, bs=10.2)
arrow(24.5, 83.9, 24.5, 86.4, color=BLUE)
box(24.5, 86.4, 42, 16.0, '由 H 构造唯一的初始位姿',
    '前两列分别归一化并叉乘得旋转；\n按两列范数定尺度、取第三列为平移；\nSVD 投影到最近的旋转；换回原 3D 坐标系', fc=BLUE_BG, ec=BLUE, ts=11.8, bs=10.2)

arrow(50, 62.2, 75.5, 66.0, color=SLATE)
label(67.0, 63.5, '否', color=AMBER, weight='bold', size=12.0)
box(75.5, 66.0, 42, 6.2, '非平面路径：DLT 初值', fc=TEAL_BG, ec=TEAL, ts=11.8)
arrow(75.5, 72.5, 75.5, 75.0, color=TEAL)
box(75.5, 75.0, 42, 13.4, 'DLT 求投影矩阵 → 分离并投影出 R、t',
    '无外参初值时要求 N ≥ 6；\n此路同样只得到 1 个初值', fc=TEAL_BG, ec=TEAL, ts=11.8, bs=10.2)
label(75.5, 90.4, '（斜投影 / 非共面）', color=TEAL, size=10.2)

# merge arrows to LM
arrow(24.5, 102.7, 42.0, 110.0, color=BLUE)
arrow(75.5, 89.9, 58.0, 110.0, color=TEAL)
label(50, 108.3, '都是同一个初值', size=10.5, color=GREY, bg='white')

# LM
box(50, 110.0, 68, 14.5, '⑤ 从这一个初值做 Levenberg–Marquardt 位姿精化',
    '对全部点、带畸变的像素重投影误差做局部最小化\n6 个参数直接更新（无流形约束）；最多 20 次迭代；达到步长 / 相对代价 / 梯度阈值即停', fc='#eef7e9', ec=TEAL, ts=12.6, bs=10.8)
arrow(50, 124.8, 50, 128.2)
box(50, 128.2, 68, 12.2, '⑥ 只把这一组 (rvec, tvec) 放进解列表并返回',
    '不调用 IPPE  ·  不生成第二个候选  ·  不比较候选  ·  不输出/比较候选 RMS  ·  不返回歧义度', fc='#eef7e9', ec=TEAL, ts=12.6, bs=10.8)
arrow(50, 140.7, 50, 144.2)
box(50, 144.2, 68, 5.0, '返回值：这一组 R、t（solvePnP 只取第 0 个解）', fc='#eef7e9', ec=TEAL, ts=12.3)

# Side notes
box(50, 150.0, 68, 7.3, '仅当改用非默认开关 useExtrinsicGuess=true 时：',
    '跳过③–④的初值构造，直接把给定的 rvec、tvec 作为初值进入⑤（此时最少 3 点）', fc=PURPLE_BG, ec=PURPLE, ts=10.6, bs=9.9, bold_title=False)

# Contrast panel at right/ bottom (placed as separate region by shrinking? use y beyond 160)
box(50, 160.0, 86, 33.0, '', None, fc='#fbfcfe', ec=GRID, lw=1.2)
ax.text(9.0, 161.8, '对照：显式 IPPE 分支不是默认流程', fontsize=13.0, fontweight='bold', color=INK, ha='left', va='top')
ax.text(9.0, 165.2, '只有显式调用 solvePnPGeneric(..., flags=SOLVEPNP_IPPE_SQUARE) 才会得到两个候选；它使用另一条分支，且不进入上图的 LM。',
        fontsize=10.5, color=SLATE, ha='left', va='top')
ax.text(13.0, 169.5, '① 去畸变', fontsize=11.0, color=SLATE)
arrow(24.6, 170.0, 29.6, 170.0)
ax.text(31.0, 169.5, '② IPPE 解析求两个位姿', fontsize=11.0, color=SLATE)
arrow(56.2, 170.0, 61.2, 170.0)
ax.text(63.0, 169.5, '③ 按内部重投影 RMS 升序返回', fontsize=11.0, color=SLATE)
ax.text(13.0, 174.4, '④ 不做 LM 精化；第二候选一般不是 E 的局部极小  ·  solvePnP 即使传这个 flag，也仍只取第 0 个候选',
        fontsize=10.3, color=SLATE)
ax.text(9.0, 179.4, '因此：默认 solvePnP 从未进行“两个候选的 RMS 排序”这一步；“排序翻转”只能作为显式 IPPE 候选口径的统计量。',
        fontsize=10.8, color='#9b1c1c', fontweight='bold', ha='left', va='top')
ax.text(9.0, 184.0, '注：未画异常/退化分支；单应求解失败时源码用 R=I、t=0 作为初值继续 LM；非共面且无外参初值时 N<6 不进入 DLT（详见报告 §2）。',
        fontsize=9.4, color=GREY, ha='left', va='top')

fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.01)
fig.savefig(OUT / 'solvepnp_default_flow.png', dpi=200, facecolor='white')
fig.savefig(OUT / 'solvepnp_default_flow.svg', facecolor='white')
print('wrote', OUT / 'solvepnp_default_flow.png')