#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the chapter-4 cost-profile figure from check_local_minima.py data."""
import contextlib, io, runpy
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def profile(ns, theta_deg, d):
    uv, cands, mins = ns['refine_from_ippe'](theta_deg, d)
    R1 = ns['rx'](theta_deg)
    t1 = np.array([0.0, 0.0, d])
    R2, t2 = max(mins, key=lambda x: x[2])[:2]
    wd = cv2.Rodrigues(R2 @ R1.T)[0].ravel()
    ss = np.linspace(0.0, 1.0, 51)
    curve = []
    for s in ss:
        Rs = cv2.Rodrigues(s * wd)[0] @ R1
        init = (1 - s) * t1 + s * t2
        r = least_squares(lambda x: ns['resid_Rt'](Rs, x, uv), init, method='lm',
                          xtol=1e-15, ftol=1e-15, gtol=1e-15)
        curve.append(ns['rms_Rt'](Rs, r.x, uv))
    return ss, np.array(curve)


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        ns = runpy.run_path(str(HERE / 'check_local_minima.py'))
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    ax.axhspan(0.3, 0.5, color='0.72', alpha=0.45, label='典型角点噪声 0.3–0.5 px', zorder=0)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for color, d in zip(colors, [0.30, 0.60, 1.20]):
        ss, curve = profile(ns, 20.0, d)
        ax.plot(ss, curve, lw=2.2, color=color, label=f'd = {d:.2f} m（坎 {curve.max():.2f} px）')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 2.9)
    ax.set_xlabel('从真解谷底到第二极小的旋转插值（0 → 1）')
    ax.set_ylabel('重投影 RMS（px）')
    ax.set_title('θ = 20°，无噪声，5 cm 标签：代价剖面', fontsize=13)
    ax.text(0.02, 0.96, 'd_c ≈ 0.279 m：更近处没有第二极小', transform=ax.transAxes,
            va='top', fontsize=9.5, color='0.25')
    ax.grid(alpha=0.25)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=9.5)
    out = HERE / 'figures' / 'ch4_noise_landscape.png'
    fig.savefig(out, dpi=180)
    print(out)


if __name__ == '__main__':
    main()
