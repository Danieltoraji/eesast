#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Draw the two §4.2.5 dual-solution figures for 6_articlev4.md.

Standard example: f=800 px, K has principal point (320, 240), square tag
L=0.025 m, centre depth d=0.40 m, tilted 25 deg about the camera x axis.
The two poses are the two IPPE candidates returned by OpenCV for the same
four pixel corners.  Candidate 1 (blue) is the one matching the generating
rotation Rx(+25 deg); candidate 2 (orange) is the other IPPE candidate.

Outputs:
  figures/ch4_dual_solution_camera.png  -- camera-frame side view (Fig. 4-1)
  figures/ch4_dual_camera_world.png    -- world-fixed view (Fig. 4-2)
"""
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
F = 800.0
K = np.array([[F, 0.0, 320.0], [0.0, F, 240.0], [0.0, 0.0, 1.0]])
L = 0.025
OBJ = np.array([[-L, L, 0.0], [L, L, 0.0], [L, -L, 0.0], [-L, -L, 0.0]])
D = 0.40
TILT = 25.0

BLUE = '#1f6fb2'
ORANGE = '#d97706'
INK = '#0f172a'
SLATE = '#475569'
RAY = '#9aa8b8'
GRID = '#dbe3ec'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'Noto Sans SC', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'mathtext.fontset': 'dejavusans',
    'font.size': 10.5,
    'axes.edgecolor': '#94a3b8',
    'axes.labelcolor': INK,
    'xtick.color': SLATE,
    'ytick.color': SLATE,
    'grid.color': GRID,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
    'svg.fonttype': 'none',
})


def dual_solutions():
    'Return observed pixels, candidate rotations and translations (no error use).'
    rvec = np.array([np.radians(TILT), 0.0, 0.0])
    tvec = np.array([0.0, 0.0, D])
    pts, _ = cv2.projectPoints(OBJ, rvec, tvec, K, None)
    pts = pts.reshape(-1, 2)
    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        OBJ, pts, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    assert ok and len(rvecs) == 2, (ok, len(rvecs))
    Rs = [cv2.Rodrigues(np.asarray(r).reshape(3, 1))[0] for r in rvecs]
    ts = [np.asarray(t).reshape(3) for t in tvecs]
    # Make the 'candidate 1' (blue) line the one matching the generating
    # rotation Rx(+TILT): its rvec is [+TILT, 0, 0].  This also makes the
    # labels robust if a different OpenCV build returns the list reversed.
    if np.degrees(Rs[0][2, 1]) < 0:
        Rs, ts = Rs[::-1], ts[::-1]
    return pts, Rs, ts


def corners_camera(R, t):
    return (R @ OBJ.T).T + t.reshape(1, 3)


def savefig(fig, stem):
    for ext in ('png', 'svg'):
        path = OUT / (stem + '.' + ext)
        fig.savefig(path, dpi=220)
        print('wrote', path)
    plt.close(fig)


def add_arrow(ax, start, end, color, lw=1.6, style='-|>', ms=11, zorder=5,
              linestyle='-'):
    ar = FancyArrowPatch(start, end, arrowstyle=style,
                         mutation_scale=ms, linewidth=lw, color=color,
                         linestyle=linestyle, shrinkA=0, shrinkB=0,
                         zorder=zorder, capstyle='round', joinstyle='round')
    ax.add_patch(ar)
    return ar


# ---------------------------------------------------------------------------
# Figure 4-1: camera frame, side view along x_c
# ---------------------------------------------------------------------------
def figure_camera_view(pts, Rs, ts):
    fig = plt.figure(figsize=(8.4, 3.65))
    ax = fig.add_axes([0.075, 0.140, 0.895, 0.675])
    ax.set_aspect('equal', adjustable='box')

    # The four observed corners collapse to two distinct (y, z) points when
    # projected along x_c.  These are exactly the rays that make the figure.
    yz_obs = corners_camera(Rs[0], ts[0])[:, [1, 2]]
    yz_obs = yz_obs[np.argsort(yz_obs[:, 1])]   # (v, u) = (y, z)
    top = yz_obs[0]
    bot = yz_obs[-1]
    ax.plot([0, top[1]], [0, top[0]], color=RAY, lw=1.05, zorder=1)
    ax.plot([0, bot[1]], [0, bot[0]], color=RAY, lw=1.05, zorder=1)

    # Add a faint fan between the two extreme rays to read as one view cone.
    xx = np.array([0.0, top[1], bot[1]])
    yy = np.array([0.0, top[0], bot[0]])
    ax.fill(xx, yy, color='#dbeafe', alpha=0.20, lw=0, zorder=0)

    # Candidate tag outlines (side view: a square becomes a line segment).
    styles = [('-', BLUE, 'o'), ('--', ORANGE, 's')]
    labels = [r'候选 1：$R_x(+25^\circ)$', r'候选 2：$R_x(-25^\circ)$']
    for i, ((ls, c, mk), lab) in enumerate(zip(styles, labels)):
        yz = corners_camera(Rs[i], ts[i])[:, [1, 2]]
        yz = np.unique(np.round(yz, 9), axis=0)
        yz = yz[np.argsort(yz[:, 1])]
        ax.plot(yz[:, 1], yz[:, 0], ls, color=c, lw=2.7, solid_capstyle='round',
                marker=mk, ms=4.8, mew=0, label=lab, zorder=4)

    # Camera centre and the positive z_c (depth) direction.
    ax.scatter([0], [0], s=34, color=INK, zorder=6)
    add_arrow(ax, (0, 0), (0.052, 0), SLATE, lw=1.25, ms=10, zorder=3)
    ax.text(0.055, 0.0, r'$z_c$', fontsize=12.5, color=SLATE, va='center', ha='left')
    ax.annotate('相机光心', xy=(0, 0), xytext=(-0.010, 0.030), fontsize=10.5,
                color=INK, ha='left', va='bottom',
                arrowprops=dict(arrowstyle='-', color='#64748b', lw=0.8,
                                shrinkA=0, shrinkB=3))

    # Depth dimension d = 0.40 m.
    ybar = -0.047
    ax.plot([0, 0], [-0.006, ybar - 0.004], color='#94a3b8', lw=0.8, ls=(0, (3, 3)),
            zorder=1)
    ax.plot([D, D], [-0.006, ybar - 0.004], color='#94a3b8', lw=0.8,
            ls=(0, (3, 3)), zorder=1)
    add_arrow(ax, (0, ybar), (D, ybar), '#64748b', lw=1.0, style='<->', ms=8,
              zorder=2)
    ax.text(D / 2, ybar + 0.004, r'$d=0.40\,\mathrm{m}$', ha='center', va='bottom',
            fontsize=10.5, color=SLATE)

    ax.legend(loc='upper right', bbox_to_anchor=(0.992, 0.990),
              frameon=True, framealpha=0.96, edgecolor='#cbd5e1', fancybox=True,
              fontsize=9.6, borderpad=0.55)
    ax.set_xlim(-0.018, 0.458)
    ax.set_ylim(-0.061, 0.083)
    ax.set_xlabel(r'相机系深度 $z_c$ (m)', labelpad=5)
    ax.set_ylabel(r'相机系 $y_c$ (m)', labelpad=2)
    ax.grid(True, lw=0.65, alpha=0.7)
    ax.tick_params(labelsize=9.5)

    fig.text(0.075, 0.953, '同一组像素角点，两个候选位姿', fontsize=16.5,
             fontweight='bold', color=INK, ha='left', va='top')
    fig.text(0.075, 0.887,
             r'相机系侧视（沿 $x_c$ 轴看，方形标签压成线段）· 文中算例 $d=0.40$ m，$\theta=25^\circ$，$L=0.025$ m',
             fontsize=10.4, color=SLATE, ha='left', va='top')
    savefig(fig, 'ch4_dual_solution_camera')


# ---------------------------------------------------------------------------
# Figure 4-2: world frame fixed, one tag, two candidate camera poses
# ---------------------------------------------------------------------------
def world_axes(R):
    'Camera axes x_c, y_c, z_c expressed in world coordinates (columns of R^T).'
    return R.T


def figure_world_view(pts, Rs, ts):
    centers = [-R.T @ t for R, t in zip(Rs, ts)]
    o1, o2 = centers
    # World points are (x, y, z).  The side view looks along x_w, so the
    # page coordinates are (z_w, y_w); x_w points into the page.
    def xy(p):
        return (p[2], p[1])

    fig = plt.figure(figsize=(7.5, 6.4))
    ax = fig.add_axes([0.10, 0.105, 0.87, 0.765])
    ax.set_aspect('equal', adjustable='box')

    # world axes, anchored at the tag centre (origin)
    add_arrow(ax, xy((0, 0, 0)), xy((0, 0, 0.082)), SLATE, lw=1.25, ms=11, zorder=3)
    add_arrow(ax, xy((0, 0, 0)), xy((0, 0.082, 0)), SLATE, lw=1.25, ms=11, zorder=3)
    ax.text(0.085, 0.0, r'$z_w$', fontsize=12.5, color=SLATE, va='center', ha='left')
    ax.text(0.0, 0.088, r'$y_w$', fontsize=12.5, color=SLATE, va='bottom', ha='center')
    ax.text(0.008, 0.006, r'$x_w$  $\otimes$', fontsize=11.2, color=SLATE,
            ha='left', va='bottom')

    # The one fixed tag: seen edge-on along x_w, it is a vertical segment.
    ax.plot([0, 0], [-L, L], color=INK, lw=5.4, solid_capstyle='butt', zorder=5)
    ax.annotate('标签固定', xy=(0, 0.024), xytext=(0.030, 0.058),
                fontsize=10.5, color=INK, ha='left', va='bottom',
                arrowprops=dict(arrowstyle='-|>', mutation_scale=8,
                                color='#64748b', lw=0.9, shrinkA=0, shrinkB=2))

    # Candidate camera poses: optical centre, camera axes, small body glyph.
    for i, (R, o, c) in enumerate(zip(Rs, centers, (BLUE, ORANGE))):
        A = world_axes(R)
        xc, yc, zc = A[:, 0], A[:, 1], A[:, 2]
        # A small body behind the optical centre, aligned with z_c / y_c.
        # local coords: (u along z_c, v along y_c).  u<0 is behind the centre.
        body = np.array([[0.0, -0.019], [0.0, 0.019], [-0.048, 0.023],
                         [-0.048, -0.023]])
        poly = np.array([xy(o + u * zc + v * yc) for u, v in body])
        ax.add_patch(Polygon(poly, closed=True, facecolor=c, alpha=0.13,
                             edgecolor=c, lw=1.3, zorder=2))

        # Optical axis arrow and camera y axis arrow.
        add_arrow(ax, xy(o), xy(o + 0.075 * zc), c, lw=1.9, ms=12, zorder=5)
        add_arrow(ax, xy(o), xy(o + 0.036 * yc), c, lw=1.5, ms=10, zorder=5)
        ax.scatter(*xy(o), s=40, color=c, edgecolor='white', linewidth=1.2,
                   zorder=7)

        # Direct labels: center and the two in-plane camera axes.
        # z labels sit just beyond the axis arrow; y labels beside their tips.
        ztip = xy(o + 0.075 * zc)
        ytip = xy(o + 0.036 * yc)
        if i == 0:
            ax.text(ztip[0] + 0.002, ztip[1] - 0.012, r'$z_{c,1}$', color=c,
                    fontsize=12.5, ha='left', va='top')
            ax.text(ytip[0] - 0.003, ytip[1] - 0.004, r'$y_{c,1}$', color=c,
                    fontsize=12.5, ha='right', va='top')
            ax.text(xy(o)[0] - 0.025, xy(o)[1] - 0.004, r'$o_1$', color=c,
                    fontsize=13.5, ha='right', va='center', fontweight='bold')
        else:
            ax.text(ztip[0] + 0.002, ztip[1] + 0.012, r'$z_{c,2}$', color=c,
                    fontsize=12.5, ha='left', va='bottom')
            ax.text(ytip[0] + 0.003, ytip[1] + 0.004, r'$y_{c,2}$', color=c,
                    fontsize=12.5, ha='left', va='bottom')
            ax.text(xy(o)[0] - 0.025, xy(o)[1] + 0.004, r'$o_2$', color=c,
                    fontsize=13.5, ha='right', va='center', fontweight='bold')

    # Separation of the two optical centres.  The dimension line is
    # placed in the empty area between the cameras and the tag.
    dsep = float(np.linalg.norm(o2 - o1))
    zsep = -0.250
    for oo in (o1, o2):
        ax.plot([oo[2], zsep], [oo[1], oo[1]], color='#94a3b8', lw=0.8,
                ls=(0, (2, 3)), zorder=1)
    add_arrow(ax, (zsep, o1[1]), (zsep, o2[1]), '#64748b', lw=1.05,
              style='<->', ms=8, zorder=3)
    ax.text(zsep + 0.008, 0.0, f'两光心相距\n{dsep:.3f} m', ha='left',
            va='center', fontsize=10.5, color=SLATE, linespacing=1.35)

    # The angle between the two candidate optical axes, from the rotations.
    ang = np.degrees(np.linalg.norm(cv2.Rodrigues(Rs[0].T @ Rs[1])[0]))
    ax.text(-0.125, 0.0, f'朝向差\n{ang:.0f}°', ha='center', va='center',
            fontsize=10.5, color=SLATE, linespacing=1.35)
    # Add small candidate colour key.
    h1 = Line2D([0], [0], color=BLUE, lw=2.8, label=r'候选 1（$R_1^{\top}$）')
    h2 = Line2D([0], [0], color=ORANGE, lw=2.8, label=r'候选 2（$R_2^{\top}$）')
    ax.legend(handles=[h1, h2], loc='lower right', frameon=True, framealpha=0.96,
              edgecolor='#cbd5e1', fontsize=9.6)

    ax.set_xlim(-0.445, 0.125)
    ax.set_ylim(-0.245, 0.260)
    ax.set_xlabel(r'世界系 $z_w$ (m)', labelpad=5)
    ax.set_ylabel(r'世界系 $y_w$ (m)', labelpad=2)
    ax.grid(True, lw=0.65, alpha=0.7)
    ax.tick_params(labelsize=9.5)

    fig.text(0.085, 0.953, '固定世界系：标签不动，相机有两个候选位姿', fontsize=16.5,
             fontweight='bold', color=INK, ha='left', va='top')
    sub_world = (
        r'世界系原点在标签中心 · 光心 $\mathbf{o}_i=-R_i^{\top}\mathbf{t}_i$，朝向 $R_i^{\top}$'
        f' · 光心距 {dsep:.3f} m · 朝向差 {ang:.0f}°'
    )
    fig.text(0.085, 0.905, sub_world, fontsize=10.0, color=SLATE,
             ha='left', va='top')
    savefig(fig, 'ch4_dual_camera_world')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    pts, Rs, ts = dual_solutions()
    figure_camera_view(pts, Rs, ts)
    figure_world_view(pts, Rs, ts)
    # console check of the numbers used in the labels
    o1, o2 = (-R.T @ t for R, t in zip(Rs, ts))
    print('optical centres:', o1, o2)
    print('separation/angle:', np.linalg.norm(o2 - o1),
          np.degrees(np.linalg.norm(cv2.Rodrigues(Rs[0].T @ Rs[1])[0])))