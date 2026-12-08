# -*- coding: utf-8 -*-
"""
make_figures.py —— 为文章生成四张示意图（依赖 demo_ippe_ambiguity / experiments_coupling）

  figures/fig1_dual_solution_3d.png   双解三维几何示意：两个位姿穿过同一组视线
  figures/fig2_ambiguity_vs_tilt.png  歧义度/两解姿态差 随真实倾斜角的变化 + 投影对比
  figures/fig3_coupling_valley.png    连续简并：平坦谷补偿曲线 + 姿态-深度误差散点
  figures/fig4_landscape_collapse.png 误差地形剖面：两坑随距离塌陷合流

运行:  python make_figures.py
"""
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from demo_ippe_ambiguity import (K, OBJECT_POINTS, make_pose, observe,
                                 solve_both, rot_diff_deg)
from experiments_coupling import fit_translation, signed_pitch_err_deg, exp_e

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

C_SOLID = "#1f6fb2"   # 解1
C_DASH = "#e07b28"    # 解2
C_TRUTH = "#2a9d5c"   # 真值


def corners_in_cam(rvec, tvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
    return (OBJECT_POINTS @ R.T) + np.asarray(tvec).reshape(1, 3)


def draw_square(ax, pts, color, label, ls="-", lw=2.0):
    loop = np.vstack([pts, pts[:1]])
    ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color=color, ls=ls, lw=lw, label=label)


# ---------------------------------------------------------------- 图 1：三维几何
def fig1():
    tilt, center = 25, (0.0, 0.0, 2.0)
    rvec_gt, tvec_gt = make_pose(tilt, center)
    img_pts = observe(rvec_gt, tvec_gt, noise_sigma=0.0, seed=0)  # 无噪声，几何最干净
    sols = solve_both(img_pts)
    err1, err2 = sols[0][2], sols[1][2]

    fig = plt.figure(figsize=(7.6, 6.2))
    ax = fig.add_subplot(projection="3d")

    # 四条视线：光心 -> 经观测角点的射线（延伸到标签稍远处）
    dirs = (np.linalg.inv(K) @ np.vstack([img_pts.T, np.ones(4)])).T
    dirs = dirs[:, :3] / dirs[:, 2:3]
    for d in dirs:
        ax.plot([0, d[0] * 2.4], [0, d[1] * 2.4], [0, d[2] * 2.4],
                color="#bbbbbb", lw=0.9, zorder=1)

    # 两个解的标签方块（近似同一组视线）
    draw_square(ax, corners_in_cam(sols[0][0], sols[0][1]), C_SOLID,
                f"解1（重投影误差 {err1:.2f}px）", lw=2.6)
    draw_square(ax, corners_in_cam(sols[1][0], sols[1][1]), C_DASH,
                f"解2（重投影误差 {err2:.2f}px）", lw=2.6)

    # 相机：小视锥 + 原点
    ax.scatter([0], [0], [0], color="black", s=45, zorder=5)
    fr = np.array([[-0.32, -0.24], [0.32, -0.24], [0.32, 0.24], [-0.32, 0.24]]) * 0.9
    fr3 = np.hstack([fr, np.full((4, 1), 0.5)])
    loop = np.vstack([fr3, fr3[:1]])
    ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color="black", lw=1.2)
    for c in fr3:
        ax.plot([0, c[0]], [0, c[1]], [0, c[2]], color="black", lw=0.8)

    # 视线轴（光心 -> 标签中心）：翻转近似绕这条轴发生
    ax.plot([0, tvec_gt[0]], [0, tvec_gt[1]], [0, tvec_gt[2]],
            color=C_TRUTH, lw=1.6, ls=":")
    ax.text(0, 0.06, 1.02, "视线轴（翻转轴）", color=C_TRUTH, fontsize=9)

    ax.set_xlabel("相机系 X (m)")
    ax.set_ylabel("相机系 Y (m)")
    ax.set_zlabel("Z / 深度 (m)")
    ax.invert_yaxis()
    ax.set_box_aspect((1, 1, 1.4))
    ax.view_init(elev=14, azim=-72)
    ax.set_title("同一组角点观测，两个都“对得上”的三维位姿\n"
                 "（AprilTag 边长 0.2 m，正对后倾斜 25°，无噪声观测）", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig("figures/fig1_dual_solution_3d.png", dpi=170)
    plt.close(fig)
    print(f"fig1 done (err1={err1:.3f}, err2={err2:.3f}, "
          f"两解姿态差={rot_diff_deg(sols[0][0], sols[1][0]):.1f}°)")


# ---------------------------------------------------------------- 图 2：定量规律
def fig2():
    # (a) 扫描曲线
    tilts = list(range(2, 62, 2))
    rows = []
    for t in tilts:
        ratios, seps = [], []
        for seed in range(60):
            rvec_gt, tvec_gt = make_pose(t, (0.0, 0.0, 2.0))
            s = solve_both(observe(rvec_gt, tvec_gt, 0.3, seed))
            if len(s) < 2 or s[1][2] <= 1e-12:
                continue
            ratios.append(s[0][2] / s[1][2])
            seps.append(rot_diff_deg(s[0][0], s[1][0]))
        rows.append((t, np.median(ratios), np.median(seps)))
    rows = np.array(rows)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))
    ax = axes[0]
    ax.fill_between(rows[:, 0], 0.2, rows[:, 1], where=rows[:, 1] > 0.2,
                    color="#e07b28", alpha=0.18)
    ax.plot(rows[:, 0], rows[:, 1], color=C_SOLID, lw=2.2, label="歧义度 err1/err2（左轴）")
    ax.axhline(0.2, color="gray", ls="--", lw=1.2)
    ax.text(40, 0.235, "PhotonVision 拒绝线 0.2", color="gray", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("标签真实倾斜角（°）")
    ax.set_ylabel("歧义度（越接近 1 越分不清）", color=C_SOLID)
    ax2 = ax.twinx()
    ax2.plot(rows[:, 0], rows[:, 2], color=C_DASH, lw=2.2, label="两解姿态差（右轴）")
    ax2.set_ylabel("两个解的姿态差（°）", color=C_DASH)
    ax.set_title("(a) 越正对越分不清，但两解差得越远", fontsize=11)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=9)

    # (b)(c) 两个解的投影对比：小倾斜 vs 大倾斜
    for ax, tilt, title in [
        (axes[1], 8, "(b) 倾斜 8°：两个解的投影几乎重合"),
        (axes[2], 30, "(c) 倾斜 30°：立刻分道扬镳"),
    ]:
        rvec_gt, tvec_gt = make_pose(tilt, (0.0, 0.0, 2.0))
        img_obs = observe(rvec_gt, tvec_gt, 0.0, seed=0)
        sols = solve_both(img_obs)

        def reproj(s):
            p, _ = cv2.projectPoints(OBJECT_POINTS, s[0], s[1], K, None)
            return p.reshape(-1, 2)

        for pts, color, ls, lbl in [
            (reproj(sols[0]), C_SOLID, "-", f"解1（{sols[0][2]:.2f}px）"),
            (reproj(sols[1]), C_DASH, "--", f"解2（{sols[1][2]:.2f}px）"),
        ]:
            loop = np.vstack([pts, pts[:1]])
            ax.plot(loop[:, 0], loop[:, 1], color=color, ls=ls, lw=2.4, label=lbl)
        ax.plot(img_obs[:, 0], img_obs[:, 1], "o", color=C_TRUTH, ms=7,
                label="观测到的角点")
        c = img_obs.mean(axis=0)
        all_pts = np.vstack([reproj(sols[0]), reproj(sols[1]), img_obs])
        span = 1.35 * np.abs(all_pts - c).max() + 12  # 自适应取景，防止裁掉边
        ax.set_xlim(c[0] - span, c[0] + span)
        ax.set_ylim(c[1] + span, c[1] - span)  # 图像坐标 y 向下
        ax.set_aspect("equal")
        ax.set_xlabel("u (px)")
        ax.set_ylabel("v (px)")
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9, loc="upper right" if tilt == 30 else "lower right")

    fig.suptitle("2 m 距离、边长 0.2 m、角点噪声 σ=0.3 px（每点 60 次噪声实验取中位数）", y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig("figures/fig2_ambiguity_vs_tilt.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("fig2 done")


# ---------------------------------------------------------------- 图 3：连续简并
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))

    # (a) 实验 B：把倾斜改小 Δθ 后平移能补偿到多低（真实倾斜 20°，无噪声）
    ax = axes[0]
    dths = np.arange(1.0, 16.0, 1.0)
    for dist, color in zip((1.0, 2.0, 4.0, 8.0), ("#9ecae1", "#4292c6", "#1f6fb2", "#0b3d66")):
        rms_list = []
        rv0, tv0 = make_pose(20.0, (0.0, 0.0, dist))
        img0 = observe(rv0, tv0, 0.0, seed=0)
        for dth in dths:
            rv2 = np.array([np.radians(20.0 - dth), 0.0, 0.0])
            _, rms = fit_translation(rv2, img0, tv0)
            rms_list.append(rms)
        ax.plot(dths, rms_list, color=color, lw=2.2, label=f"距离 {dist:.0f} m")
    ax.axhline(0.3, color="gray", ls="--", lw=1.1)
    ax.text(11.5, 0.36, "典型角点噪声量级 0.3 px", color="gray", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("人为改小的倾斜角 Δθ（°）")
    ax.set_ylabel("平移补偿后的重投影误差（px，log）")
    ax.set_title("(a) 距离越远，旋转改动越能用平移“几乎无损”补偿\n"
                 "（Δθ=10° 时被牵动的平移：1 m→2.2 cm，8 m→18.4 cm）", fontsize=10.5)
    ax.legend(fontsize=9)

    # (b) 实验 C：姿态误差-深度误差散点（σ=0.5px）
    ax = axes[1]
    rng = np.random.default_rng(42)
    for dist, color, name in ((2.0, "#8fc98f", "2 m"), (8.0, "#d1495b", "8 m")):
        dts, dzs = [], []
        for seed in range(200):
            rv, tv = make_pose(20.0, (0.0, 0.0, dist))
            s = solve_both(observe(rv, tv, 0.5, seed))[0]
            dts.append(signed_pitch_err_deg(s[0], rv))
            dzs.append((s[1][2] - tv[2]) * 100)
        ax.scatter(dts, dzs, s=14, alpha=0.55, color=color, label=f"{name}（δZ 标准差 "
                   f"{np.std(dzs):.0f} cm）")
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("姿态误差 δθ（°，带符号）")
    ax.set_ylabel("深度误差 δZ（cm）")
    ax.set_xlim(-40, 40)
    ax.set_title("(b) 8 m 处姿态与深度误差同时放大（2 m 处可见负相关配对）\n"
                 "（同一 0.5 px 噪声，2 m 与 8 m 的对比）", fontsize=10.5)
    ax.legend(fontsize=9)

    fig.suptitle("连续简并：真实倾斜 20°、边长 0.2 m、fx=800（（a）无噪声几何；（b）每点 200 次噪声实验）",
                 y=1.03, fontsize=10)
    fig.tight_layout()
    fig.savefig("figures/fig3_coupling_valley.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("fig3 done")


# ---------------------------------------------------------------- 图 4：地形塌陷
def fig4():
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    data = exp_e()
    shades = ("#9ecae1", "#4292c6", "#1f6fb2", "#0b3d66")
    for (dist, (ss, rmss)), color in zip(data.items(), shades):
        ax.plot(ss, rmss, color=color, lw=2.4, label=f"距离 {dist:.0f} m")
    ax.axhline(0.3, color="gray", ls="--", lw=1.2)
    ax.text(0.62, 0.36, "典型角点噪声量级 0.3 px", color="gray", fontsize=9.5)

    ax.annotate("两个分立的坑：翻转解坑底高（1 m 时 3.9 px），一测便知",
                xy=(1.0, 3.875), xytext=(0.42, 2.6),
                fontsize=9.5, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#666666"))
    ax.text(0.012, 0.045, "真解坑底", fontsize=9, color="#333333")
    ax.annotate("8 m：坑与障碍一起塌到噪声以下——\n坑变成了平原，噪声推着解走", xy=(0.5, 0.303),
                xytext=(0.08, 0.55), fontsize=9.5, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#666666"))

    ax.set_yscale("log")
    ax.set_ylim(0.02, 8)
    ax.set_xlabel("姿态沿「真解 → 翻转解」的插值位置（0 = 真解，1 = 翻转解；每点平移已重新最优拟合）")
    ax.set_ylabel("重投影误差 RMS（px，log）")
    ax.set_title("误差地形剖面：标签变远时，「两坑」与「坑间障碍」一起塌陷\n"
                 "（真实倾斜 20°、边长 0.2 m、无噪声；离散 flip 与连续平坦谷在此合流）", fontsize=11)
    ax.legend(fontsize=9.5, loc="upper left")
    fig.tight_layout()
    fig.savefig("figures/fig4_landscape_collapse.png", dpi=170)
    plt.close(fig)
    print("fig4 done")


if __name__ == "__main__":
    import os
    os.makedirs("figures", exist_ok=True)
    fig1()
    fig2()
    fig3()
    fig4()
