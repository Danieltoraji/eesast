# -*- coding: utf-8 -*-
"""
demo_ippe_ambiguity.py —— 亲眼看看平面位姿的“二义性”（two-fold ambiguity）

用一块虚拟的 AprilTag（边长 0.2 m 的正方形，只取 4 个角点）做实验：
  1. 把它摆到某个真实位姿，用针孔相机模型投影出 4 个像素角点；
  2. 给角点加上一点点检测噪声（模拟真实检测器）；
  3. 调用 cv2.solvePnPGeneric(flags=cv2.SOLVEPNP_IPPE_SQUARE) 解位姿——
     它会返回 *两个* 解和各自的重投影误差；
  4. 对比两个解：你会发现近正对拍摄时两个解重投影误差几乎一样高，
     但它们是两个不同的三维位姿——这就是“平面二义性”。

依赖:  pip install numpy opencv-python
运行:  python demo_ippe_ambiguity.py
"""
import numpy as np
import cv2

# ---------------------------------------------------------------- 相机与标签
# 虚构一台 640x480 的针孔相机，fx = fy = 800（无畸变）
K = np.array([[800.0,   0.0, 320.0],
              [  0.0, 800.0, 240.0],
              [  0.0,   0.0,   1.0]])

# SOLVEPNP_IPPE_SQUARE 对 4 个角点的顺序有硬性约定（OpenCV 文档原文）：
#   point0: [-s/2, +s/2, 0]   point1: [+s/2, +s/2, 0]
#   point2: [+s/2, -s/2, 0]   point3: [-s/2, -s/2, 0]
TAG_SIZE = 0.2  # 米
OBJECT_POINTS = np.array([
    [-TAG_SIZE / 2,  TAG_SIZE / 2, 0.0],
    [ TAG_SIZE / 2,  TAG_SIZE / 2, 0.0],
    [ TAG_SIZE / 2, -TAG_SIZE / 2, 0.0],
    [-TAG_SIZE / 2, -TAG_SIZE / 2, 0.0],
], dtype=np.float64)


def make_pose(tilt_deg, center):
    """构造真实位姿：标签绕相机 X 轴倾斜 tilt_deg，中心平移到 center（米）。

    OpenCV 相机坐标系：原点在光心，+Z 指向镜头前方，+X 向右，+Y 向下。
    单轴倾斜的旋转向量就是 [tilt, 0, 0]（轴 × 角度）。
    """
    rvec_gt = np.array([np.radians(tilt_deg), 0.0, 0.0])
    tvec_gt = np.asarray(center, dtype=np.float64)
    return rvec_gt, tvec_gt


def observe(rvec_gt, tvec_gt, noise_sigma=0.3, seed=0):
    """真实投影 + 角点噪声，模拟检测器输出的一组 2D 角点。"""
    img_pts, _ = cv2.projectPoints(OBJECT_POINTS, rvec_gt, tvec_gt, K, None)
    img_pts = img_pts.reshape(-1, 2)
    rng = np.random.default_rng(seed)
    return img_pts + rng.normal(0.0, noise_sigma, img_pts.shape)


def rot_diff_deg(rvec_a, rvec_b):
    """两个旋转之间的夹角（度）。"""
    Ra, _ = cv2.Rodrigues(np.asarray(rvec_a).reshape(3))
    Rb, _ = cv2.Rodrigues(np.asarray(rvec_b).reshape(3))
    d, _ = cv2.Rodrigues(Rb @ Ra.T)
    return float(np.degrees(np.linalg.norm(d)))


def solve_both(image_pts):
    """IPPE_SQUARE 求解：返回按重投影误差从小到大排序的 2 组 (rvec, tvec, err)。"""
    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        OBJECT_POINTS, image_pts.astype(np.float64), K, None,
        flags=cv2.SOLVEPNP_IPPE_SQUARE)
    rvecs = [np.ravel(r) for r in rvecs]
    tvecs = [np.ravel(t) for t in tvecs]
    errs = [float(np.ravel(e)[0]) for e in errs]
    return list(zip(rvecs, tvecs, errs))


def tilt_from_vertical(rvec):
    """标签法线与光轴（+Z）的夹角，即“倾斜角”（度）。"""
    R, _ = cv2.Rodrigues(np.asarray(rvec).reshape(3))
    normal = R @ np.array([0.0, 0.0, 1.0])  # 标签平面法线在相机系下的方向
    return float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))


# ---------------------------------------------------------------- 单次实验
def run_case(name, tilt_deg, center, noise_sigma=0.3, seed=7, verbose=True):
    rvec_gt, tvec_gt = make_pose(tilt_deg, center)
    img_pts = observe(rvec_gt, tvec_gt, noise_sigma, seed)
    sols = solve_both(img_pts)

    if verbose:
        print(f"\n=== {name}: 真实倾斜 {tilt_deg}°, 中心 {center} m, 角点噪声 σ={noise_sigma}px ===")
        print(f"{'解':<4}{'重投影误差(px)':<16}{'倾斜角(°)':<12}{'位置(m)':<26}{'与真值姿态差(°)':<16}")
        for i, (r, t, e) in enumerate(sols, 1):
            r_err = rot_diff_deg(r, rvec_gt)
            t_err = np.linalg.norm(t - tvec_gt) * 100  # cm
            print(f"{i:<4}{e:<16.4f}{tilt_from_vertical(r):<12.2f}"
                  f"{np.round(t, 3)!s:<26}{r_err:<.2f} (位置差 {t_err:.1f} cm)")
        amb = sols[0][2] / sols[1][2]  # PhotonVision 口径：小误差 / 大误差 ∈ [0,1]
        print(f"歧义度 ambiguity = err1/err2 = {amb:.3f}  "
              f"（越接近 1 越分不清真假；PhotonVision 建议 >0.2 直接拒绝这帧检测）")
    return sols


# ---------------------------------------------------------------- 角度扫描
def scan_tilt(tilts, dist=2.0, noise_sigma=0.3, n_seeds=40):
    """对不同真实倾斜角扫描：统计歧义度、两解姿态差。

    注意 dist 的影响：距离越远（标签在图像里越小），同样噪声下歧义度整体抬高。
    """
    rows = []
    for tilt in tilts:
        ratios, seps = [], []
        for seed in range(n_seeds):
            rvec_gt, tvec_gt = make_pose(tilt, (0.0, 0.0, dist))
            sols = solve_both(observe(rvec_gt, tvec_gt, noise_sigma, seed))
            if len(sols) < 2 or sols[1][2] <= 1e-12:
                continue
            ratios.append(sols[0][2] / sols[1][2])
            seps.append(rot_diff_deg(sols[0][0], sols[1][0]))
        rows.append((tilt, float(np.median(ratios)), float(np.median(seps))))
    return rows


if __name__ == "__main__":
    print(__doc__)
    # 实验一：3 米外、只倾斜 10°——两个解的重投影误差难分高下（歧义度 0.57），
    #         翻转解的姿态偏差恰约 2×10°；换一帧噪声，排序就可能反过来
    run_case("远距 + 近正对", tilt_deg=10, center=(0.0, 0.0, 3.0),
             noise_sigma=0.4, seed=7)
    # 实验二：1 米内、明显斜视 45°——真解完胜，歧义自动消失
    run_case("近距 + 斜视", tilt_deg=45, center=(0.25, 0.15, 0.9),
             noise_sigma=0.5, seed=7)

    print("\n=== 倾斜角扫描（2 m 距离，每个角度 40 次噪声实验取中位数）===")
    print(f"{'真实倾斜(°)':<12}{'歧义度':<12}{'两解姿态差(°)':<14}")
    for tilt, ratio, sep in scan_tilt(range(2, 62, 6)):
        print(f"{tilt:<12}{ratio:<12.3f}{sep:<14.1f}")
