# -*- coding: utf-8 -*-
"""
experiments_coupling.py —— 考察五件事（为文章与 02 号文档提供数据）

实验 A：IPPE 翻转分支的位置误差到底有多大？
        —— 检验"翻转解"能否解释"定位到场地之外"的大位移误差。
实验 B：把真实倾斜角人为改小 Δθ 后，允许平移自由补偿，重投影误差能压回多低？
        —— 严格版检验"远距离小角度下，旋转和平移近似等价"（连续简并/平坦谷）。
实验 C：蒙特卡洛：小姿态误差 + 大位置误差 同时出现的频率，以及姿态误差与
        深度误差的相关性。 —— 解释帧间跳变与"场地外"点位。
实验 D：两台已知相对位姿的相机同时观测，flip 解还能活吗？
        —— 验证"两张不同角度照片联合求解"这一级方案的有效性。
实验 E：误差地形剖面：沿"真解→翻转解"插值逐点重拟合平移
        —— 离散两坑与连续平坦谷合流（离散与连续是同一片地形的塌陷）。

运行:  python experiments_coupling.py
"""
import numpy as np
import cv2

from demo_ippe_ambiguity import (K, OBJECT_POINTS, make_pose, observe,
                                 solve_both, rot_diff_deg, tilt_from_vertical)


def reproj_residual(tvec, rvec, img_pts):
    p, _ = cv2.projectPoints(OBJECT_POINTS, rvec, np.asarray(tvec, float), K, None)
    return (p.reshape(-1, 2) - img_pts).ravel()


def fit_translation(rvec_fixed, img_pts, t_init, iters=60):
    """固定旋转，Gauss-Newton 只优化平移，返回最优平移与 RMS 重投影误差。"""
    t = np.asarray(t_init, float).copy()
    for _ in range(iters):
        r = reproj_residual(t, rvec_fixed, img_pts)
        J = np.zeros((8, 3))
        for k in range(3):
            dp = np.zeros(3); dp[k] = 1e-6
            J[:, k] = (reproj_residual(t + dp, rvec_fixed, img_pts) - r) / 1e-6
        dt, *_ = np.linalg.lstsq(J, -r, rcond=None)
        t = t + dt
        if np.linalg.norm(dt) < 1e-12:
            break
    rms = float(np.sqrt(np.mean(reproj_residual(t, rvec_fixed, img_pts) ** 2)))
    return t, rms


# ---------------------------------------------------------------- 实验 A
def exp_a():
    print("=== 实验 A：翻转解（解2）的位置误差有多大？====")
    print(f"{'距离':<8}{'倾斜':<8}{'解2位置误差中位数(cm)':<24}{'解2姿态误差中位数(°)':<22}")
    for dist in (1.0, 2.0, 4.0, 8.0):
        for tilt in (15, 30, 45):
            pos_errs, rot_errs = [], []
            for seed in range(60):
                rv, tv = make_pose(tilt, (0.0, 0.0, dist))
                sols = solve_both(observe(rv, tv, 0.3, seed))
                if len(sols) < 2:
                    continue
                pos_errs.append(np.linalg.norm(sols[1][1] - tv) * 100)
                rot_errs.append(rot_diff_deg(sols[1][0], rv))
            print(f"{dist:<8.0f}{tilt:<8}{np.median(pos_errs):<24.1f}{np.median(rot_errs):<22.1f}")
    print("（对照：真实解（解1）的位置误差通常在亚厘米级）\n")


# ---------------------------------------------------------------- 实验 B
def exp_b():
    print("=== 实验 B：改小倾斜 Δθ 后，平移能把重投影误差补偿到多低？（真实倾斜 20°）====")
    print(f"{'距离':<8}{'Δθ':<8}{'补偿后RMS(px)':<16}{'平移被牵动|Δt|(cm)':<20}")
    tilt0 = 20.0
    for dist in (1.0, 2.0, 4.0, 8.0):
        rv, tv = make_pose(tilt0, (0.0, 0.0, dist))
        img = observe(rv, tv, 0.0, seed=0)  # 无噪声：看到的是纯几何效应
        for dth in (5.0, 10.0):
            rv2 = np.array([np.radians(tilt0 - dth), 0.0, 0.0])
            t_fit, rms = fit_translation(rv2, img, tv)
            print(f"{dist:<8.0f}{dth:<8.0f}{rms:<16.3f}{np.linalg.norm(t_fit - tv) * 100:<20.1f}")
    print("（读法：距离越远，一个不小的旋转改动越能用一次平移'几乎无损'地补偿——平坦谷）\n")


# ---------------------------------------------------------------- 实验 C
def signed_pitch_err_deg(r_est, r_true):
    """带符号的俯仰误差：相对旋转矢量的 X 分量（度）。"""
    R_est, _ = cv2.Rodrigues(np.asarray(r_est, float).reshape(3))
    R_true, _ = cv2.Rodrigues(np.asarray(r_true, float).reshape(3))
    d, _ = cv2.Rodrigues(R_est @ R_true.T)
    return float(np.degrees(d[0, 0]))


def exp_c():
    print("=== 实验 C：蒙特卡洛（σ=0.5px，200 次）：姿态误差 vs 深度误差 ===")
    print(f"{'距离':<8}{'真实倾斜':<10}{'δθ标准差(°)':<14}{'δZ标准差(cm)':<16}"
          f"{'corr(δθ,δZ)':<14}{'|δt| P95(cm)':<16}{'姿态差<5°且位移>30cm 比例':<10}")
    for dist in (2.0, 8.0):
        for tilt in (10.0, 20.0):
            dts, dzs, disp = [], [], []
            for seed in range(200):
                rv, tv = make_pose(tilt, (0.0, 0.0, dist))
                sols = solve_both(observe(rv, tv, 0.5, seed))
                r_est, t_est = sols[0][0], sols[0][1]
                dts.append(signed_pitch_err_deg(r_est, rv))
                dzs.append((t_est[2] - tv[2]) * 100)
                disp.append(np.linalg.norm(t_est - tv) * 100)
            dts, dzs, disp = map(np.array, (dts, dzs, disp))
            corr = np.corrcoef(dts, dzs)[0, 1]
            both = np.mean((np.abs(dts) < 5) & (disp > 30)) * 100
            print(f"{dist:<8.0f}{tilt:<10.0f}{np.std(dts):<14.2f}{np.std(dzs):<16.1f}"
                  f"{corr:<14.2f}{np.percentile(disp, 95):<16.1f}{both:<10.1f}%")
    print("（读法：距离越远，姿态与深度的联合散布越大——清晰的负相关配对在 2 m 最明显（ corr≈-0.6 ），"
          "8 m 处被沿谷的整体扩散稀释（ corr≈0 ），表现为'姿态与深度一起大幅偏离真值'）\n")


# ---------------------------------------------------------------- 实验 D
def exp_d():
    print("=== 实验 D：双相机（相对位姿已知）联合观测能否杀死 flip 解？（倾斜 25°，2 m）====")
    tilt, dist = 25.0, 2.0
    rv, tv = make_pose(tilt, (0.0, 0.0, dist))
    R_A, _ = cv2.Rodrigues(rv)
    pts_A = observe(rv, tv, 0.0, seed=0)
    sols = solve_both(pts_A)

    for baseline, yaw in ((0.15, 10.0), (0.40, 25.0)):
        # 相机 B 在 A 系下的位姿：横移 baseline，向场景转 yaw
        rvec_B = np.array([0.0, np.radians(-yaw), 0.0])
        tvec_B = np.array([baseline, 0.0, 0.0])
        R_B, _ = cv2.Rodrigues(rvec_B)
        pts_B, _ = cv2.projectPoints(OBJECT_POINTS, R_B.T @ R_A,
                                     R_B.T @ (tv.reshape(3) - tvec_B), K, None)
        pts_B = pts_B.reshape(-1, 2)
        print(f"-- 基线 {baseline} m、相对转角 {yaw}° --")
        for i, (r, t, e1) in enumerate(sols, 1):
            r_B = R_B.T @ cv2.Rodrigues(np.asarray(r).reshape(3))[0]
            t_B = R_B.T @ (np.asarray(t).reshape(3) - tvec_B)
            p, _ = cv2.projectPoints(OBJECT_POINTS, r_B, t_B, K, None)
            e2 = float(np.sqrt(np.mean((p.reshape(-1, 2) - pts_B) ** 2)))
            print(f"   解{i}: 相机A重投影 {e1:6.3f} px | 相机B重投影 {e2:8.3f} px")
    print("（读法：真解在两台相机下都贴合；flip 解在第二视角下立刻暴露——基线越大暴露越彻底）")


# ---------------------------------------------------------------- 实验 E
def slerp_R(R1, R2, s):
    """两旋转间的球面插值：R(s) = exp(s·log(R1ᵀR2))·R1，s∈[0,1]。"""
    d, _ = cv2.Rodrigues(R1.T @ R2)
    return cv2.Rodrigues(d * s)[0] @ R1


def exp_e(tilt=20.0, n=41):
    """误差地形剖面：沿'真解→翻转解'的旋转插值路径逐点重拟合平移，
    画出重投影误差随距离的塌陷过程（离散两坑 → 坑间成谷 → 连片洼地）。"""
    print("=== 实验 E：误差地形剖面（真实倾斜 20°，无噪声）===")
    print(f"{'距离':<8}{'真解RMS(px)':<14}{'翻转解RMS(px)':<16}{'路径中点RMS(px)':<18}{'中点平移被牵动(cm)':<10}")
    out = {}
    for dist in (1.0, 2.0, 4.0, 8.0):
        rv, tv = make_pose(tilt, (0.0, 0.0, dist))
        img = observe(rv, tv, 0.0, seed=0)
        sols = solve_both(img)
        R1, _ = cv2.Rodrigues(np.asarray(sols[0][0], float).reshape(3))
        R2, _ = cv2.Rodrigues(np.asarray(sols[1][0], float).reshape(3))
        ss = np.linspace(0.0, 1.0, n)
        rmss, tmags = [], []
        for s in ss:
            rvec_s = cv2.Rodrigues(slerp_R(R1, R2, s))[0]
            t_fit, rms = fit_translation(rvec_s, img, tv)
            rmss.append(rms)
            tmags.append(np.linalg.norm(t_fit - tv) * 100)
        out[dist] = (ss, np.array(rmss))
        mid = n // 2
        print(f"{dist:<8.0f}{rmss[0]:<14.3f}{rmss[-1]:<16.3f}{rmss[mid]:<18.3f}{tmags[mid]:<10.1f}")
    print("（读法：距离越远，两坑越浅、坑间路径越平——离散 flip 与连续平坦谷是同一片地形塌陷的两个阶段）\n")
    return out


# ---------------------------------------------------------------- 实验 F
def exp_f(theta0=20.0):
    """一阶代偿理论（见 04-数学推导.tex 命题 3.10）vs 数值最优的对照。

    一阶公式（边长 2L、焦距 f、绕 X 轴倾角 θ0、深度 d、改平 δθ）：
        |w*|   ≈ d·δθ·sinθ0·cosθ0/(1+cos²θ0)          （沿深度方向的补偿平移）
        RMS*  ≈ f·L·δθ·sinθ0/(d·√(2(1+cos²θ0)))       （补偿后残余重投影误差）
    """
    f_, L = K[0, 0], 0.1
    c0, s0 = np.cos(np.radians(theta0)), np.sin(np.radians(theta0))
    print(f"=== 实验 F：一阶代偿公式 vs 数值最优（θ0={theta0}°）===")
    print(f"{'距离':<8}{'δθ':<8}{'|w*|一阶(cm)':<15}{'|w*|数值(cm)':<15}"
          f"{'RMS*一阶(px)':<15}{'RMS*数值(px)':<14}")
    for dist in (2.0, 4.0, 8.0):
        for dth_deg in (5.0, 10.0):
            a = np.radians(dth_deg)
            w_fo = dist * a * s0 * c0 / (1 + c0 ** 2)
            rms_fo = f_ * L * a * s0 / (dist * np.sqrt(2 * (1 + c0 ** 2)))
            rv, tv = make_pose(theta0, (0.0, 0.0, dist))
            img = observe(rv, tv, 0.0, seed=0)
            rv2 = np.array([np.radians(theta0 - dth_deg), 0.0, 0.0])
            t_fit, rms = fit_translation(rv2, img, tv)
            print(f"{dist:<8.0f}{dth_deg:<8.0f}{w_fo * 100:<15.1f}{abs(t_fit[2] - tv[2]) * 100:<15.1f}"
                  f"{rms_fo:<15.3f}{rms:<14.3f}")
    print("（读法：一阶公式偏高约 12–35%（泰勒截断所致），但 |w*|∝d 与 RMS*∝1/d 的规律\n"
          " 与数值几乎完全一致（见 RMS* 数值列的倍增关系））\n")


if __name__ == "__main__":
    exp_a()
    exp_b()
    exp_c()
    exp_d()
    exp_e()
    exp_f()
