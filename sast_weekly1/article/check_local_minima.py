#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_local_minima.py — 无噪重投影误差的局部极小、鞍结阈值与 4.3 新表

运行：python article/check_local_minima.py
依赖：numpy、scipy、opencv-python
"""
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.optimize import minimize_scalar

K = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1.0]])
F = 800.0
L = 0.025
P4 = np.array([[-L, L, 0], [L, L, 0], [L, -L, 0], [-L, -L, 0]], float)


def rx(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def proj_points(R, t, P=P4):
    q = (R @ P.T).T + t
    uv = (K @ q.T).T
    return uv[:, :2] / uv[:, 2:3], q[:, 2]


def obs(theta_deg, d):
    uv, _ = proj_points(rx(theta_deg), np.array([0.0, 0.0, d]))
    return uv


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def resid_Rt(R, t, uv):
    q = (R @ P4.T).T + t
    p = (K @ q.T).T
    p = p[:, :2] / p[:, 2:3]
    return (p - uv).ravel()


def rms_Rt(R, t, uv):
    return float(np.sqrt(np.mean(resid_Rt(R, t, uv) ** 2)))


def left_jac(R, t):
    """d(residual)/d(dw,dt), R <- exp([dw]x) R, t <- t+dt"""
    q = (R @ P4.T).T + t
    z = q[:, 2]
    J = np.zeros((8, 6))
    for i in range(4):
        fx = F
        A = np.array([[fx / z[i], 0, -fx * q[i, 0] / z[i] ** 2],
                      [0, fx / z[i], -fx * q[i, 1] / z[i] ** 2]])
        rp = R @ P4[i]
        J[2 * i:2 * i + 2, :3] = -A @ skew(rp)
        J[2 * i:2 * i + 2, 3:] = A
    return J


def newton_refine(R, t, uv, maxit=80):
    """Gauss-Newton with left perturbation, tiny Levenberg damping."""
    lam = 1e-12
    for it in range(maxit):
        r = resid_Rt(R, t, uv)
        J = left_jac(R, t)
        g = J.T @ r
        if np.linalg.norm(g) < 1e-13:
            break
        H = J.T @ J
        try:
            step = np.linalg.solve(H + lam * np.eye(6), -g)
        except np.linalg.LinAlgError:
            break
        if np.linalg.norm(step) > 0.5:
            step *= 0.5 / np.linalg.norm(step)
        dR, _ = cv2.Rodrigues(step[:3])
        R = dR @ R
        t = t + step[3:]
        if np.linalg.norm(step) < 1e-13:
            break
    return R, t


def ippe(theta_deg, d):
    uv = obs(theta_deg, d)
    ok, rvs, tvs, errs = cv2.solvePnPGeneric(P4, uv, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    out = []
    for rv, tv, e in zip(rvs, tvs, errs):
        R, _ = cv2.Rodrigues(rv.ravel())
        out.append((R, tv.ravel().copy(), float(np.ravel(e)[0])))
    return uv, out


def distinct(a, b, atol_deg=1e-3, ttol=1e-6):
    dR, _ = cv2.Rodrigues(a[0].T @ b[0])
    return np.degrees(np.linalg.norm(dR)) < atol_deg and np.linalg.norm(a[1] - b[1]) < ttol


def refine_from_ippe(theta_deg, d):
    uv, cands = ippe(theta_deg, d)
    outs = []
    for R, t, e in cands:
        R2, t2 = newton_refine(R, t, uv)
        item = (R2, t2, rms_Rt(R2, t2, uv))
        if not any(distinct(item, o) for o in outs):
            outs.append(item)
    return uv, cands, outs


print("=== A. 基线 d=0.4, theta=25：IPPE 候选 vs 局部极小 ===")
uv, cands, mins = refine_from_ippe(25.0, 0.4)
for i, (R, t, e) in enumerate(cands):
    r = resid_Rt(R, t, uv)
    J = left_jac(R, t)
    g = J.T @ r
    print(f"IPPE cand{i+1}: RMS={e:.8f}  |grad E|={2*np.linalg.norm(g):.4f}  t={np.round(t,6)}")
Rt0 = rx(25.0); tt0 = np.array([0, 0, 0.4])
print("truth RMS:", rms_Rt(Rt0, tt0, uv))
for i, (R, t, e) in enumerate(mins):
    ang = np.degrees(np.linalg.norm(cv2.Rodrigues(Rt0.T @ R)[0]))
    dt = np.linalg.norm(t - tt0)
    ev = np.linalg.eigvalsh(left_jac(R, t).T @ left_jac(R, t))
    print(f"min{i+1}: RMS={e:.8f}  rot_diff={ang:.4f} deg  |dt|={dt*1000:.4f} mm  "
          f"t={np.round(t,7)}  JtJ_min_eig={ev[0]:.4g}")
    print("      rvec(deg)=", np.round(np.degrees(cv2.Rodrigues(R)[0].ravel()), 5))

# 用 cv2 精化交叉核对
rv0 = cv2.Rodrigues(cands[1][0])[0].reshape(3, 1)
r2, t2 = cv2.solvePnPRefineLM(P4, uv, K, None, rv0.copy(), cands[1][1].reshape(3, 1).copy())
print("cv2.solvePnPRefineLM from cand2: RMS", rms_Rt(cv2.Rodrigues(r2)[0], t2.ravel(), uv),
      "rvec_deg", np.round(np.degrees(r2.ravel()), 4), "t", np.round(t2.ravel(), 6))

print()
print("=== B. 鞍结阈值（数值二分；5cm 基线）===")


def has_second(theta_deg, d):
    """多初值 + GN：是否存在与真解显著不同的另一个局部极小（RMS>1e-8）。"""
    uv = obs(theta_deg, d)
    ttrue = np.array([0.0, 0.0, d])
    starts = [(rx(theta_deg), ttrue), (rx(-theta_deg), ttrue),
              (rx(theta_deg + 10.0), ttrue), (rx(theta_deg - 10.0), ttrue),
              (rx(-theta_deg), ttrue * 1.1), (rx(-theta_deg), ttrue * 0.9)]
    try:
        _, cands = ippe(theta_deg, d)
        for R, t, e in cands:
            if np.all(np.isfinite(R)) and np.all(np.isfinite(t)):
                starts.append((R, t))
    except Exception:
        pass
    for R0, t0s in starts:
        R, t = newton_refine(R0.copy(), t0s.copy(), uv)
        e = rms_Rt(R, t, uv)
        if np.isfinite(e) and e > 1e-8:
            ang = np.degrees(np.linalg.norm(cv2.Rodrigues(rx(theta_deg).T @ R)[0]))
            if ang > 1e-2:
                return True
    return False


def bsearch(fn, lo, hi, it=30):
    assert not fn(lo), ("low is already True", lo)
    assert fn(hi), ("high is already False", hi)
    for _ in range(it):
        mid = (lo + hi) / 2
        if fn(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2

b20 = bsearch(lambda d: has_second(20.0, d), 0.2, 0.4)
b25 = bsearch(lambda d: has_second(25.0, d), 0.15, 0.3)
bt = bsearch(lambda th: has_second(th, 0.4), 5.0, 20.0)
print(f"theta=20 deg: d_c ~ {b20:.5f} m")
print(f"theta=25 deg: d_c ~ {b25:.5f} m")
print(f"d=0.4 m: theta_c ~ {bt:.4f} deg")

print()
print("=== C. theta=20 度的 4.3.2 新表 ===")
print("d | IPPE cand2 RMS | 第二极小? | G_min(RMS) | 坎(max over path) | 中点平移(mm)")


def path_barrier(theta_deg, d, R1, t1, R2, t2):
    """沿 log-map 旋转插值 R1->R2，每步重拟合 t（3 自由度），返回最大 RMS 与中点平移。"""
    wd = cv2.Rodrigues(R2 @ R1.T)[0].ravel()
    def fit_t(Rcur, tinit):
        # optimize 3-dim t with Gauss-Newton numeric
        tt = tinit.copy()
        for _ in range(60):
            def rr(x):
                return resid_Rt(Rcur, x, obs(theta_deg, d))
            x = least_squares(rr, tt, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15)
            return x.x
    ss = np.linspace(0, 1, 51)
    curve = []
    drag = []
    for s in ss:
        Rs = cv2.Rodrigues(s * wd)[0] @ R1
        tss = (1-s) * t1 + s * t2
        tt = fit_t(Rs, tss)
        curve.append(rms_Rt(Rs, tt, obs(theta_deg, d)))
        drag.append(np.linalg.norm(tt - t1) * 1000)
    curve = np.array(curve)
    return curve.max(), drag[25]


for d in [0.20, 0.25, 0.30, 0.40, 0.60, 0.80, 1.00, 1.20]:
    uv, cands, mins = refine_from_ippe(20.0, d)
    e2 = cands[1][2] if len(cands) > 1 else float('nan')
    has = has_second(20.0, d)
    m = [x for x in mins if x[2] > 1e-4]  # 非平凡第二极小
    if has and m:
        gm = m[-1][2]
        # 找 RMS 最小的非真值极小
        m2 = sorted(mins, key=lambda x: x[2])[-1]
        b, dm = path_barrier(20.0, d, rx(20.0), np.array([0,0,d]), m2[0], m2[1])
        print(f"{d:.2f} | {e2:.4f} | yes | {gm:.4f} | {b:.3f} | {dm:.2f}")
    else:
        print(f"{d:.2f} | {e2:.4f} | NO | — | — | —")

print()
print("=== D. 新 G_min 的 c 与 d* ===")
ds = np.array([0.40, 0.60, 0.80, 1.00, 1.20])
gms = []
for d in ds:
    uv, cands, mins = refine_from_ippe(20.0, d)
    gms.append(max(x[2] for x in mins))
gms = np.array(gms)
c = float(np.mean(gms * ds ** 2))
print("G_min*d^2:", np.round(gms * ds ** 2, 5), "mean c =", round(c, 5))
for sig in [0.2, 0.3, 0.4, 0.5]:
    print(f"sigma={sig}: d* = sqrt({c:.5f}/{sig}) = {np.sqrt(c/sig):.3f} m")

print()
print("=== E. 条件数与奇异值（左扰动 6 参数 Jacobian，真值处）===")
for th in [0, 5, 10, 20, 25, 40]:
    R, t = rx(th), np.array([0, 0, 0.4])
    uv = obs(th, 0.4)
    s = np.linalg.svd(left_jac(R, t), compute_uv=False)
    sc = np.linalg.svd(left_jac(R, t) * np.array([1, 1, 1, 0.4, 0.4, 0.4]), compute_uv=False)
    print(f"theta={th:>2}: cond(mixed)={s[0]/s[-1]:.1f}  cond(d-scaled t)={sc[0]/sc[-1]:.1f}  "
          f"s_min={s[-1]:.3f}  s_next={s[-2]:.3f}")
for d in [0.2, 0.4, 0.8, 1.2]:
    R, t = rx(25), np.array([0, 0, d])
    s = np.linalg.svd(left_jac(R, t), compute_uv=False)
    sc = np.linalg.svd(left_jac(R, t) * np.array([1, 1, 1, d, d, d]), compute_uv=False)
    print(f"theta=25,d={d}: cond(mixed)={s[0]/s[-1]:.1f}  cond(d-scaled)={sc[0]/sc[-1]:.1f}")

print()
print("=== F. 4.2.2 一阶代偿：符号与数值 ===")


def rms_comp(theta0, d, delta_deg, w):
    """theta=theta0-delta_deg 固定，只沿光轴平移 w，重投影 RMS 对真值 theta0,d 的 obs。"""
    R = rx(theta0 - delta_deg)
    t = np.array([0.0, 0.0, d + w])
    return rms_Rt(R, t, obs(theta0, d))


for theta0, d in [(25.0, 0.4), (20.0, 0.4)]:
    res = minimize_scalar(lambda w: rms_comp(theta0, d, 10.0, w), bounds=(-0.05, 0.05),
                          method='bounded', options={'xatol': 1e-14})
    wnum = res.x
    th = np.deg2rad(theta0)
    s0, c0 = np.sin(th), np.cos(th)
    wform = d * np.deg2rad(10.0) * s0 * c0 / (1 + c0 * c0)
    print(f"theta0={theta0}, d={d}: numeric w*={wnum:+.5f} m, formula={wform:+.5f} m, "
          f"RMSnum={res.fun:.4f}  (delta=10deg)")

print("done")