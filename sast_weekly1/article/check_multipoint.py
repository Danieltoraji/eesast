# -*- coding: utf-8 -*-
"""多点（非共面/共面）DLT 的数值验算，供《2_article.md》第三章引用。
运行：python check_multipoint.py
"""
import numpy as np
from scipy.linalg import rq

L = 0.025
K = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1.0]])


def rot_x(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


R_true = rot_x(25.0)
t_true = np.array([0.0, 0.0, 0.4])

corners = np.array([[-L, L, 0], [L, L, 0], [L, -L, 0], [-L, -L, 0]])
extra = np.array([[0.0, 0.0, 0.06], [0.0, 0.0, -0.06]])  # 离开标签平面
pts6 = np.vstack([corners, extra])


def project(P3):
    q = (R_true @ P3.T).T + t_true
    u = 800.0 * q[:, 0] / q[:, 2] + 320.0
    v = 800.0 * q[:, 1] / q[:, 2] + 240.0
    return np.column_stack([u, v])


def dlt(P3, pix):
    rows = []
    for (X, Y, Z), (u, v) in zip(P3, pix):
        rows.append([X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u])
        rows.append([0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v])
    return np.array(rows)


def report(name, P3):
    pix = project(P3)
    A = dlt(P3, pix)
    U, S, Vt = np.linalg.svd(A)
    rank = int(np.sum(S > 1e-9 * S[0]))
    print(f"--- {name}: 点数={len(P3)}, A 规模={A.shape}, rank={rank}, "
          f"零空间维数={12 - rank}, 奇异值尾部={np.round(S[-4:], 6)}")
    return A, S, Vt, pix


print("=== 情形一：6 个非共面点 ===")
A6, S6, V6, pix6 = report("非共面 6 点", pts6)
P = V6[-1].reshape(3, 4)
P = P / P[2, 3]
print("恢复的 P（已除以 P[2,3]）:\n", np.round(P, 6))
M = P[:, :3]
Kq, Rq = rq(M)
D = np.diag(np.sign(np.diag(Kq)))
Kq = Kq @ D
Rq = D @ Rq
if np.linalg.det(Rq) < 0:
    Rq = -Rq
    Kq = -Kq
    # 保持 K 的对角为正
    D2 = np.diag([-1, -1, 1])
    Kq = Kq @ D2
    Rq = D2 @ Rq
alpha = Kq[2, 2]
P = P / alpha
Kq = Kq / alpha
tq = np.linalg.solve(Kq, P[:, 3])
print("归一化后的 P:\n", np.round(P, 6))
print("K 估计:\n", np.round(Kq, 6))
print("R 估计:\n", np.round(Rq, 6))
print("t 估计:", np.round(tq, 6), " 真值:", t_true)
print("R 误差(deg):", np.round(np.rad2deg(np.arccos(np.clip((np.trace(Rq.T @ R_true) - 1) / 2, -1, 1))), 6))

print("\n=== 情形二：4 个共面点（标签四角） ===")
A4, S4, V4, pix4 = report("共面 4 点", corners)
print("奇异值:", np.round(S4[-6:], 8))

print("\n=== 情形三：6 个共面点 ===")
pts6c = np.vstack([corners, np.array([[2 * L, -L, 0], [2 * L, L, 0]])])
A6c, S6c, V6c, pix6c = report("共面 6 点", pts6c)
print("奇异值:", np.round(S6c[-6:], 8))

print("\n=== 情形四：5 个非共面点 ===")
A5, S5, V5, pix5 = report("非共面 5 点", np.vstack([corners, extra[:1]]))
print("奇异值:", np.round(S5[-5:], 8))

print("\n=== 单应矩阵 H（4 个共面角点，2D DLT） ===")


def dlt_h(P2, pix):
    rows = []
    for (X, Y), (u, v) in zip(P2, pix):
        rows.append([X, Y, 1, 0, 0, 0, -u * X, -u * Y, -u])
        rows.append([0, 0, 0, X, Y, 1, -v * X, -v * Y, -v])
    return np.array(rows)


AH = dlt_h(corners[:, :2], pix4)
U, S, Vt = np.linalg.svd(AH)
H = Vt[-1].reshape(3, 3)
H = H / H[2, 2]
print("H =\n", np.round(H, 6), "\nrank(A_H) =", int(np.sum(S > 1e-9 * S[0])))
Mh = np.linalg.solve(K, H)
lam = np.linalg.norm(Mh[:, 0])
R_h = np.column_stack([Mh[:, 0] / lam, Mh[:, 1] / lam])
R_h = np.column_stack([R_h, np.cross(R_h[:, 0], R_h[:, 1])])
t_h = Mh[:, 2] / lam
print("lambda =", round(lam, 6))
print("R from H =\n", np.round(R_h, 6), "\nt from H =", np.round(t_h, 6))
print("四角像素:", np.round(pix4, 2))

import cv2

print("\n=== 情形五：P3P（3 个非共面点）解的数量 ===")
P3 = np.array([[0.0, 0.02, 0.0], [0.03, 0.0, 0.0], [0.0, 0.0, 0.05]])
pix3 = project(P3)
ret, rvecs, tvecs = cv2.solveP3P(P3.astype(np.float64), pix3.astype(np.float64), K, None,
                                 flags=cv2.SOLVEPNP_P3P)
print("P3P 返回解数:", len(rvecs), " retval=", ret)
for i, (rv, tv) in enumerate(zip(rvecs, tvecs)):
    Rc = cv2.Rodrigues(rv)[0]
    q = (Rc @ P3.T).T + tv.ravel()
    uv = np.column_stack([800 * q[:, 0] / q[:, 2] + 320, 800 * q[:, 1] / q[:, 2] + 240])
    err = np.sqrt(np.mean(np.sum((uv - pix3) ** 2, axis=1)))
    print(f"  解{i+1}: 重投影RMS={err:.3e}px  深度={np.round(q[:,2],3)}  t={np.round(tv.ravel(),4)}")

print("\n=== 情形六：IPPE（标签四角，无噪声）解的数量与误差 ===")
ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
    corners.astype(np.float64), pix4.astype(np.float64), K, None,
    flags=cv2.SOLVEPNP_IPPE_SQUARE)
print("IPPE 返回解数:", len(rvecs))
for i, (rv, tv, er) in enumerate(zip(rvecs, tvecs, errs)):
    ang = np.rad2deg(np.linalg.norm(rv))
    print(f"  解{i+1}: err={float(np.ravel(er)[0]):.3e}px  |rvec|={ang:.3f}deg  t={np.round(tv.ravel(), 4)}")
