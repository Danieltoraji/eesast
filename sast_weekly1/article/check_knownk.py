#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_knownk.py — 已知 K 的 PnP：点数、秩与反例（供 6_articlev4.md §2.2.3–§2.3 引用）

运行：python article/check_knownk.py
依赖：numpy、opencv-python（cv2）
"""
import itertools
import numpy as np
import cv2

np.set_printoptions(precision=4, suppress=True)

K = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1.0]])
L = 0.025
CORNERS = np.array([[-L, L, 0], [L, L, 0], [L, -L, 0], [-L, -L, 0]], float)


def rot_x(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


R0 = rot_x(25.0)
t0 = np.array([0.0, 0.0, 0.4])


def project(P, R=R0, t=t0):
    q = (R @ P.T).T + t
    uv = (K @ q.T).T
    return uv[:, :2] / uv[:, 2:3], q[:, 2]


def A_dlt(P, pix):
    rows = []
    for (X, Y, Z), (u, v) in zip(P, pix):
        rows.append([X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u])
        rows.append([0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v])
    return np.array(rows, float)


def AH_dlt(P, pix):
    rows = []
    for (X, Y, Z), (u, v) in zip(P, pix):
        rows.append([X, Y, 1, 0, 0, 0, -u * X, -u * Y, -u])
        rows.append([0, 0, 0, X, Y, 1, -v * X, -v * Y, -v])
    return np.array(rows, float)


def rank(A, rtol=1e-9):
    s = np.linalg.svd(A, compute_uv=False)
    return int(np.sum(s > rtol * s[0]))


def rms(rv, tv, P, pix):
    R, _ = cv2.Rodrigues(np.asarray(rv, float).reshape(3))
    q = (R @ P.T).T + np.asarray(tv, float).ravel()
    uv = (K @ q.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    e = (uv - pix).ravel()
    return float(np.sqrt(np.mean(e * e))), q[:, 2]


def pose_diff_deg(Ra, Rb):
    d, _ = cv2.Rodrigues(Rb @ Ra.T)
    return float(np.degrees(np.linalg.norm(d)))


def p3p_candidates(P, pix, idx, tol=1e-4):
    """对 idx 的三点解 P3P；保留全点重投影<tol 且全深度>0 的候选。"""
    P3 = P[list(idx)].astype(np.float64)
    img3 = pix[list(idx)].astype(np.float64)
    ret, rvecs, tvecs = cv2.solveP3P(P3, img3, K, None, flags=cv2.SOLVEPNP_P3P)
    out = []
    for rv, tv in zip(rvecs, tvecs):
        e, qz = rms(rv, tv, P, pix)
        if qz.min() > 0 and e < tol:
            R, _ = cv2.Rodrigues(rv)
            out.append((R, np.asarray(tv).ravel(), e))
    # 去重（角度 1e-3 deg, 平移 1e-6 m）
    uniq = []
    for R, tv, e in out:
        same = any(pose_diff_deg(R, Ru) < 1e-3 and np.linalg.norm(tv - tu) < 1e-6 for Ru, tu, _ in uniq)
        if not same:
            uniq.append((R, tv, e))
    return uniq


def all_p3p_solutions(P, pix, tol=1e-4):
    sols = []
    for idx in itertools.combinations(range(len(P)), 3):
        for R, tv, e in p3p_candidates(P, pix, idx, tol):
            same = any(pose_diff_deg(R, Ru) < 1e-3 and np.linalg.norm(tv - tu) < 1e-6 for Ru, tu, _ in sols)
            if not same:
                sols.append((R, tv, e))
    return sols


def jac_rank(P, rv=None, tv=None, eps=1e-7):
    if rv is None:
        rv, _ = cv2.Rodrigues(R0)
    if tv is None:
        tv = t0
    x0 = np.r_[np.asarray(rv).ravel(), np.asarray(tv).ravel()]

    def f(x):
        R, _ = cv2.Rodrigues(x[:3])
        q = (R @ P.T).T + x[3:]
        uv = (K @ q.T).T
        return (uv[:, :2] / uv[:, 2:3]).ravel()

    J = np.zeros((2 * len(P), 6))
    f0 = f(x0)
    for k in range(6):
        e = np.zeros(6)
        e[k] = eps
        J[:, k] = (f(x0 + e) - f0) / eps
    s = np.linalg.svd(J, compute_uv=False)
    return int(np.sum(s > 1e-6 * s[0])), s

print("=== 1. 已知 K 的 6 参数 Jacobian 秩（真值 R0,t0；前 n 个角点）===")
for n in range(1, 5):
    Pn = CORNERS[:n]
    pix, _ = project(Pn)
    rk, sv = jac_rank(Pn)
    print(f"n={n}: J(2n x 6) rank={rk} -> 局部解族维数 {6-rk}")

print()
print("=== 2. DLT (P) 与 H 的秩 ===")
pix4, _ = project(CORNERS)
A4 = A_dlt(CORNERS, pix4)
AH4 = AH_dlt(CORNERS, pix4)
print(f"4 共面: A {A4.shape} rank {rank(A4)} null {12-rank(A4)}; A_H {AH4.shape} rank {rank(AH4)} null {9-rank(AH4)}")

P8c = np.vstack([CORNERS, CORNERS + np.array([0.06, 0, 0])])
pix8c, _ = project(P8c)
A8c = A_dlt(P8c, pix8c)
AH8c = AH_dlt(P8c, pix8c)
print(f"8 共面（两个平移正方形）: A {A8c.shape} rank {rank(A8c)} null {12-rank(A8c)}; "
      f"A_H {AH8c.shape} rank {rank(AH8c)} null {9-rank(AH8c)}")

Ry90 = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
C2 = (Ry90 @ CORNERS.T).T + np.array([0.09, 0, 0.0])
P8n = np.vstack([CORNERS, C2])
pix8n, _ = project(P8n)
A8n = A_dlt(P8n, pix8n)
print(f"8 不共面（两个垂直 tag）: A {A8n.shape} rank {rank(A8n)} null {12-rank(A8n)}; "
      f"点齐次矩阵 rank {np.linalg.matrix_rank(np.column_stack([P8n, np.ones(8)]))}")

P6 = np.vstack([CORNERS, [[0, 0, 0.06], [0, 0, -0.06]]])
pix6, _ = project(P6)
print(f"6 非共面例: A {A_dlt(P6,pix6).shape} rank {rank(A_dlt(P6,pix6))} null {12-rank(A_dlt(P6,pix6))}")
P5 = np.vstack([CORNERS, [[0, 0, 0.06]]])
pix5, _ = project(P5)
print(f"5 非共面例: A {A_dlt(P5,pix5).shape} rank {rank(A_dlt(P5,pix5))} null {12-rank(A_dlt(P5,pix5))}")
P6c = np.vstack([CORNERS, [[2 * L, -L, 0], [2 * L, L, 0]]])
pix6c, _ = project(P6c)
print(f"6 全共面: A {A_dlt(P6c,pix6c).shape} rank {rank(A_dlt(P6c,pix6c))} null {12-rank(A_dlt(P6c,pix6c))}")

print()
print("=== 3. P3P 子集枚举（4 点）与随机 P3P ===")
sols = all_p3p_solutions(CORNERS, pix4)
print(f"基例 4 角点: 枚举去重后精确正深度解数={len(sols)}")
for idx in itertools.combinations(range(4), 3):
    P3 = CORNERS[list(idx)].astype(np.float64); img3 = pix4[list(idx)].astype(np.float64)
    ret, rvs0, tvs0 = cv2.solveP3P(P3, img3, K, None, flags=cv2.SOLVEPNP_P3P)
    c = p3p_candidates(CORNERS, pix4, idx)
    print("  subset", idx, "-> P3P 原始", len(rvs0), "组; 通过第4点:", len(c))

rng = np.random.default_rng(20261217)
cnt = {1: 0, 2: 0, 3: 0, 4: 0}
for i in range(200):
    P = np.column_stack([rng.uniform(-.07, .07, (4, 2)), np.zeros(4)])
    rv = rng.normal(size=3) * .4
    R, _ = cv2.Rodrigues(rv)
    t = np.array([0, 0, .7])
    pix, _ = project(P, R, t)
    cnt[min(len(all_p3p_solutions(P, pix)), 4)] += 1
print("随机 4 共面点 (200 组) 解数分布:", cnt)

cnt2 = {1: 0, 2: 0, 3: 0, 4: 0}
for i in range(200):
    P = rng.normal(size=(4, 3)) * .07 + np.array([0, 0, .6])
    rv = rng.normal(size=3) * .4
    R, _ = cv2.Rodrigues(rv)
    t = np.array([0, 0, .7])
    pix, _ = project(P, R, t)
    cnt2[min(len(all_p3p_solutions(P, pix)), 4)] += 1
print("随机 4 非共面点 (200 组) 解数分布:", cnt2)

p3count = {1: 0, 2: 0, 3: 0, 4: 0}
for i in range(300):
    P = rng.uniform(-.07, .07, (3, 3)) + np.array([0, 0, .6])
    rv = rng.normal(size=3) * .4
    R, _ = cv2.Rodrigues(rv)
    t = np.array([0, 0, .7])
    pix, _ = project(P, R, t)
    ret, rvs, tvs = cv2.solveP3P(P, pix, K, None, flags=cv2.SOLVEPNP_P3P)
    cnti = 0
    for rv2, tv2 in zip(rvs, tvs):
        e, qz = rms(rv2, tv2, P, pix)
        if qz.min() > 0 and e < 1e-4:
            cnti += 1
    p3count[min(cnti, 4)] += 1
print("随机 P3P (300 组) 原始返回去重前正深度解数:", p3count)

# 4 解可达：一个随机抽到的、四个解都正深度且 RMS<1e-7 的例子
Pw = np.array([
    [-0.0671551476806488, 0.013534078586947537, 0.5540327688743132],
    [0.029589829939769635, 0.05248690587649736, 0.5375239566851315],
    [-0.015957031656225223, 0.037363454044159486, 0.5461924898430174],
])
pixw = np.array([
    [405.12698823492957, 64.4064284761735],
    [447.7580114967969, 121.97057492743365],
    [426.81346910744605, 96.53207571415231],
])
ret, rvs, tvs = cv2.solveP3P(Pw, pixw, K, None, flags=cv2.SOLVEPNP_P3P)
okw = []
for rv2, tv2 in zip(rvs, tvs):
    e, qz = rms(rv2, tv2, Pw, pixw)
    if qz.min() > 0 and e < 1e-4:
        okw.append((rv2.ravel(), tv2.ravel(), e, qz.min()))
print(f"P3P 4 解可达例: solveP3P 返回 {len(rvs)} 组, 正深度且 RMS<1e-4: {len(okw)} 组")
for rv2, tv2, e, qmin in okw:
    print("   rvec_deg", np.round(np.degrees(rv2), 3), "t", np.round(tv2, 4), "rms", e, "qzmin", qmin)

print()
print("=== 4. H 的 μ=± 分支（4 共面角点）===")
U, s, Vt = np.linalg.svd(AH4)
H = Vt[-1].reshape(3, 3)
H = H / H[2, 2]
M = np.linalg.solve(K, H)
lam = np.linalg.norm(M[:, 0])
print("lambda =", lam)
for sign in (+1, -1):
    mu = sign * lam
    r1 = M[:, 0] / mu
    r2 = M[:, 1] / mu
    r3 = np.cross(r1, r2)
    t = M[:, 2] / mu
    R = np.column_stack([r1, r2, r3])
    q = (R @ CORNERS.T).T + t
    uv = (K @ q.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    e = np.sqrt(np.mean((uv - pix4) ** 2))
    print(f"sign={sign:+d}: detR={np.linalg.det(R):+.3f}, depths={np.round(q[:,2],4)}, "
          f"RMS={e:.3e}, t={np.round(t,4)}")

print()
print("=== 5. 反例 A：4 个非共面、无三点共线、2 个正深度精确解 ===")
PA = np.array([[1., 0, 0], [-.5, np.sqrt(3) / 2, 0], [-.5, -np.sqrt(3) / 2, 0], [2.7, 0, 1.7]])
RA1 = np.diag([1., -1, -1]); tA1 = np.array([0., 0, 5])
RA2 = np.array([[12 / 13, 0, -5 / 13], [0, -1, 0], [-5 / 13, 0, -12 / 13]])
tA2 = np.array([-1 / 26, 0, 125 / 26])
pixA, _ = project(PA, RA1, tA1)
print("pixels:", np.round(pixA, 4).tolist())
for name, R, t in [("R1,t1", RA1, tA1), ("R2,t2", RA2, tA2)]:
    q = (R @ PA.T).T + t
    uv = (K @ q.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    e = np.sqrt(np.mean((uv - pixA) ** 2))
    print(name, "depth", np.round(q[:, 2], 4), "RMS", f"{e:.2e}")
print("det[P2-P1,P3-P1,P4-P1] =", np.linalg.det(PA[1:] - PA[0]))
areas = []
for c in itertools.combinations(range(4), 3):
    pc = PA[list(c)]
    areas.append((0.5 * np.linalg.norm(np.cross(pc[1] - pc[0], pc[2] - pc[0])), c))
print("min triangle area =", min(areas)[0], "at", min(areas)[1])
solA = all_p3p_solutions(PA, pixA, tol=1e-3)
print("P3P 子集枚举（tol=1e-3）去重解数:", len(solA))

# 6 点扩展：反例 A 的等投影曲线上再取 D1,D2,D3（P1,P2,P3 仍保留）
D = np.array([[2.7, 0, 1.7], [44 / 25, 0, 19 / 50], [133 / 50, 0, 83 / 25]])
P6A = np.vstack([PA[:3], D])
pix6A, _ = project(P6A, RA1, tA1)
A6A = A_dlt(P6A, pix6A)
print("6 点扩展（P1,P2,P3+D1,D2,D3）: rank", rank(A6A), "null", 12 - rank(A6A),
      "点齐次矩阵 rank", np.linalg.matrix_rank(np.column_stack([P6A, np.ones(6)])))
areas6 = []
for cc in itertools.combinations(range(6), 3):
    pc = P6A[list(cc)]
    areas6.append(0.5 * np.linalg.norm(np.cross(pc[1] - pc[0], pc[2] - pc[0])))
print("  6点扩展 min triangle area =", min(areas6), "(>0 => no three collinear)")
print("  R1 RMS", np.sqrt(np.mean(((project(P6A, RA1, tA1)[0] - pix6A) ** 2))),
      "R2 RMS", np.sqrt(np.mean(((project(P6A, RA2, tA2)[0] - pix6A) ** 2))))

print()
print("=== 6. 反例 B：4 共面、其中 3 点共线，2 个正深度精确解 ===")
PB = np.array([[-L, 0, 0], [0, 0, 0], [L, 0, 0], [0, L, 0]])
pixB, _ = project(PB, R0, t0)
pixB2, _ = project(PB, rot_x(-31.3175), np.array([0., 0, .4]))
print("pixels:", np.round(pixB, 4).tolist())
print("max |pix(Rx(-31.3175))-pix| =", np.max(np.abs(pixB2 - pixB)))
for name, R, t in [("Rx(25)", R0, t0), ("Rx(-31.3175)", rot_x(-31.3175), np.array([0, 0, .4]))]:
    q = (R @ PB.T).T + t
    print(name, "depths", np.round(q[:, 2], 4))
print("A_H rank for B:", rank(AH_dlt(PB, pixB)), "null", 9 - rank(AH_dlt(PB, pixB)))
print("A_H rank for B, with row scale tolerant:", rank(AH_dlt(PB, pixB), 1e-8))

print()
print("=== 7. 全共线：Jacobian 秩与一维族 ===")
PC = np.array([[-.03, 0, 0], [-.01, 0, 0], [.01, 0, 0], [.03, 0, 0]])
pixC, _ = project(PC)
rk, sv = jac_rank(PC)
print("4 点全共线: J rank", rk, "null", 6 - rk, "smallest singular", sv[-1])
for phi in [10, 30, 45]:
    R2 = rot_x(phi) @ R0
    uv2 = project(PC, R2, t0)[0]
    print("  Rx(%d)Rx(25): max pixel diff %.2e" % (phi, np.max(np.abs(uv2 - pixC))))
print()

print("=== 8. 残差 Jacobian 奇异性（近共线不是多解）===")
for eps in [1e-2, 1e-3, 1e-4]:
    Pn = np.array([[x, eps * x * x, 0] for x in [-.03, -.01, .01, .03]])
    pixn, _ = project(Pn)
    rk, sv = jac_rank(Pn)
    print(f"eps={eps}: rank={rk}, cond={sv[0]/sv[-1]:.3g}")
print("done")