"""Source-rule probe for OpenCV 5.0.0 solvePnP SOLVEPNP_ITERATIVE planar init.

This is NOT the full numerical reproduction (task-3). It re-implements, directly from
calibration_base.cpp:1270-1337 + fundam.cpp:124-188, the planar initialisation:
  mean-centre -> scatter SVD -> findHomography (h33=1) -> column-normalised H
  -> Rodrigues projection -> compose
and compares the resulting initial pose with cv2.solvePnPGeneric(IPPE_SQUARE) candidates.

Run:  python research/flow/branch_probe.py
"""
import math
import numpy as np
import cv2

L = 0.025
K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
OBJ = np.array([[-L, L, 0.0], [L, L, 0.0], [L, -L, 0.0], [-L, -L, 0.0]])


def rx(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_angle(Ra, Rb):
    rv, _ = cv2.Rodrigues(Ra.T @ Rb)
    return math.degrees(np.linalg.norm(rv))


def decompose(H, R_transform, T):
    """calibration_base.cpp:1310-1337 exactly (H must have h33=1)."""
    h1 = H[:, 0].copy()
    h2 = H[:, 1].copy()
    h3 = H[:, 2].copy()
    n1 = np.sqrt((h1 ** 2).sum())
    n2 = np.sqrt((h2 ** 2).sum())
    t = h3 * (2.0 / (n1 + n2))
    h1 = h1 / n1
    h2 = h2 / n2
    h3 = np.cross(h1, h2)
    Mh = np.column_stack([h1, h2, h3])
    rv, _ = cv2.Rodrigues(Mh)
    Mh = cv2.Rodrigues(rv)[0]
    t = t + Mh @ T
    R = Mh @ R_transform
    rv, _ = cv2.Rodrigues(R)
    return R, t, rv.ravel()


def canonical(P):
    Mc = P.mean(axis=0)
    w, u, vt = cv2.SVDecomp((P - Mc).T @ (P - Mc))
    R_transform = vt.copy()
    if vt[0, 2] ** 2 + vt[1, 2] ** 2 < 1e-10:
        R_transform = np.eye(3)
    if np.linalg.det(R_transform) < 0:
        R_transform = -R_transform
    T = -R_transform @ Mc
    mxy = (P @ R_transform.T + T)[:, :2].astype(np.float64)
    return R_transform, T, mxy


def main():
    print("theta | ang(init,C1)  ang(init,C2) | |init_t-C1_t|  |init_t-C2_t| | alt-vs-init rot, |dt|")
    for th in (0, 10, 20, 25, 30, 40):
        R0, t0 = rx(th), np.array([0.0, 0.0, 0.4])
        q = OBJ @ R0.T + t0
        uv = (K @ q.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        mn = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, None).reshape(-1, 2)
        R_transform, T, mxy = canonical(OBJ)
        H = cv2.findHomography(mxy.reshape(-1, 1, 2), mn.reshape(-1, 1, 2))[0]
        R, t, rv = decompose(H, R_transform, T)
        _, rv_c, t_c, err_c = cv2.solvePnPGeneric(
            OBJ, uv.reshape(-1, 1, 2), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        Rc = [cv2.Rodrigues(r)[0] for r in rv_c]
        a1 = rot_angle(Rc[0], R)
        a2 = rot_angle(Rc[1], R)
        d1 = np.linalg.norm(t_c[0].ravel() - t)
        d2 = np.linalg.norm(t_c[1].ravel() - t)
        # same formula on -H = the other factorisation branch (negative centroid depth)
        Ralt, talt, _ = decompose(-H, R_transform, T)
        print(f"{th:5d} | {a1:10.4f} {a2:10.2f} | {d1:12.2e} {d2:12.3e} | "
              f"{rot_angle(Ralt, R):10.2f} {np.linalg.norm(talt - t):8.3f}")
        if th == 25:
            print("  theta=25 H33=", H[2, 2], " H=", np.array2string(H, precision=5).replace("\n", " "))
            print("  IPPE candidates pixel RMs =", np.asarray(err_c).ravel())
            print("  alt branch t =", talt, " C2 t =", t_c[1].ravel())


if __name__ == "__main__":
    main()
