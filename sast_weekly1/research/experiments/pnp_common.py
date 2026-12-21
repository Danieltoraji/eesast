"""Shared utilities for independent numerical experiments on cv2.solvePnP 5.0.0.

Conventions follow article/6_articlev4.md (the article object):
  camera coords q = R p + t; R = Rx(theta); t = (0, 0, d)
  K = [[800, 0, 320], [0, 800, 240], [0, 0, 1]]
  square tag L = 0.025 m (side 0.05 m):
    p0 = [-L, +L, 0], p1 = [+L, +L, 0], p2 = [+L, -L, 0], p3 = [-L, -L, 0]
  RMS = sqrt(sum_i ||proj_i - obs_i||^2 / (2*n))  (same as OpenCV reprojectionError)

All angles are in degrees when a function name ends in _deg.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

L = 0.025
F = 800.0
CX = 320.0
CY = 240.0
K = np.array([[F, 0.0, CX], [0.0, F, CY], [0.0, 0.0, 1.0]], dtype=np.float64)
OBJ = np.array(
    [[-L, L, 0.0], [L, L, 0.0], [L, -L, 0.0], [-L, -L, 0.0]], dtype=np.float64
)


def Rx(theta_deg: float) -> np.ndarray:
    """Rotation about camera x axis: q = Rx p + t -> (x, y cos - z sin, y sin + z cos)."""
    a = math.radians(theta_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rvec_from_R(R: np.ndarray) -> np.ndarray:
    rv, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    return rv.reshape(3)


def R_from_rvec(rvec) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return R


def truth_pose(d: float, theta_deg: float):
    """Returns (R_true, t_true, rvec_true) for the article convention."""
    R = Rx(theta_deg)
    t = np.array([0.0, 0.0, d], dtype=np.float64)
    return R, t, rvec_from_R(R)


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Geodesic angle between two rotations in degrees."""
    tr = float(np.trace(Ra.T @ Rb))
    c = max(-1.0, min(1.0, (tr - 1.0) / 2.0))
    return math.degrees(math.acos(c))


def rotation_error_deg(rvec_a, rvec_b) -> float:
    return rotation_angle_deg(R_from_rvec(rvec_a), R_from_rvec(rvec_b))


def optical_center(rvec, tvec) -> np.ndarray:
    """Camera centre expressed in the tag/world frame: o = -R^T t."""
    R = R_from_rvec(rvec)
    return -(R.T @ np.asarray(tvec, dtype=np.float64).reshape(3))


def project(rvec, tvec, obj: np.ndarray = OBJ) -> np.ndarray:
    """cv2.projectPoints wrapper; returns (n,2) float64 pixels."""
    img, _ = cv2.projectPoints(
        np.asarray(obj, dtype=np.float64),
        np.asarray(rvec, dtype=np.float64).reshape(3, 1),
        np.asarray(tvec, dtype=np.float64).reshape(3, 1),
        K,
        None,
    )
    return img.reshape(-1, 2).astype(np.float64)


def project_manual(rvec, tvec, obj: np.ndarray = OBJ) -> np.ndarray:
    """Independent pinhole projection written with numpy only (no cv2.projectPoints)."""
    R = R_from_rvec(rvec)
    q = obj @ R.T + np.asarray(tvec, dtype=np.float64).reshape(1, 3)
    u = F * q[:, 0] / q[:, 2] + CX
    v = F * q[:, 1] / q[:, 2] + CY
    return np.stack([u, v], axis=1)


def rms_px(rvec, tvec, obs: np.ndarray) -> float:
    """RMS pixel error over all 2n scalars: sqrt(SSE/(2n)) = solvePnPGeneric reprojectionError."""
    d = project(rvec, tvec) - np.asarray(obs, dtype=np.float64).reshape(-1, 2)
    return float(np.sqrt(np.sum(d * d) / (2.0 * d.shape[0])))


def rms_from_proj(proj: np.ndarray, obs: np.ndarray) -> float:
    d = np.asarray(proj, dtype=np.float64).reshape(-1, 2) - np.asarray(obs, dtype=np.float64).reshape(-1, 2)
    return float(np.sqrt(np.sum(d * d) / (2.0 * d.shape[0])))


def ippe_square(obs: np.ndarray):
    """cv2.solvePnPGeneric(... SOLVEPNP_IPPE_SQUARE); returns the two sorted candidates."""
    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        OBJ,
        np.asarray(obs, dtype=np.float64).reshape(-1, 1, 2),
        K,
        None,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    rv = [np.asarray(r, dtype=np.float64).reshape(3) for r in rvecs]
    tv = [np.asarray(t, dtype=np.float64).reshape(3) for t in tvecs]
    er = np.asarray(errs, dtype=np.float64).reshape(-1)
    return rv, tv, er


def solvepnp_default(obs: np.ndarray):
    """cv2.solvePnP with no flags argument at all (defaults to SOLVEPNP_ITERATIVE)."""
    ok, rvec, tvec = cv2.solvePnP(
        OBJ, np.asarray(obs, dtype=np.float64).reshape(-1, 1, 2), K, None
    )
    return np.asarray(rvec, dtype=np.float64).reshape(3), np.asarray(tvec, dtype=np.float64).reshape(3)


def refine_lm(obs: np.ndarray, rvec, tvec, criteria=None):
    """cv2.solvePnPRefineLM from a given candidate (default criteria if None)."""
    r = np.asarray(rvec, dtype=np.float64).reshape(3, 1).copy()
    t = np.asarray(tvec, dtype=np.float64).reshape(3, 1).copy()
    if criteria is None:
        r2, t2 = cv2.solvePnPRefineLM(
            OBJ, np.asarray(obs, dtype=np.float64).reshape(-1, 1, 2), K, None, r, t
        )
    else:
        r2, t2 = cv2.solvePnPRefineLM(
            OBJ, np.asarray(obs, dtype=np.float64).reshape(-1, 1, 2), K, None, r, t, criteria
        )
    return np.asarray(r2, dtype=np.float64).reshape(3), np.asarray(t2, dtype=np.float64).reshape(3)


def solvepnp_from_guess(obs: np.ndarray, rvec, tvec):
    """SOLVEPNP_ITERATIVE with useExtrinsicGuess=True (uses the same 20-iter LM)."""
    r = np.asarray(rvec, dtype=np.float64).reshape(3, 1).copy()
    t = np.asarray(tvec, dtype=np.float64).reshape(3, 1).copy()
    ok, r2, t2 = cv2.solvePnP(
        OBJ,
        np.asarray(obs, dtype=np.float64).reshape(-1, 1, 2),
        K,
        None,
        r,
        t,
        True,
        cv2.SOLVEPNP_ITERATIVE,
    )
    return np.asarray(r2, dtype=np.float64).reshape(3), np.asarray(t2, dtype=np.float64).reshape(3)


def homography_init(obs: np.ndarray, obj: np.ndarray = OBJ):
    """Python replication of the initial value inside findExtrinsicCameraParams2.

    Follows research/opencv-5.0.0/modules/geometry/src/calibration_base.cpp
    lines 1270-1336 for a centred planar object (W[2]/W[1] < 1e-3, V[2]^2+V[5]^2 < 1e-10):
    mean-centre -> SVD -> (R_transform = I here) -> findHomography -> column-normalise
    -> t = h3 * 2/(||h1||+||h2||), h3 = h1 x h2 -> Rodrigues.
    """
    obj = np.asarray(obj, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64).reshape(-1, 2)
    mn = cv2.undistortPoints(obs.reshape(-1, 1, 2), K, None).reshape(-1, 2)
    Mc = obj.mean(axis=0)
    M = obj - Mc
    # SVD path in source: for this centred square W=[4L^2,4L^2,0], V^T=I -> R_transform=I.
    # (SVDecomp's 4th output is V^T; the source's V[2],V[5] are Vt[0,2],Vt[1,2].)
    _, W, Vt = np.linalg.svd(M.T @ M)
    assert W[2] / W[1] < 1e-3
    R_transform = np.eye(3) if (Vt[0, 2] ** 2 + Vt[1, 2] ** 2 < 1e-10) else Vt.copy()
    if np.linalg.det(R_transform) < 0:
        R_transform = -R_transform
    T_transform = -(R_transform @ Mc)
    Mxy = np.column_stack(
        [
            M @ R_transform[0] + T_transform[0],
            M @ R_transform[1] + T_transform[1],
        ]
    )
    H = cv2.findHomography(Mxy.astype(np.float64), mn.astype(np.float64))[0]
    H = np.asarray(H, dtype=np.float64)
    h1 = H[:, 0].copy()
    h2 = H[:, 1].copy()
    h3 = H[:, 2].copy()
    h1_norm = float(np.linalg.norm(h1))
    h2_norm = float(np.linalg.norm(h2))
    h1 = h1 / max(h1_norm, np.finfo(float).eps)
    h2 = h2 / max(h2_norm, np.finfo(float).eps)
    t_init = h3 * (2.0 / max(h1_norm + h2_norm, np.finfo(float).eps))
    h3 = np.cross(h1, h2)
    matH_rot = np.column_stack([h1, h2, h3])
    matR = matH_rot @ R_transform
    rvec_init = rvec_from_R(matR)
    t_init = t_init + matR @ T_transform
    return rvec_init, t_init


def sse(rvec, tvec, obs: np.ndarray) -> float:
    d = project(rvec, tvec) - np.asarray(obs, dtype=np.float64).reshape(-1, 2)
    return float(np.sum(d * d))


def gradient_left(rvec, tvec, obs: np.ndarray, h: float = 1e-6):
    """Finite-difference gradient of SSE w.r.t. LEFT perturbation (dw, dt).

    R -> exp([dw]_x) R (dw in radians), t -> t + dt.  Returns (grad_dw, grad_dt, norm).
    """
    rv = np.asarray(rvec, dtype=np.float64).reshape(3)
    tv = np.asarray(tvec, dtype=np.float64).reshape(3)
    R = R_from_rvec(rv)
    g = np.zeros(6)
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        dR = R_from_rvec(e)
        rp = rvec_from_R(dR @ R)
        rm = rvec_from_R(dR.T @ R)
        g[i] = (sse(rp, tv, obs) - sse(rm, tv, obs)) / (2 * h)
        g[3 + i] = (sse(rv, tv + e, obs) - sse(rv, tv - e, obs)) / (2 * h)
    return g[:3], g[3:], float(np.linalg.norm(g))


def gradient_param(rvec, tvec, obs: np.ndarray, h: float = 1e-6):
    """Finite-difference gradient of SSE w.r.t. rvec/tvec coordinates directly."""
    rv = np.asarray(rvec, dtype=np.float64).reshape(3)
    tv = np.asarray(tvec, dtype=np.float64).reshape(3)
    g = np.zeros(6)
    for i in range(6):
        e = np.zeros(6)
        e[i] = h
        if i < 3:
            gp = sse(rv + e[:3], tv, obs)
            gm = sse(rv - e[:3], tv, obs)
        else:
            gp = sse(rv, tv + e[3:], obs)
            gm = sse(rv, tv - e[3:], obs)
        g[i] = (gp - gm) / (2 * h)
    return g[:3], g[3:], float(np.linalg.norm(g))


def pose_metrics(rvec, tvec, d: float, theta_deg: float) -> dict:
    R_true, t_true, rvec_true = truth_pose(d, theta_deg)
    R = R_from_rvec(rvec)
    t = np.asarray(tvec, dtype=np.float64).reshape(3)
    o = -(R.T @ t)
    o_true = -(R_true.T @ t_true)
    return {
        "ang_err_deg": rotation_angle_deg(R, R_true),
        "t_err_mm": float(np.linalg.norm(t - t_true) * 1e3),
        "center_err_m": float(np.linalg.norm(o - o_true)),
        "t_norm_m": float(np.linalg.norm(t)),
    }


def pose_delta(rvec_a, tvec_a, rvec_b, tvec_b) -> dict:
    """Differences between two estimated poses (a vs b)."""
    Ra, Rb = R_from_rvec(rvec_a), R_from_rvec(rvec_b)
    ta = np.asarray(tvec_a, dtype=np.float64).reshape(3)
    tb = np.asarray(tvec_b, dtype=np.float64).reshape(3)
    oa = -(Ra.T @ ta)
    ob = -(Rb.T @ tb)
    return {
        "d_ang_deg": rotation_angle_deg(Ra, Rb),
        "d_t_mm": float(np.linalg.norm(ta - tb) * 1e3),
        "d_center_m": float(np.linalg.norm(oa - ob)),
    }


def rvec_deg(rvec) -> np.ndarray:
    return np.degrees(np.asarray(rvec, dtype=np.float64).reshape(3))

