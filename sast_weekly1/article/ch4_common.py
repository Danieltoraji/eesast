#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chapter-4 geometry helpers shared by the numerical scripts.

The RMS convention is fixed here: sqrt(E / (2x)), i.e. one value per
pixel-coordinate residual.  Do not mix it with the older per-corner
sqrt(E / x) convention used by some early exploratory scripts.
"""
import cv2
import numpy as np

K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
F = 800.0
L = 0.025
P4 = np.array([[-L, L, 0.0], [L, L, 0.0], [L, -L, 0.0], [-L, -L, 0.0]])


def rx(theta_deg):
    a = np.deg2rad(theta_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def proj_points(R, t, P=P4):
    q = (R @ P.T).T + t
    uv = (K @ q.T).T
    return uv[:, :2] / uv[:, 2:3], q[:, 2]


def obs(theta_deg, d):
    uv, _ = proj_points(rx(theta_deg), np.array([0.0, 0.0, d]))
    return uv


def resid_Rt(R, t, uv):
    q = (R @ P4.T).T + t
    p = (K @ q.T).T
    p = p[:, :2] / p[:, 2:3]
    return (p - uv).ravel()


def rms_Rt(R, t, uv):
    return float(np.sqrt(np.mean(resid_Rt(R, t, uv) ** 2)))


def ippe(theta_deg, d):
    uv = obs(theta_deg, d)
    ok, rvs, tvs, errs = cv2.solvePnPGeneric(
        P4, uv, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    out = []
    for rv, tv, err in zip(rvs, tvs, errs):
        R, _ = cv2.Rodrigues(rv.ravel())
        out.append((R, tv.ravel().copy(), float(np.ravel(err)[0])))
    return uv, out
