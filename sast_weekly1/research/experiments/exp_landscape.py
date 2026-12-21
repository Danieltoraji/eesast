#!/usr/bin/env python
"""Landscape diagnostics for the core geometry and d=1.2 m, theta=2 deg.

Run from the workspace root:  python research/experiments/exp_landscape.py
Outputs: landscape_noiseless.csv, landscape_noisy_d12t2.csv, fisher_core.csv,
         d12t2_tiltmag.txt
"""

from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pnp_common import (  # noqa: E402
    K, OBJ, truth_pose, project, rms_px, ippe_square, solvepnp_default,
    refine_lm, rotation_error_deg, rotation_angle_deg, R_from_rvec, rvec_deg,
)

OUTDIR = os.path.dirname(os.path.abspath(__file__))
SIGMA = 0.4
SEED_BASE = 20261221
CORE = [(0.4, 25.0), (1.2, 2.0), (1.2, 10.0), (1.2, 20.0)]
STRICT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 1000, 1e-14)


def seed_for(d, theta):
    return SEED_BASE + int(round(d * 1000.0)) + int(round(theta))


def strict_refine(obs, r, t):
    return refine_lm(obs, r, t, STRICT)


def multistart(obs, d, starts):
    """Refine from many tilt starts; cluster endpoints by rotation angle (<0.5 deg)."""
    ends = []
    for th0 in starts:
        r0 = np.array([math.radians(th0), 0.0, 0.0])
        t0 = np.array([0.0, 0.0, d])
        r1, t1 = strict_refine(obs, r0, t0)
        ends.append((r1, t1))
    ends = sorted(ends, key=lambda p: rms_px(p[0], p[1], obs))
    clusters = []
    for r1, t1 in ends:
        placed = False
        for c in clusters:
            if rotation_angle_deg(R_from_rvec(r1), R_from_rvec(c["r"])) < 0.5:
                c["n"] += 1
                placed = True
                break
        if not placed:
            clusters.append({"r": r1, "t": t1, "n": 1})
    return clusters


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})


def landscape_noiseless():
    starts = np.arange(-80.0, 80.01, 5.0)
    rows = []
    print("=" * 100)
    print("A. NOISELESS multistart (33 tilt starts, strict LM)")
    for d, th in CORE:
        R, t, rv_true = truth_pose(d, th)
        obs = project(rv_true, t)
        cl = multistart(obs, d, starts)
        print(f"  d={d} theta={th}: {len(cl)} cluster(s) from {len(starts)} starts")
        for c in cl:
            print(f"    n={c['n']:2d} ang={rotation_error_deg(c['r'], rv_true):8.4f} rms={rms_px(c['r'], c['t'], obs):.6f} rvec_deg={rvec_deg(c['r']).round(2).tolist()}")
            rows.append(dict(d=d, theta=th, n_starts=int(c["n"]), ang_err_deg=float(rotation_error_deg(c["r"], rv_true)),
                             rms_px=float(rms_px(c["r"], c["t"], obs)),
                             rvec_x_deg=float(np.degrees(c["r"][0])), rvec_y_deg=float(np.degrees(c["r"][1])),
                             rvec_z_deg=float(np.degrees(c["r"][2])), tx_m=float(c["t"][0]), ty_m=float(c["t"][1]), tz_m=float(c["t"][2])))
    write_csv(os.path.join(OUTDIR, "landscape_noiseless.csv"), rows)


def landscape_noisy():
    """d=1.2, theta=2: is the large default error a branch flip or a flat-valley drift?"""
    d, th = 1.2, 2.0
    seed = seed_for(d, th)
    rng = np.random.default_rng(seed)
    R, t, rv_true = truth_pose(d, th)
    obs0 = project(rv_true, t)
    wanted = [0, 1, 4, 56, 150, 167, 198, 982]
    starts = np.arange(-80.0, 80.01, 5.0)
    rows = []
    print("=" * 100)
    print("B. NOISY multistart at d=1.2 theta=2 (selected trials)")
    for k in range(1000):
        obs = obs0 + rng.normal(0.0, SIGMA, size=obs0.shape)
        if k not in wanted:
            continue
        rv, tv, e = ippe_square(obs)
        rd, td = solvepnp_default(obs)
        ma = refine_lm(obs, rv[0], tv[0]); mb = refine_lm(obs, rv[1], tv[1])
        cl = multistart(obs, d, starts)
        print(f"  k={k}: clusters={len(cl)}; e={e.round(4).tolist()}; aC1={rotation_error_deg(rv[0],rv_true):.2f} aC2={rotation_error_deg(rv[1],rv_true):.2f} aD={rotation_error_deg(rd,rv_true):.2f}; dMM={rotation_angle_deg(R_from_rvec(ma[0]),R_from_rvec(mb[0])):.2f}")
        for c in cl:
            print(f"    n={c['n']:2d} ang={rotation_error_deg(c['r'], rv_true):8.3f} rms={rms_px(c['r'], c['t'], obs):.5f} rvec_deg={rvec_deg(c['r']).round(2).tolist()}")
            rows.append(dict(d=d, theta=th, trial=k, n_starts=int(c["n"]),
                             ang_err_deg=float(rotation_error_deg(c["r"], rv_true)),
                             rms_px=float(rms_px(c["r"], c["t"], obs)),
                             rvec_x_deg=float(np.degrees(c["r"][0])), rvec_y_deg=float(np.degrees(c["r"][1])),
                             rvec_z_deg=float(np.degrees(c["r"][2])), tz_m=float(c["t"][2]),
                             aC1=float(rotation_error_deg(rv[0], rv_true)), aC2=float(rotation_error_deg(rv[1], rv_true)),
                             aD=float(rotation_error_deg(rd, rv_true)), dMM=float(rotation_angle_deg(R_from_rvec(ma[0]), R_from_rvec(mb[0])))))
    write_csv(os.path.join(OUTDIR, "landscape_noisy_d12t2.csv"), rows)


def fisher():
    rows = []
    print("=" * 100)
    print("C. Fisher / linearised noise prediction at truth (sigma=0.4 px)")
    for d, th in CORE:
        R, t, rv_true = truth_pose(d, th)
        obs = project(rv_true, t)
        img, jac = cv2.projectPoints(OBJ, rv_true.reshape(3, 1), t.reshape(3, 1), K, None)
        J = jac.reshape(-1, jac.shape[1])[:, :6]
        H = J.T @ J
        ev = np.linalg.eigvalsh(H)
        C = np.linalg.inv(H)
        sig_ang = math.degrees(math.sqrt(float(np.trace(C[:3, :3])) * SIGMA ** 2))
        sig_t_mm = math.sqrt(float(np.trace(C[3:, 3:])) * SIGMA ** 2) * 1000.0
        print(f"  d={d} theta={th}: eig={np.round(ev, 3).tolist()} cond={ev[-1]/ev[0]:.1f} sigma_R_lin={sig_ang:.2f} deg sigma_t_lin={sig_t_mm:.1f} mm")
        rows.append(dict(d=d, theta=th, eig_min=float(ev[0]), eig_max=float(ev[-1]), cond=float(ev[-1] / ev[0]),
                         sigma_R_lin_deg=float(sig_ang), sigma_t_lin_mm=float(sig_t_mm)))
    write_csv(os.path.join(OUTDIR, "fisher_core.csv"), rows)


def tiltmag():
    """How large is the estimated tilt magnitude under noise at d=1.2, theta=2?"""
    d, th = 1.2, 2.0
    rng = np.random.default_rng(seed_for(d, th))
    R, t, rv_true = truth_pose(d, th)
    obs0 = project(rv_true, t)
    I = np.eye(3)
    mag_c1 = []; mag_d = []; mag_m = []
    for k in range(1000):
        obs = obs0 + rng.normal(0.0, SIGMA, size=obs0.shape)
        rv, tv, e = ippe_square(obs)
        rd, td = solvepnp_default(obs)
        mag_c1.append(rotation_angle_deg(R_from_rvec(rv[0]), I))
        mag_d.append(rotation_angle_deg(R_from_rvec(rd), I))
    mag_c1 = np.array(mag_c1); mag_d = np.array(mag_d)
    out = []
    out.append(f"d=1.2 theta=2 sigma=0.4 N=1000; angle(R, I) in deg (tilt magnitude)");
    out.append(f"candidate C1: median {np.median(mag_c1):.2f}, p25 {np.quantile(mag_c1,0.25):.2f}, p75 {np.quantile(mag_c1,0.75):.2f}")
    out.append(f"default D   : median {np.median(mag_d):.2f}, p25 {np.quantile(mag_d,0.25):.2f}, p75 {np.quantile(mag_d,0.75):.2f}")
    print("=" * 100)
    print("D. Estimated tilt magnitude at d=1.2 theta=2 (true |theta|=2 deg)")
    print("\n".join("  " + s for s in out))
    with open(os.path.join(OUTDIR, "d12t2_tiltmag.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def main():
    landscape_noiseless()
    landscape_noisy()
    fisher()
    tiltmag()


if __name__ == "__main__":
    main()
