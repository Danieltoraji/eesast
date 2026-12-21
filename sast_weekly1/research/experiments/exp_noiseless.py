"""Noiseless case d=0.4 m, theta=25 deg: default solvePnP vs IPPE candidates vs LM minima.

Run from the workspace root:  python research/experiments/exp_noiseless.py
Outputs: research/experiments/noiseless_case.csv, research/experiments/noiseless_case.txt
"""

from __future__ import annotations

import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pnp_common import (  # noqa: E402
    K, OBJ, F, CX, CY, L,
    Rx, truth_pose, rvec_from_R, R_from_rvec, rotation_angle_deg,
    optical_center, project, project_manual, rms_px, ippe_square,
    solvepnp_default, refine_lm, solvepnp_from_guess, homography_init,
    gradient_left, gradient_param, pose_metrics, pose_delta, rvec_deg,
)

OUTDIR = os.path.dirname(os.path.abspath(__file__))
D = 0.4
THETA = 25.0


def fmt(x, nd=6):
    return f"{x:.{nd}f}"


def main():
    out = []
    def emit(s=""):
        print(s)
        out.append(s)

    emit("=== Noiseless case: d=0.4 m, theta=25 deg, L=0.025 m, f=800, cx=320, cy=240 ===")
    emit(f"cv2 {cv2.__version__}, numpy {np.__version__}")
    R_true, t_true, rvec_true = truth_pose(D, THETA)
    emit(f"truth rvec deg = {np.round(rvec_deg(rvec_true), 6).tolist()}, t = {np.round(t_true, 9).tolist()}")
    obs_cv, _ = cv2.projectPoints(OBJ, rvec_true.reshape(3, 1), t_true.reshape(3, 1), K, None)
    obs_cv = obs_cv.reshape(-1, 2)
    obs_np = project_manual(rvec_true, t_true)
    emit(f"pixels (cv2.projectPoints):\n{np.array2string(obs_cv, precision=6)}")
    emit(f"max |cv2.projectPoints - manual numpy| = {np.abs(obs_cv - obs_np).max():.3e} px")
    emit(f"noise-free truth RMS = {rms_px(rvec_true, t_true, obs_cv):.3e} px")
    emit("")

    # ---- IPPE candidates ---------------------------------------------------
    rv, tv, errs = ippe_square(obs_cv)
    emit("IPPE_SQUARE returned %d candidates" % len(rv))
    recomputed = [rms_px(rv[i], tv[i], obs_cv) for i in range(len(rv))]
    emit(f"errs returned      = {errs}")
    emit(f"recomputed RMS     = {recomputed}")
    emit(f"max |errs - RMS|   = {np.max(np.abs(errs - np.array(recomputed))):.3e} px")
    emit(f"sorted ascending?  {bool(np.all(np.diff(errs) >= 0))}")
    emit(f"err ratio (small/large) = {errs[0] / errs[1]:.6f}")

    names = ["C1 (smaller err)", "C2 (larger err)"]
    emit("")
    emit("--- IPPE candidates ---")
    for i in range(2):
        m = pose_metrics(rv[i], tv[i], D, THETA)
        dd = pose_delta(rv[i], tv[i], rvec_true, t_true)
        g_l = gradient_left(rv[i], tv[i], obs_cv)[2]
        g_p = gradient_param(rv[i], tv[i], obs_cv)[2]
        emit(f"{names[i]}: rvec_deg={np.round(rvec_deg(rv[i]), 5).tolist()} t={np.round(tv[i], 6).tolist()}")
        emit(f"   RMS={recomputed[i]:.6f} ang_err={m['ang_err_deg']:.5f} deg  t_err={m['t_err_mm']:.4f} mm  center_err={m['center_err_m']:.5f} m")
        emit(f"   |grad_left(SSE)| = {g_l:.4f}   |grad_param(SSE)| = {g_p:.4f}")
        emit(f"   center = {np.round(optical_center(rv[i], tv[i]), 6).tolist()}")
    for i in range(1):
        dd = pose_delta(rv[i], tv[i], rv[i + 1], tv[i + 1])
        emit(f"C1 vs C2: d_ang={dd['d_ang_deg']:.5f} deg, d_t={dd['d_t_mm']:.4f} mm, d_center={dd['d_center_m']:.5f} m")

    # ---- LM refinement from each candidate --------------------------------
    crit_strict = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-12)
    emit("")
    emit("--- LM refinements from candidates ---")
    mins = {}
    for i in range(2):
        r_def, t_def = refine_lm(obs_cv, rv[i], tv[i])
        r_str, t_str = refine_lm(obs_cv, rv[i], tv[i], crit_strict)
        mins[i] = (r_def, t_def)
        m = pose_metrics(r_def, t_def, D, THETA)
        g_l = gradient_left(r_def, t_def, obs_cv)[2]
        g_p = gradient_param(r_def, t_def, obs_cv)[2]
        emit(f"M{i+1} = refineLM(C{i+1}) [default 20 iters]: rvec_deg={np.round(rvec_deg(r_def), 5).tolist()} t={np.round(t_def, 6).tolist()}")
        emit(f"   RMS={rms_px(r_def, t_def, obs_cv):.6f} ang_err={m['ang_err_deg']:.5f} deg t_err={m['t_err_mm']:.4f} mm center_err={m['center_err_m']:.5f} m")
        emit(f"   |grad_left|={g_l:.4f} |grad_param|={g_p:.4f}")
        dm = np.linalg.norm(r_def - r_str) * 1e3
        dt = np.linalg.norm(t_def - t_str) * 1e6
        emit(f"   strict(200 iter) vs default: |d_rvec|={dm:.3e} mrad, |d_t|={dt:.3e} um; RMS_strict={rms_px(r_str, t_str, obs_cv):.9f}")
    dmm = pose_delta(mins[0][0], mins[0][1], mins[1][0], mins[1][1])
    emit(f"M1 vs M2: d_ang={dmm['d_ang_deg']:.5f} deg, d_t={dmm['d_t_mm']:.4f} mm, d_center={dmm['d_center_m']:.5f} m")
    dm1 = pose_delta(mins[0][0], mins[0][1], rvec_true, t_true)
    dm2 = pose_delta(mins[1][0], mins[1][1], rvec_true, t_true)
    emit(f"M1 vs truth: d_ang={dm1['d_ang_deg']:.6f} deg, d_t={dm1['d_t_mm']:.5f} mm, d_center={dm1['d_center_m']:.3e} m")
    emit(f"M2 vs truth: d_ang={dm2['d_ang_deg']:.5f} deg, d_t={dm2['d_t_mm']:.4f} mm, d_center={dm2['d_center_m']:.5f} m")

    # ---- default solvePnP --------------------------------------------------
    emit("")
    emit("--- default cv2.solvePnP (no flags) ---")
    rd, td = solvepnp_default(obs_cv)
    rmsd = rms_px(rd, td, obs_cv)
    m = pose_metrics(rd, td, D, THETA)
    emit(f"rvec_deg={np.round(rvec_deg(rd), 6).tolist()} t={np.round(td, 9).tolist()}")
    emit(f"RMS={rmsd:.9f} ang_err={m['ang_err_deg']:.6f} deg t_err={m['t_err_mm']:.5f} mm center_err={m['center_err_m']:.3e} m")
    gl, gp = gradient_left(rd, td, obs_cv), gradient_param(rd, td, obs_cv)
    emit(f"|grad_left|= {gl[2]:.4e} |grad_param|= {gp[2]:.4e}")
    for label, rr, tt in [("C1", rv[0], tv[0]), ("C2", rv[1], tv[1]), ("M1", *mins[0]), ("M2", *mins[1])]:
        dd = pose_delta(rd, td, rr, tt)
        emit(f"default vs {label}: d_ang={dd['d_ang_deg']:.6f} deg, d_t={dd['d_t_mm']:.5f} mm, d_center={dd['d_center_m']:.6f} m")
    # explicit flags=SOLVEPNP_ITERATIVE equals default?
    ok, ri, ti = cv2.solvePnP(OBJ, obs_cv.reshape(-1, 1, 2), K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    emit(f"explicit flags=SOLVEPNP_ITERATIVE == default: {np.array_equal(ri.reshape(3), rd) and np.array_equal(ti.reshape(3), td)}")
    emit(f"cv2.SOLVEPNP_ITERATIVE == {int(cv2.SOLVEPNP_ITERATIVE)}")
    rd2, td2 = refine_lm(obs_cv, rd, td)
    emit(f"refineLM(default) moves: |drvec|={np.linalg.norm(rd2-rd)*1e3:.3e} mrad, |dt|={np.linalg.norm(td2-td)*1e6:.3e} um; RMS={rms_px(rd2,td2,obs_cv):.9f}")

    # ---- replicate the homography initial value ---------------------------
    emit("")
    emit("--- replicated findExtrinsicCameraParams2 initial value (homography route) ---")
    ri0, ti0 = homography_init(obs_cv)
    mi0 = pose_metrics(ri0, ti0, D, THETA)
    emit(f"init rvec_deg={np.round(rvec_deg(ri0), 6).tolist()} t={np.round(ti0, 9).tolist()}")
    emit(f"init ang_err={mi0['ang_err_deg']:.6e} deg t_err={mi0['t_err_mm']:.6e} mm center_err={mi0['center_err_m']:.6e} m")
    emit(f"init RMS={rms_px(ri0, ti0, obs_cv):.6e} |grad_left|={gradient_left(ri0, ti0, obs_cv)[2]:.4f}")
    for label, rr, tt in [("C1", rv[0], tv[0]), ("C2", rv[1], tv[1]), ("truth", rvec_true, t_true)]:
        dd = pose_delta(ri0, ti0, rr, tt)
        emit(f"init vs {label}: d_ang={dd['d_ang_deg']:.6f} deg, d_t={dd['d_t_mm']:.5f} mm, d_center={dd['d_center_m']:.6f} m")
    rg, tg = solvepnp_from_guess(obs_cv, ri0, ti0)
    emit(f"solvePnP(useExtrinsicGuess=True, replicated init) == default: {np.allclose(rg, rd, atol=1e-12) and np.allclose(tg, td, atol=1e-12)}")
    emit(f"   |drvec|={np.linalg.norm(rg-rd):.3e}, |dt|={np.linalg.norm(tg-td):.3e}")
    # LM from each candidate via solvePnP(useExtrinsicGuess=True): does it equal refineLM?
    for i in range(2):
        rgi, tgi = solvepnp_from_guess(obs_cv, rv[i], tv[i])
        emit(f"solvePnP(guess=C{i+1}) vs M{i+1}: d_ang={rotation_angle_deg(R_from_rvec(rgi), R_from_rvec(mins[i][0])):.6f} deg, |dt|={np.linalg.norm(tgi-mins[i][1])*1e6:.3e} um")
    emit(f"solvePnP(guess=C1) vs default: d_ang={rotation_angle_deg(R_from_rvec(rg), R_from_rvec(mins[0][0])):.6f} deg")

    # ---- CSV ---------------------------------------------------------------
    rows = []
    def add(name, r, t):
        mm = pose_metrics(r, t, D, THETA)
        dd_d = pose_delta(r, t, rd, td)
        rows.append(dict(name=name, rvec_x_deg=np.degrees(r[0]), rvec_y_deg=np.degrees(r[1]), rvec_z_deg=np.degrees(r[2]),
                         tx_m=t[0], ty_m=t[1], tz_m=t[2], rms_px=rms_px(r, t, obs_cv),
                         ang_err_deg=mm['ang_err_deg'], t_err_mm=mm['t_err_mm'], center_err_m=mm['center_err_m'],
                         grad_left_norm=gradient_left(r, t, obs_cv)[2],
                         grad_param_norm=gradient_param(r, t, obs_cv)[2],
                         d_ang_to_default_deg=dd_d['d_ang_deg'], d_center_to_default_m=dd_d['d_center_m']))
    add("truth", rvec_true, t_true)
    add("C1", rv[0], tv[0])
    add("C2", rv[1], tv[1])
    add("M1_refineLM_C1", *mins[0])
    add("M2_refineLM_C2", *mins[1])
    add("default_solvePnP", rd, td)
    add("homography_init_replica", ri0, ti0)
    csv_path = os.path.join(OUTDIR, "noiseless_case.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.12g}" if isinstance(v, float) else v) for k, v in row.items()})
    emit(f"\nwrote {csv_path}")
    with open(os.path.join(OUTDIR, "noiseless_case.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
