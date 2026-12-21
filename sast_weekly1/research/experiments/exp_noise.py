#!/usr/bin/env python
"""Noise experiments: default cv2.solvePnP vs IPPE candidates vs LM minima (OpenCV 5.0.0).

Run from the workspace root:  python research/experiments/exp_noise.py

Design
  * Core points (d, theta): (0.4,25), (1.2,2), (1.2,10), (1.2,20); N=1000 each.
  * Small grid: d in GRID_D, theta in GRID_T; N=400 per point.
  * Noise: iid N(0, sigma^2) on each of the 8 pixel coordinates, sigma=0.4 px.
  * Seed: seed_for(d,theta)=20261221 + round(1000*d) + round(theta);
    one numpy Generator per point, trials drawn sequentially.

Definitions (all truth distance = geodesic rotation angle unless stated)
  C1, C2     IPPE_SQUARE candidates sorted by returned errs (e1 <= e2).
  aC1, aC2   rotation angle to truth (deg); cC1, cC2 = optical-centre distance (m).
  M_a, M_b   solvePnPRefineLM(C1), solvePnPRefineLM(C2), default criteria.
  flip_rot   aC1 > aC2 (RMS-smaller candidate is farther from truth in rotation).
  flip_center cC1 > cC2.
  D          cv2.solvePnP(...) with no flags (default SOLVEPNP_ITERATIVE).
  nearC2_rot ang(D,C2) < ang(D,C1); nearC2_cen = centre-distance analogue.
  nearMb     ang(D,M_b) < ang(D,M_a).
  clear      |aMa - aMb| > 10 deg (the two refined minima are clearly separated).
  default_bad_clear  (clear subset) default is nearer the worse of M_a and M_b.

Outputs: noise_core_summary.csv, noise_core_trials.csv, noise_grid_summary.csv,
         noise_crosstab.csv, noise_core_meta.txt
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pnp_common import (  # noqa: E402
    K, OBJ, truth_pose, project, rms_px, ippe_square, solvepnp_default,
    refine_lm, homography_init, solvepnp_from_guess, gradient_left,
    rotation_error_deg, rotation_angle_deg, R_from_rvec, optical_center,
)

OUTDIR = os.path.dirname(os.path.abspath(__file__))
SIGMA = 0.4
SEED_BASE = 20261221
CORE = [(0.4, 25.0), (1.2, 2.0), (1.2, 10.0), (1.2, 20.0)]
N_CORE = 1000
GRID_D = [0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2]
GRID_T = [2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0]
N_GRID = 400


def seed_for(d, theta):
    return SEED_BASE + int(round(d * 1000.0)) + int(round(theta))


def phi_2x2(both, x_only, y_only, neither):
    den = math.sqrt(float((both + x_only) * (y_only + neither) * (both + y_only) * (x_only + neither)))
    if den == 0.0:
        return float("nan")
    return (both * neither - x_only * y_only) / den


def noiseless_meta(d, theta):
    """Noiseless IPPE statistics for this geometry (G_cand and second-min existence)."""
    R_true, t_true, rvec_true = truth_pose(d, theta)
    obs = project(rvec_true, t_true)
    rv, tv, e = ippe_square(obs)
    if not np.all(np.isfinite(e)):
        return dict(g_cand=float("nan"), m2_ang=float("nan"), m2_rms=float("nan"), m2_exists=-1)
    m2 = refine_lm(obs, rv[1], tv[1])
    a2 = rotation_error_deg(m2[0], rvec_true)
    return dict(g_cand=float(e[1]), m2_ang=float(a2), m2_rms=float(rms_px(m2[0], m2[1], obs)),
                m2_exists=int(a2 > 1.0))


def simulate_point(d, theta, n, with_extra=False):
    """Run n noisy trials. Returns (arr, seed, n_nan)."""
    seed = seed_for(d, theta)
    rng = np.random.default_rng(seed)
    R_true, t_true, rvec_true = truth_pose(d, theta)
    obs0 = project(rvec_true, t_true)
    o_true = optical_center(rvec_true, t_true)
    names = ["aC1", "aC2", "cC1", "cC2", "e1", "e2", "aD", "cD", "rD",
             "aMa", "aMb", "rMa", "rMb", "cMa", "cMb", "dMM", "cMM", "dCC", "cCC",
             "angDC1", "angDC2", "angDMa", "angDMb", "cenDC1", "cenDC2", "cenDMa", "cenDMb",
             "errs_maxdiff", "errs_unsorted"]
    if with_extra:
        names += ["gD", "init_angTruth", "init_angC1", "init_angC2", "init_match"]
    lst = {s: np.empty(n, dtype=np.float64) for s in names}
    n_nan = 0
    for k in range(n):
        obs = obs0 + rng.normal(0.0, SIGMA, size=obs0.shape)
        rv, tv, e = ippe_square(obs)
        if not (np.all(np.isfinite(e)) and np.isfinite(rv[0]).all() and np.isfinite(rv[1]).all()):
            n_nan += 1
            continue
        rd, td = solvepnp_default(obs)
        ma = refine_lm(obs, rv[0], tv[0])
        mb = refine_lm(obs, rv[1], tv[1])
        oD = optical_center(rd, td); oC1 = optical_center(rv[0], tv[0]); oC2 = optical_center(rv[1], tv[1])
        oMa = optical_center(ma[0], ma[1]); oMb = optical_center(mb[0], mb[1])
        lst["aC1"][k] = rotation_error_deg(rv[0], rvec_true); lst["aC2"][k] = rotation_error_deg(rv[1], rvec_true)
        lst["cC1"][k] = np.linalg.norm(oC1 - o_true); lst["cC2"][k] = np.linalg.norm(oC2 - o_true)
        lst["e1"][k] = e[0]; lst["e2"][k] = e[1]
        lst["aD"][k] = rotation_error_deg(rd, rvec_true); lst["cD"][k] = np.linalg.norm(oD - o_true)
        lst["rD"][k] = rms_px(rd, td, obs)
        lst["aMa"][k] = rotation_error_deg(ma[0], rvec_true); lst["aMb"][k] = rotation_error_deg(mb[0], rvec_true)
        lst["rMa"][k] = rms_px(ma[0], ma[1], obs); lst["rMb"][k] = rms_px(mb[0], mb[1], obs)
        lst["cMa"][k] = np.linalg.norm(oMa - o_true); lst["cMb"][k] = np.linalg.norm(oMb - o_true)
        lst["dMM"][k] = rotation_angle_deg(R_from_rvec(ma[0]), R_from_rvec(mb[0]))
        lst["cMM"][k] = np.linalg.norm(oMa - oMb)
        lst["dCC"][k] = rotation_angle_deg(R_from_rvec(rv[0]), R_from_rvec(rv[1]))
        lst["cCC"][k] = np.linalg.norm(oC1 - oC2)
        lst["angDC1"][k] = rotation_error_deg(rd, rv[0]); lst["angDC2"][k] = rotation_error_deg(rd, rv[1])
        lst["angDMa"][k] = rotation_error_deg(rd, ma[0]); lst["angDMb"][k] = rotation_error_deg(rd, mb[0])
        lst["cenDC1"][k] = np.linalg.norm(oD - oC1); lst["cenDC2"][k] = np.linalg.norm(oD - oC2)
        lst["cenDMa"][k] = np.linalg.norm(oD - oMa); lst["cenDMb"][k] = np.linalg.norm(oD - oMb)
        rmsC1 = rms_px(rv[0], tv[0], obs); rmsC2 = rms_px(rv[1], tv[1], obs)
        lst["errs_maxdiff"][k] = max(abs(e[0] - rmsC1), abs(e[1] - rmsC2))
        lst["errs_unsorted"][k] = float(e[0] > e[1])
        if with_extra:
            lst["gD"][k] = gradient_left(rd, td, obs)[2]
            ri, ti = homography_init(obs)
            lst["init_angTruth"][k] = rotation_error_deg(ri, rvec_true)
            lst["init_angC1"][k] = rotation_error_deg(ri, rv[0])
            lst["init_angC2"][k] = rotation_error_deg(ri, rv[1])
            rg, tg = solvepnp_from_guess(obs, ri, ti)
            # numerical slop of the replicated homography init is ~1e-7 (see report)
            ok = (np.max(np.abs(rg - rd)) < 1e-5) and (np.max(np.abs(tg - td)) < 1e-5)
            lst["init_match"][k] = float(ok)
    if n_nan:
        for s in names:
            lst[s] = lst[s][: n - n_nan]
    return lst, seed, n_nan


def summarize(d, theta, n, seed, lst):
    A = lst
    flip = A["aC1"] > A["aC2"]
    flipc = A["cC1"] > A["cC2"]
    nearC2rot = A["angDC2"] < A["angDC1"]
    nearC2cen = A["cenDC2"] < A["cenDC1"]
    nearMb = A["angDMb"] < A["angDMa"]
    nearMbcen = A["cenDMb"] < A["cenDMa"]
    # "clear" = the two LM minima are distinct in pose: angle between M_a and M_b > 10 deg.
    # (NOT |aMa - aMb|, which is the difference of their truth errors and is small at theta=2.)
    clear = A["dMM"] > 10.0
    default_good = np.where(nearMb, A["aMb"] <= A["aMa"], A["aMa"] <= A["aMb"])
    default_bad = clear & (~default_good)
    default_good_cen = np.where(nearMbcen, A["cMb"] <= A["cMa"], A["cMa"] <= A["cMb"])
    default_bad_cen = clear & (~default_good_cen)
    gt15 = A["aD"] > 15.0
    gt2t = A["aD"] > 2.0 * theta
    diff = A["aD"] - A["aC1"]
    both = int(np.sum(flip & gt15)); xo = int(np.sum(flip & ~gt15));
    yo = int(np.sum(~flip & gt15)); ne = int(np.sum(~flip & ~gt15))
    bothc = int(np.sum(flip & clear & default_bad)); xoc = int(np.sum(flip & clear & ~default_bad))
    yoc = int(np.sum(~flip & clear & default_bad)); nec = int(np.sum(~flip & clear & ~default_bad))
    row = {
        "d": d, "theta": theta, "n": n, "seed": seed, "sigma": SIGMA,
        "flip_rot_n": int(np.sum(flip)), "flip_rot_rate": float(np.mean(flip)),
        "flip_center_n": int(np.sum(flipc)), "flip_center_rate": float(np.mean(flipc)),
        "flip_disagree_n": int(np.sum(flip != flipc)),
        "aC1_med_deg": float(np.median(A["aC1"])), "aC2_med_deg": float(np.median(A["aC2"])),
        "aD_med_deg": float(np.median(A["aD"])), "aD_p95_deg": float(np.quantile(A["aD"], 0.95)),
        "aD_max_deg": float(np.max(A["aD"])),
        "aD_gt15_n": int(np.sum(gt15)), "aD_gt15_rate": float(np.mean(gt15)),
        "aD_gt2theta_n": int(np.sum(gt2t)), "aD_gt2theta_rate": float(np.mean(gt2t)),
        "nearC2_rot_n": int(np.sum(nearC2rot)), "nearC2_cen_n": int(np.sum(nearC2cen)),
        "nearMb_n": int(np.sum(nearMb)), "nearMb_distinct_n": int(np.sum(nearMb & (A["dMM"] > 1.0))),
        "nearMb_cen_n": int(np.sum(nearMbcen)),
        "eqMa_0p01_n": int(np.sum(A["angDMa"] < 0.01)),
        "eqMa_distinct_n": int(np.sum((A["dMM"] > 1.0) & (A["angDMa"] < 0.01))),
        "dMM_lt1_n": int(np.sum(A["dMM"] < 1.0)),
        "aD_lt_aC1_n": int(np.sum(diff < 0.0)), "aD_gt_aC1_n": int(np.sum(diff > 0.0)),
        "aD_gt_aC1_plus1_n": int(np.sum(diff > 1.0)), "aD_gt_aC1_plus5_n": int(np.sum(diff > 5.0)),
        "aD_lt_aC1_minus1_n": int(np.sum(diff < -1.0)),
        "aD_minus_aC1_med_deg": float(np.median(diff)),
        "aD_minus_aC1_p05_deg": float(np.quantile(diff, 0.05)),
        "aD_minus_aC1_p95_deg": float(np.quantile(diff, 0.95)),
        "aD_minus_aC1_max_deg": float(np.max(diff)),
        "dMM_med_deg": float(np.median(A["dMM"])), "cMM_med_m": float(np.median(A["cMM"])),
        "dCC_med_deg": float(np.median(A["dCC"])), "cCC_med_m": float(np.median(A["cCC"])),
        "a_good_med_deg": float(np.median(np.minimum(A["aMa"], A["aMb"]))),
        "a_bad_med_deg": float(np.median(np.maximum(A["aMa"], A["aMb"]))),
        "clear_dMM10_n": int(np.sum(clear)), "flip_clear_dMM10_n": int(np.sum(flip & clear)),
        "default_bad_clear_dMM10_n": int(np.sum(default_bad)),
        "default_bad_clear_cen_dMM10_n": int(np.sum(default_bad_cen)),
        "phi_flip_vs_gt15": phi_2x2(both, xo, yo, ne),
        "phi_flip_vs_bad_clear_dMM10": phi_2x2(bothc, xoc, yoc, nec),
        "errs_maxdiff": float(np.max(A["errs_maxdiff"])),
        "errs_unsorted_n": int(np.sum(A["errs_unsorted"])),
    }
    return row, dict(flip=flip, gt15=gt15, clear=clear, default_bad=default_bad,
                     both=both, xo=xo, yo=yo, ne=ne, bothc=bothc, xoc=xoc, yoc=yoc, nec=nec)


def write_rows(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    t0 = time.time()
    core_rows = []; grid_rows = []; ct_rows = []; trial_rows = []
    for d, th in CORE:
        meta = noiseless_meta(d, th)
        lst, seed, n_nan = simulate_point(d, th, N_CORE, with_extra=True)
        row, ev = summarize(d, th, N_CORE - n_nan, seed, lst)
        row.update(meta)
        row["init_match_n"] = int(np.sum(lst["init_match"]))
        row["init_closerC2_n"] = int(np.sum(lst["init_angC2"] < lst["init_angC1"]))
        row["init_angTruth_med_deg"] = float(np.median(lst["init_angTruth"]))
        row["init_angC1_med_deg"] = float(np.median(lst["init_angC1"]))
        row["nonconv_gD_gt0p1_n"] = int(np.sum(lst["gD"] > 0.1))
        row["nonconv_gD_gt1_n"] = int(np.sum(lst["gD"] > 1.0))
        core_rows.append(row)
        print("CORE", d, th, "seed", seed, "nan", n_nan, "flip_rot", row["flip_rot_n"],
              "aD_med", round(row["aD_med_deg"], 2), "gt15", row["aD_gt15_n"],
              "nearC2", row["nearC2_rot_n"], "nearMb", row["nearMb_n"],
              "eqMa", row["eqMa_0p01_n"], "clear", row["clear_dMM10_n"], "bad_clear", row["default_bad_clear_dMM10_n"])
        ct_rows.append(dict(d=d, theta=th, subset="all", x="flip_rot", y="aD_gt15",
                            both=ev["both"], x_only=ev["xo"], y_only=ev["yo"], neither=ev["ne"],
                            phi=phi_2x2(ev["both"], ev["xo"], ev["yo"], ev["ne"])))
        ct_rows.append(dict(d=d, theta=th, subset="clear_dMM_gt_10deg", x="flip_rot", y="default_bad_basin",
                            both=ev["bothc"], x_only=ev["xoc"], y_only=ev["yoc"], neither=ev["nec"],
                            phi=phi_2x2(ev["bothc"], ev["xoc"], ev["yoc"], ev["nec"])))
        for k in range(len(lst["aC1"])):
            trial_rows.append({
                "d": d, "theta": th, "k": k, "seed": seed,
                "aC1": lst["aC1"][k], "aC2": lst["aC2"][k], "cC1": lst["cC1"][k], "cC2": lst["cC2"][k],
                "e1": lst["e1"][k], "e2": lst["e2"][k],
                "aD": lst["aD"][k], "cD": lst["cD"][k], "rD": lst["rD"][k], "gD": lst["gD"][k],
                "aMa": lst["aMa"][k], "aMb": lst["aMb"][k], "rMa": lst["rMa"][k], "rMb": lst["rMb"][k],
                "dMM": lst["dMM"][k], "cMM": lst["cMM"][k], "dCC": lst["dCC"][k], "cCC": lst["cCC"][k],
                "angDC1": lst["angDC1"][k], "angDC2": lst["angDC2"][k],
                "angDMa": lst["angDMa"][k], "angDMb": lst["angDMb"][k],
                "cenDC1": lst["cenDC1"][k], "cenDC2": lst["cenDC2"][k],
                "flip_rot": int(ev["flip"][k]), "flip_center": int(lst["cC1"][k] > lst["cC2"][k]),
                "nearC2_rot": int(lst["angDC2"][k] < lst["angDC1"][k]),
                "nearMb": int(lst["angDMb"][k] < lst["angDMa"][k]),
                "clear": int(ev["clear"][k]), "default_bad_clear": int(ev["default_bad"][k]),
                "aD_gt15": int(ev["gt15"][k]), "aD_gt_aC1_plus1": int(lst["aD"][k] - lst["aC1"][k] > 1.0),
                "init_angTruth": lst["init_angTruth"][k], "init_angC1": lst["init_angC1"][k],
                "init_angC2": lst["init_angC2"][k], "init_match": int(lst["init_match"][k]),
            })
    for d in GRID_D:
        for th in GRID_T:
            meta = noiseless_meta(d, th)
            lst, seed, n_nan = simulate_point(d, th, N_GRID, with_extra=False)
            row, ev = summarize(d, th, N_GRID - n_nan, seed, lst)
            row.update(meta)
            grid_rows.append(row)
        print("grid d", d, "done", round(time.time() - t0, 1), "s")
    write_rows(os.path.join(OUTDIR, "noise_core_summary.csv"), core_rows)
    write_rows(os.path.join(OUTDIR, "noise_grid_summary.csv"), grid_rows)
    write_rows(os.path.join(OUTDIR, "noise_crosstab.csv"), ct_rows)
    write_rows(os.path.join(OUTDIR, "noise_core_trials.csv"), trial_rows)
    with open(os.path.join(OUTDIR, "noise_core_meta.txt"), "w", encoding="utf-8") as f:
        f.write(f"cv2 {cv2.__version__}, numpy {np.__version__}\n")
        f.write(f"sigma={SIGMA}, seed formula={SEED_BASE}+round(1000*d)+round(theta)\n")
        f.write("CORE=" + repr(CORE) + f", N_CORE={N_CORE}\n")
        f.write("GRID_D=" + repr(GRID_D) + ", GRID_T=" + repr(GRID_T) + f", N_GRID={N_GRID}\n")
    print("wrote CSVs; total time", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
