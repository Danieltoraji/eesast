#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the distance-tilt risk map (figure 4-4) and its CSV data.

Panels:
  (a) noiseless RMS of the wrong IPPE candidate, G_cand;
  (b) fraction of noisy trials in which the smaller-RMS IPPE candidate is
      farther from the true rotation;
  (c) noiseless distance between the two candidate camera centres.

The Monte-Carlo panel is about the two IPPE candidates, not about which
basin a Levenberg-Marquardt run converges to.
"""
from pathlib import Path
import csv

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np

from ch4_common import K, P4, ippe, obs, rms_Rt, rx


HERE = Path(__file__).resolve().parent
FIG = HERE / "figures" / "ch4_misselection_map.png"
SVG = HERE / "figures" / "ch4_misselection_map.svg"
CSV = HERE / "ch4_misselection_map.csv"

SEED = 20261220
SIGMA = 0.4
N_TRIALS = 400
D_VALUES = np.linspace(0.30, 1.20, 37)
THETA_VALUES = np.linspace(2.0, 40.0, 20)


def rotation_angle_deg(Ra, Rb):
    w, _ = cv2.Rodrigues(Ra.T @ Rb)
    return float(np.degrees(np.linalg.norm(w.ravel())))


def camera_centre(R, t):
    return -R.T @ t


def solve_candidates(points):
    """Return two finite IPPE candidates.

    At a few low-tilt grid cells OpenCV 5.0's IPPE_SQUARE entry point emits
    NaN poses (even for exact data) while the general coplanar IPPE entry
    point gives the normal two candidates.  Try the square entry first, then
    that equivalent coplanar entry; failures are counted by the caller.
    """
    # Scaling the object by a constant scales t by the same constant and
    # leaves R and the reprojection error unchanged.  Trying a few scales
    # makes the result insensitive to the IPPE implementation's numerical
    # cut-offs near an almost fronto-parallel pose.
    for scale in (1.0, 100.0, 10.0, 0.1, 0.01, 1000.0):
        for flag in (cv2.SOLVEPNP_IPPE_SQUARE, cv2.SOLVEPNP_IPPE):
            try:
                ok, rvs, tvs, errs = cv2.solvePnPGeneric(
                    P4 * scale, points, K, None, flags=flag)
            except cv2.error:
                continue
            if not ok or len(rvs) != 2:
                continue
            Rs = []
            ts = []
            es = []
            for rv, tv, err in zip(rvs, tvs, errs):
                R, _ = cv2.Rodrigues(np.asarray(rv).reshape(3))
                t = np.asarray(tv).ravel().copy() / scale
                e = float(np.ravel(err)[0])
                if not (np.isfinite(R).all() and np.isfinite(t).all() and np.isfinite(e)):
                    break
                Rs.append(R)
                ts.append(t)
                es.append(e)
            else:
                return Rs, ts, es
    return None


def compute_grid():
    rng = np.random.default_rng(SEED)
    nd, nt = len(D_VALUES), len(THETA_VALUES)
    gcand = np.full((nt, nd), np.nan)
    pwrong = np.full((nt, nd), np.nan)
    delta_o = np.full((nt, nd), np.nan)
    delta_rot = np.full((nt, nd), np.nan)
    ties = np.full((nt, nd), -1, dtype=int)
    skipped = np.full((nt, nd), -1, dtype=int)

    for i, theta in enumerate(THETA_VALUES):
        for j, d in enumerate(D_VALUES):
            uv = obs(theta, d)
            solved = solve_candidates(uv)
            if solved is None:
                raise RuntimeError(f"no finite IPPE candidates at d={d}, theta={theta}")
            Rs, ts, es = solved
            cands = list(zip(Rs, ts, es))
            R_true = rx(theta)
            # Name C1 the candidate nearer the true rotation; in the noiseless
            # grid this is the true branch, C2 is the competing candidate.
            cands = sorted(cands, key=lambda c: rotation_angle_deg(c[0], R_true))
            R1, t1, _ = cands[0]
            R2, t2, _ = cands[1]
            gcand[i, j] = rms_Rt(R2, t2, uv)
            delta_o[i, j] = np.linalg.norm(camera_centre(R1, t1) - camera_centre(R2, t2))
            delta_rot[i, j] = rotation_angle_deg(R1, R2)

            wrong = 0
            tie = 0
            skip = 0
            for _ in range(N_TRIALS):
                noisy = uv + rng.normal(0.0, SIGMA, size=uv.shape)
                solved_noisy = solve_candidates(noisy)
                if solved_noisy is None:
                    skip += 1
                    continue
                Rs, ts, es = solved_noisy
                ang = [rotation_angle_deg(R, R_true) for R in Rs]
                good = int(np.argmin(ang))
                bad = 1 - good
                diff = es[good] - es[bad]
                if abs(diff) <= 1e-12:
                    tie += 1
                elif diff > 0:
                    wrong += 1

            denom = N_TRIALS - skip - tie
            pwrong[i, j] = wrong / denom if denom else np.nan
            ties[i, j] = tie
            skipped[i, j] = skip

    return gcand, pwrong, delta_o, delta_rot, ties, skipped


def write_csv(gcand, pwrong, delta_o, delta_rot, ties, skipped):
    with CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "d_m", "theta_deg", "Gcand_px", "p_wrong", "n_trials",
            "ties", "skipped", "delta_o_m", "delta_rot_deg",
        ])
        for i, theta in enumerate(THETA_VALUES):
            for j, d in enumerate(D_VALUES):
                writer.writerow([
                    f"{d:.6f}", f"{theta:.6f}", f"{gcand[i, j]:.8g}",
                    f"{pwrong[i, j]:.6g}", N_TRIALS, int(ties[i, j]),
                    int(skipped[i, j]), f"{delta_o[i, j]:.8g}",
                    f"{delta_rot[i, j]:.6g}",
                ])


def draw(gcand, pwrong, delta_o):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10.0,
        "axes.titlesize": 11.2,
    })
    fig, axes = plt.subplots(
        1, 3, figsize=(15.2, 4.65), constrained_layout=True,
        gridspec_kw={"wspace": 0.06},
    )
    d, th = D_VALUES, THETA_VALUES

    # (a) Noiseless RMS of the competing IPPE candidate.
    ax = axes[0]
    im = ax.pcolormesh(d, th, gcand, shading="auto", cmap="Blues",
                       norm=LogNorm(vmin=float(gcand.min()), vmax=float(gcand.max())))
    cs = ax.contour(d, th, gcand, levels=[0.3, 0.4, 0.5],
                    colors="white", linewidths=1.05, linestyles="--")
    ax.clabel(cs, fmt={0.3: "0.3", 0.4: "0.4", 0.5: "0.5"}, fontsize=7.5,
              inline=True, inline_spacing=2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cbar.set_ticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    cbar.set_ticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
    cbar.set_label("RMS（px）", labelpad=6)
    cbar.ax.tick_params(labelsize=8.5)
    ax.set_title("(a) 错候选的固有 RMS  $G_{\\rm cand}$", loc="left", pad=9)
    ax.text(0.025, 0.975, "白虚线：0.3 / 0.4 / 0.5 px", transform=ax.transAxes,
            ha="left", va="top", color="0.12", fontsize=8.3,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.5})

    # (b) Empirical probability that the smaller-RMS candidate is the wrong one.
    ax = axes[1]
    vmax = max(0.6, float(np.ceil(np.nanmax(pwrong) * 10.0) / 10.0))
    im = ax.pcolormesh(d, th, pwrong, shading="auto", cmap="OrRd",
                       norm=Normalize(vmin=0.0, vmax=vmax))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cbar.set_label("排序翻转频率", labelpad=6)
    cbar.ax.tick_params(labelsize=8.5)
    ax.set_title("(b) 较小 RMS 的候选不是真分支的频率", loc="left", pad=9)
    ax.text(0.025, 0.975, "σ = 0.4 px；每格 400 次", transform=ax.transAxes,
            ha="left", va="top", color="0.12", fontsize=8.3,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.5})

    # (c) Physical camera-centre displacement if the wrong candidate is chosen.
    ax = axes[2]
    im = ax.pcolormesh(d, th, delta_o, shading="auto", cmap="Purples",
                       norm=Normalize(vmin=0.0, vmax=float(delta_o.max())))
    cs = ax.contour(d, th, delta_o, levels=[0.1, 0.2, 0.4, 0.8],
                    colors="0.18", linewidths=0.9, linestyles="-")
    ax.clabel(cs, fmt={0.1: "0.1", 0.2: "0.2", 0.4: "0.4", 0.8: "0.8"},
              fontsize=7.4, inline=True, inline_spacing=2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cbar.set_label("光心位移（m）", labelpad=6)
    cbar.ax.tick_params(labelsize=8.5)
    ax.set_title("(c) 选错后的相机光心位移  $\\|\\mathbf{o}_2-\\mathbf{o}_1\\|$",
                 loc="left", pad=9)
    ax.text(0.025, 0.975, "等值线：0.1 / 0.2 / 0.4 / 0.8 m", transform=ax.transAxes,
            ha="left", va="top", color="0.12", fontsize=8.3,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 1.5})

    for k, ax in enumerate(axes):
        ax.set_xlabel("真实距离 $d$（m）")
        if k == 0:
            ax.set_ylabel("真实倾角 $\\theta$（°）")
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlim(d.min(), d.max())
        ax.set_ylim(th.min(), th.max())
        ax.grid(axis="both", color="white", alpha=0.22, linewidth=0.55)
        # The single worked example in the text.
        ax.plot(0.40, 25.0, marker="*", markersize=9, color="#111111",
                markeredgecolor="white", markeredgewidth=0.7, linestyle="none", zorder=5)

    fig.suptitle("5 cm 标签：距离–倾角平面上的候选误选（★ 为 d=0.40 m、θ=25° 的正文算例）",
                 fontsize=13.0, y=1.035)
    fig.savefig(FIG, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(SVG, bbox_inches="tight", facecolor="white")
    return fig


def main():
    gcand, pwrong, delta_o, delta_rot, ties, skipped = compute_grid()
    if np.any(skipped != 0) or np.any(ties != 0):
        print("WARNING: skipped or tied Monte-Carlo trials:",
              int(skipped.sum()), int(ties.sum()))
    write_csv(gcand, pwrong, delta_o, delta_rot, ties, skipped)
    draw(gcand, pwrong, delta_o)

    print(f"wrote {FIG.name}, {SVG.name}, {CSV.name}")
    print(f"Pwrong range: {np.nanmin(pwrong):.3f} .. {np.nanmax(pwrong):.3f}")
    i10 = int(np.argmin(abs(THETA_VALUES - 10.0)))
    print("theta=10 deg slice (d, Pwrong):")
    for dv in (0.30, 0.50, 0.80, 1.20):
        j = int(np.argmin(abs(D_VALUES - dv)))
        print(f"  d={D_VALUES[j]:.2f}  Pwrong={pwrong[i10, j]:.3f}")

    # Exact worked-example checks, independent of the display grid.
    uv, cands = ippe(25.0, 0.40)
    R_true = rx(25.0)
    cands = sorted(cands, key=lambda c: rotation_angle_deg(c[0], R_true))
    g = rms_Rt(cands[1][0], cands[1][1], uv)
    o = [camera_centre(R, t) for R, t, _ in cands]
    print(f"worked example: Gcand={g:.6f} px, delta_o={np.linalg.norm(o[0]-o[1]):.6f} m, "
          f"delta_rot={rotation_angle_deg(cands[0][0], cands[1][0]):.3f} deg")


if __name__ == "__main__":
    main()
