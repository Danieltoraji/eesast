#!/usr/bin/env python
"""Derived statistics quoted in report.md, recomputed from the saved CSVs.

Run from the workspace root:  python research/experiments/report_stats.py
Prints a plain-text digest (no simulation, no CSV writes).
"""

from __future__ import annotations

import csv
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
CORE = [(0.4, 25.0), (1.2, 2.0), (1.2, 10.0), (1.2, 20.0)]


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = load("noise_core_trials.csv")
    for d, th in CORE:
        R = [r for r in rows if float(r["d"]) == d and float(r["theta"]) == th]
        a = lambda k: np.array([float(r[k]) for r in R])
        aC1, aC2, aD, aMa, aMb = a("aC1"), a("aC2"), a("aD"), a("aMa"), a("aMb")
        dMM = a("dMM"); clear = dMM > 10.0
        flip = aC1 > aC2; flip_min = aMa > aMb; nearMb = a("nearMb") > 0.5
        bad = clear & np.where(nearMb, aMb > aMa, aMa > aMb)
        both = int(np.sum(flip & bad & clear)); xo = int(np.sum(flip & ~bad & clear))
        yo = int(np.sum(~flip & bad & clear)); ne = int(np.sum(~flip & ~bad & clear))
        print("=" * 100)
        print("d=%s theta=%s n=%d" % (d, th, len(R)))
        print("  corr(aD,aC1)=%.4f corr(aD,aMa)=%.4f" % (np.corrcoef(aD, aC1)[0, 1], np.corrcoef(aD, aMa)[0, 1]))
        print("  aD<aC1 %d, aD>aC1 %d; |aD-aC1|<=1 %d" % (int(np.sum(aD < aC1)), int(np.sum(aD > aC1)), int(np.sum(np.abs(aD - aC1) <= 1))))
        print("  flip_cand %d, flip_min(aMa>aMb) %d, disagree %d" % (int(flip.sum()), int(flip_min.sum()), int(np.sum(flip != flip_min))))
        print("  clear %d: flip_clear %d, bad_clear %d" % (int(clear.sum()), int(np.sum(flip & clear)), int(np.sum(bad))))
        print("  clear crosstab both/xonly/yonly/neither = %d/%d/%d/%d; agreement=%d/%d" % (both, xo, yo, ne, both + ne, int(clear.sum())))
        print("  aD>15: %d; nearC2 %d; eqMa<0.01 %d" % (int(np.sum(aD > 15)), int(a("nearC2_rot").sum()), int(np.sum(a("angDMa") < 0.01))))
        print("  init_match %d/%d; init closer C2 %d" % (int(a("init_match").sum()), len(R), int(np.sum(a("init_angC2") < a("init_angC1")))))
        nc = [r for r in R if r["nearC2_rot"] == "1"]
        good = sum(1 for r in nc if float(r["aMb"]) <= float(r["aMa"]))
        print("  nearC2 cases %d: M_b is the closer min in %d, worse in %d" % (len(nc), good, len(nc) - good))
        ic2 = sum(1 for r in nc if float(r["init_angC2"]) < float(r["init_angC1"]))
        print("  of nearC2 cases, init was closer to C2: %d" % ic2)
        print("  nonconv: gD>0.1 %d, >1 %d" % (int(np.sum(a("gD") > 0.1)), int(np.sum(a("gD") > 1))))
    g = load("noise_grid_summary.csv")
    print("=" * 100)
    print("grid flip% matrix (rows theta, cols d)")
    ds = sorted(set(float(r["d"]) for r in g)); ths = sorted(set(float(r["theta"]) for r in g))
    print("        " + " ".join("%6.1f" % d for d in ds))
    for th in ths:
        rr = {float(r["d"]): r for r in g if float(r["theta"]) == th}
        print("th=%4.1f " % th + " ".join("%6.1f" % (100.0 * int(rr[d]["flip_rot_n"]) / 400) for d in ds))
    print("grid default_bad% matrix (clear dMM>10 denominator; - if clear=0)")
    for th in ths:
        rr = {float(r["d"]): r for r in g if float(r["theta"]) == th}
        cells = []
        for d in ds:
            c = int(rr[d]["clear_dMM10_n"])
            cells.append("   -  " if c == 0 else "%6.1f" % (100.0 * int(rr[d]["default_bad_clear_dMM10_n"]) / c))
        print("th=%4.1f " % th + " ".join(cells))
    print("grid phi(flip, default_bad) matrix")
    for th in ths:
        rr = {float(r["d"]): r for r in g if float(r["theta"]) == th}
        cells = []
        for d in ds:
            v = rr[d]["phi_flip_vs_bad_clear_dMM10"]
            cells.append("   -  " if v == "nan" else "%6.3f" % float(v))
        print("th=%4.1f " % th + " ".join(cells))


if __name__ == "__main__":
    main()
