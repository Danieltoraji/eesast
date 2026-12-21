#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""For the 5.3 Monte Carlo, export the optical-centre offset on wrong-branch trials.

Same trials, seeds and branch labels as noise_grid_summary.csv / exp_noise.py.
For each grid cell we take trials with clear=True and default_bad=True and record
median |o_D - o_true| (m), with mean and p90 for audit.
"""
from pathlib import Path
import csv, sys, time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experiments'))
import exp_noise as e

summ=list(csv.DictReader(open(HERE.parent/'experiments'/'noise_grid_summary.csv',encoding='utf-8')))
expected={(round(float(r['d']),6),round(float(r['theta']),6)):r for r in summ}

rows=[]; t0=time.time()
for d in e.GRID_D:
    for th in e.GRID_T:
        lst,seed,nan=e.simulate_point(float(d),float(th),e.N_GRID)
        _row,ev=e.summarize(float(d),float(th),e.N_GRID,seed,lst)
        m=ev['default_bad']; n=int(m.sum()); cl=int(ev['clear'].sum())
        exp=expected[(round(float(d),6),round(float(th),6))]
        assert cl==int(exp['clear_dMM10_n']) and n==int(exp['default_bad_clear_dMM10_n']), (d,th,cl,n)
        out={'d':d,'theta':th,'clear_n':cl,'wrong_n':n}
        if n:
            cd=lst['cD'][m]
            out.update(offset_median_m=float(np.median(cd)), offset_mean_m=float(np.mean(cd)), offset_p90_m=float(np.quantile(cd,.9)))
        else:
            out.update(offset_median_m='', offset_mean_m='', offset_p90_m='')
        rows.append(out)

p=HERE/'data'/'wrong_branch_position_offset.csv'
with open(p,'w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader()
    for r in rows: w.writerow({k:(f'{v:.8g}' if isinstance(v,float) else v) for k,v in r.items()})
print('wrote',p,'rows',len(rows),'elapsed',round(time.time()-t0,1),'s')
print('wrong trials total',sum(r['wrong_n'] for r in rows),'cells with wrong>=20 and clear>=40',sum(1 for r in rows if r['wrong_n']>=20 and r['clear_n']>=40))