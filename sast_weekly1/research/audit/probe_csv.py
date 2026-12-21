import csv, numpy as np
rows=list(csv.DictReader(open('article/ch4_misselection_map.csv',encoding='utf-8')))
print('nrows',len(rows))
import numpy as np
th=sorted(set(round(float(r['theta_deg']),4) for r in rows)); ds=sorted(set(round(float(r['d_m']),4) for r in rows))
print('thetas',th[:5],th[-5:],'d range',ds[0],ds[-1])
for t in [2.0,10.0,20.0,25.0]:
    rr=[r for r in rows if abs(float(r['theta_deg'])-t)<1e-3]
    sel=[r for r in rr if any(abs(float(r['d_m'])-x)<0.001 for x in [0.4,0.5,0.8,1.2])]
    print('theta',t,[(r['d_m'][:5], r['Gcand_px'][:7], r['p_wrong'][:6], r['ties'], r['skipped']) for r in sel])
gc=np.array([float(r['Gcand_px']) for r in rows]); pw=np.array([float(r['p_wrong']) for r in rows])
lt=gc<0.4; gt=gc>0.4
print('Gcand<0.4: n',lt.sum(),'min pw',pw[lt].min(),'max pw',pw[lt].max())
print('Gcand>0.4: n',gt.sum(),'min pw',pw[gt].min(),'max pw',pw[gt].max())
print('min pw overall',pw.min(),'max',pw.max())
print('any pw>0.2 with gc>0.4:', [(rows[i]['theta_deg'],rows[i]['d_m'],pw[i]) for i in np.where(gt & (pw>0.2))[0]])
print('n cells pw<0.05 with gc<0.4:', (lt&(pw<0.05)).sum(), [ (rows[i]['theta_deg'],rows[i]['d_m'],pw[i],gc[i]) for i in np.where(lt&(pw<0.05))[0]][:10])
