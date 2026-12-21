import csv, numpy as np
rows=list(csv.DictReader(open('article/ch4_misselection_map.csv',encoding='utf-8')))
gc=np.array([float(r['Gcand_px']) for r in rows]); pw=np.array([float(r['p_wrong']) for r in rows])
for lim in [0.4,0.5]:
    lt=gc<lim
    order=np.argsort(pw[lt])[:8]
    ii=np.where(lt)[0][order]
    print('gc<',lim,[(rows[i]['theta_deg'],rows[i]['d_m'],round(gc[i],4),round(pw[i],4)) for i in ii])
print('cells with 0.04<=pw<=0.06')
for i in np.where((pw>=0.04)&(pw<=0.06))[0]: print(rows[i]['theta_deg'],rows[i]['d_m'],gc[i],pw[i])
print('max pw',pw.max(), 'at', rows[int(pw.argmax())]['theta_deg'], rows[int(pw.argmax())]['d_m'])
print('gc>0.4 top pws:', [(rows[i]['theta_deg'],rows[i]['d_m'],round(gc[i],3),round(pw[i],3)) for i in np.argsort(pw*(gc>0.4))[-8:]])
