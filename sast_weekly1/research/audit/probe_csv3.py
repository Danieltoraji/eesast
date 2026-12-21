import csv
rows=list(csv.DictReader(open('article/ch4_misselection_map.csv',encoding='utf-8')))
for t,d in [(2.0,1.2),(20.0,1.2),(10.0,0.5),(10.0,0.8),(10.0,1.2)]:
    r=[x for x in rows if abs(float(x['theta_deg'])-t)<0.01 and abs(float(x['d_m'])-d)<0.002][0]
    print(t,d,{k:r[k] for k in ['Gcand_px','p_wrong','delta_o_m','delta_rot_deg','ties','skipped']})
