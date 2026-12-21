import csv, numpy as np
p=r'F:\working\eesast\sast_weekly1\article\ch4_misselection_map.csv'
rows=list(csv.DictReader(open(p,encoding='utf-8')))
print('nrows',len(rows)); print('fields',rows[0].keys())
arr={k:np.array([float(r[k]) for r in rows]) for k in rows[0]}
print('d unique',np.unique(arr['d_m']).shape,'theta unique',np.unique(arr['theta_deg']).shape)
print('d range',arr['d_m'].min(),arr['d_m'].max(),'theta range',arr['theta_deg'].min(),arr['theta_deg'].max())
print('ties sum',arr['ties'].sum(),'skipped sum',arr['skipped'].sum(),'n',arr['n_trials'].sum())
def at(d,th):
    i=np.where(np.isclose(arr['d_m'],d))[0]; j=np.where(np.isclose(arr['theta_deg'],th))[0]
    k=[q for q in range(len(rows)) if np.isclose(arr['d_m'][q],d) and np.isclose(arr['theta_deg'][q],th)]
    print('cell d',d,'th',th,'->', {kk:arr[kk][k[0]] for kk in arr}); return k[0]
for d in [0.50,0.80,1.20]: at(d,10.0)
at(1.20,2.0); at(1.20,20.0)
m=arr['Gcand_px']<0.4; print('Gcand<0.4: n',m.sum(),'pwrong min',arr['p_wrong'][m].min(),'arg',[(arr['d_m'][i],arr['theta_deg'][i],arr['Gcand_px'][i],arr['p_wrong'][i]) for i in np.where(m)[0][np.argsort(arr['p_wrong'][m])[:10]]])
m2=arr['Gcand_px']>0.4; print('Gcand>0.4: n',m2.sum(),'pwrong max',arr['p_wrong'][m2].max(),'top',[(arr['d_m'][i],arr['theta_deg'][i],arr['Gcand_px'][i],arr['p_wrong'][i]) for i in np.where(m2)[0][np.argsort(-arr['p_wrong'][m2])[:10]]])
print('overall pwrong min/max',arr['p_wrong'].min(),arr['p_wrong'].max())
print('Gcand max',arr['Gcand_px'].max(),'min',arr['Gcand_px'].min())
print('pwrong values at theta=2 slice top:',[(arr['d_m'][i],round(arr['p_wrong'][i],3)) for i in np.where(np.isclose(arr['theta_deg'],2.0))[0][-8:]])
print('theta 20 slice:',[(arr['d_m'][i],round(arr['p_wrong'][i],3),round(arr['delta_o_m'][i],3),round(arr['delta_rot_deg'][i],1)) for i in np.where(np.isclose(arr['theta_deg'],20.0))[0][::4]])
print('10 deg slice:',[(arr['d_m'][i],round(arr['Gcand_px'][i],4),round(arr['p_wrong'][i],3)) for i in np.where(np.isclose(arr['theta_deg'],10.0))[0][::4]])
print('theta=2 delta_o at d=1.2',arr['delta_o_m'][np.where(np.isclose(arr['d_m'],1.2)&np.isclose(arr['theta_deg'],2.0))[0][0]],'delta_rot',arr['delta_rot_deg'][np.where(np.isclose(arr['d_m'],1.2)&np.isclose(arr['theta_deg'],2.0))[0][0]])
print('theta=20 delta_o at d=1.2',arr['delta_o_m'][np.where(np.isclose(arr['d_m'],1.2)&np.isclose(arr['theta_deg'],20.0))[0][0]],'delta_rot',arr['delta_rot_deg'][np.where(np.isclose(arr['d_m'],1.2)&np.isclose(arr['theta_deg'],20.0))[0][0]])
print('any pwrong nan',np.isnan(arr['p_wrong']).sum())