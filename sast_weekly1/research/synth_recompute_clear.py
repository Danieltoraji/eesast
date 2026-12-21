import csv,numpy as np
rows=list(csv.DictReader(open('research/experiments/noise_core_trials.csv')))
for d,t in [('0.4','25'),('1.2','2'),('1.2','10'),('1.2','20')]:
 rr=[r for r in rows if r['d']==d and r['theta']==t]
 aC1=np.array([float(r['aC1']) for r in rr]); aC2=np.array([float(r['aC2']) for r in rr]); aD=np.array([float(r['aD']) for r in rr])
 aMa=np.array([float(r['aMa']) for r in rr]); aMb=np.array([float(r['aMb']) for r in rr]); dMM=np.array([float(r['dMM']) for r in rr])
 angDMa=np.array([float(r['angDMa']) for r in rr]); angDMb=np.array([float(r['angDMb']) for r in rr]); nearMb=angDMb<angDMa
 clear=dMM>10; bad=clear & (nearMb==(aMb>aMa)); flip=aC1>aC2
 fl=(flip&bad).astype(int); x=(flip&~bad).astype(int); y=(~flip&bad).astype(int); n=((~flip)&(~bad)).astype(int)
 phi=(fl.sum()*n.sum()-x.sum()*y.sum())/np.sqrt(float((fl.sum()+x.sum())*(y.sum()+n.sum())*(fl.sum()+y.sum())*(x.sum()+n.sum()))) if min(int(fl.sum()),int(x.sum()),int(y.sum()),int(n.sum()))>0 else np.nan
 print(d,t,'clear',int(clear.sum()),'bad',int((clear&bad).sum() if False else (clear&bad).sum()),'flip',int(flip.sum()),'both',int(fl.sum()),'flipOnly',int(x.sum()),'badOnly',int(y.sum()),'neither',int(n.sum()),'phi',round(float(phi),3))
 print('  all: default>15',int((aD>15).sum()),'dMM>10',int(clear.sum()),'default err med',round(float(np.median(aD)),2),'dMM med',round(float(np.median(dMM)),2))
 # default proximity to Ma using angDMa<0.01 (near-identical to refined Ma)
 eqMa=np.array([float(r['angDMa']) for r in rr])<0.5; eqMb=np.array([float(r['angDMb']) for r in rr])<0.5
 print('  near Ma<0.5:',int(eqMa.sum()),'near Mb<0.5:',int(eqMb.sum()),'neither<0.5:',int((~eqMa&~eqMb).sum()))