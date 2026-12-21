import numpy as np
pts=[(25.0,0.4),(20.0,1.2),(10.0,0.5),(10.0,0.8),(10.0,1.2)]
T=F=W=B=FO=WO=NE=0
for th,d in pts:
    Z=np.load(f'research/audit/mc_th{th:g}_d{d:g}.npz')
    m0,m1=Z['m0rot'],Z['m1rot']; dr=Z['defrot']; near=np.minimum(m0,m1); far=np.maximum(m0,m1)
    basin0=np.abs(dr-m0)<=np.abs(dr-m1); wrong=np.where(m0<=m1, ~basin0, basin0)
    meaning=(near<8)&(far-near>10)
    f=Z['flip'][meaning]; w=wrong[meaning]
    T+=meaning.sum(); F+=f.sum(); W+=w.sum(); B+=(f&w).sum(); FO+=(f&~w).sum(); WO+=(w&~f).sum(); NE+=(~f&~w).sum()
    print(th,d,'meaningful',meaning.sum(),'discordant',(f!=w).sum())
print('TOTAL',T,'flip',F,'wrong',W,'both',B,'fo',FO,'wo',WO,'ne',NE,'agree',(B+NE)/T,'discord',(FO+WO)/T)
# default follows C1 basin among distinct minima
for th,d in pts+[(2.0,1.2)]:
    Z=np.load(f'research/audit/mc_th{th:g}_d{d:g}.npz'); gap=Z['mm_gap']; dis=gap>1.0
    print(th,d,'near0 among distinct %.4f'%(Z['which_near'][dis]==0).mean(), 'n',dis.sum())
