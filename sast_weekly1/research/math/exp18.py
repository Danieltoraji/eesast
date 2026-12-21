import numpy as np
from scipy.spatial.transform import Rotation as Rr
f=800.; L=.025; K=np.array([[f,0,320.],[0,f,240.],[0,0,1.]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float); A=np.column_stack([obj[:,0],obj[:,1],np.ones(4)])
rng=np.random.default_rng(5); gaps=[]; al=[]
for i in range(200):
    R=Rr.from_rotvec(Rr.random(random_state=rng).as_rotvec()).as_matrix()
    t=np.array([rng.normal(0,.05),rng.normal(0,.05),rng.uniform(.2,.8)])
    q=(R@obj.T).T+t; u=(K@q.T).T; uv=u[:,:2]/u[:,2:3]
    au=np.linalg.lstsq(A,uv[:,0]-320,rcond=None)[0]; av=np.linalg.lstsq(A,uv[:,1]-240,rcond=None)[0]
    C=np.array([[au[0],au[1]],[av[0],av[1]]]); B=C/np.linalg.svd(C,compute_uv=False)[0]
    a2=1-B[0,0]**2-B[0,1]**2; b=B[0,0]*B[1,0]+B[0,1]*B[1,1]; rhs=1-B[1,0]**2-B[1,1]**2
    gaps.append(abs(rhs-b*b/a2) if a2>0 else np.nan); al.append(a2)
gaps=np.array(gaps); al=np.array(al); print('n',len(gaps),'nan',np.isnan(gaps).sum(),'maxgap',np.nanmax(gaps),'median',np.nanmedian(gaps),'frac<1e-8',np.mean(gaps<1e-8),'alpha2 min',np.nanmin(al),'negative alpha2',np.sum(al<0))