import numpy as np, cv2, math
from scipy.optimize import least_squares
f=800.0; L=0.025; K=np.array([[f,0,320.0],[0,f,240.0],[0,0,1.0]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def angle(Ra,Rb):
    w,_=cv2.Rodrigues(Ra.T@Rb); return float(np.degrees(np.linalg.norm(w.ravel())))
for d in [.28,.29,.30]:
    Rt=Rx(20); tt=np.array([0.,0.,d]); uv=proj(Rt,tt)
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    print('d',d,'ok',ok,'n',len(rvs),'errs',np.ravel(errs))
    for i in range(len(rvs)): print('  rv',rvs[i].ravel(),'tv',tvs[i].ravel())
    for sc in [1.0,100.0,10.0,0.1,0.01,1000.0]:
        ok2,rvs2,tvs2,errs2=cv2.solvePnPGeneric(obj*sc,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        print('  scale',sc,'ok',ok2,'n',len(rvs2),'errs',np.ravel(errs2),'rv1',rvs2[1].ravel() if len(rvs2)>1 else None)