import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def rot_angle(Ra,Rb): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0].ravel())))
th,d=10.0,1.2
for seed in [9000,9001,9002,20261222,11111]:
    rng=np.random.default_rng(seed); Rt=rx(th); uv0=proj(Rt,np.array([0.,0.,d]))
    N=1000; flip=0; nan=0; flipf=0; nf=0
    for k in range(N):
        uv=uv0+rng.normal(0,0.4,size=uv0.shape)
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); errs=np.ravel(errs)
        fin=np.isfinite(errs).all() and all(np.isfinite(np.asarray(r)).all() for r in rvs) and all(np.isfinite(np.asarray(t)).all() for t in tvs)
        if not fin: nan+=1; continue
        nf+=1
        a=[rot_angle(cv2.Rodrigues(np.asarray(r).reshape(3))[0],Rt) for r in rvs]
        flipf+=int(a[1]<a[0])
    print('seed',seed,'N',N,'nonfinite',nan,'flip among finite %.3f'%(flipf/max(nf,1)),'raw flip %.3f'%(flipf/N))
