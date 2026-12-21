import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def rot_angle(Ra,Rb): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0].ravel())))
th,d=10.0,1.2
for seed in [9002,20261222]:
    rng=np.random.default_rng(seed); Rt=rx(th); uv0=proj(Rt,np.array([0.,0.,d]))
    N=1000; A=[]
    for k in range(N):
        uv=uv0+rng.normal(0,0.4,size=uv0.shape)
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); errs=np.ravel(errs)
        a=[rot_angle(cv2.Rodrigues(np.asarray(r).reshape(3))[0],Rt) for r in rvs]
        A.append(a)
    A=np.array(A)
    print('seed',seed,'quantiles a0',np.round(np.quantile(A[:,0],[0,.25,.5,.75,.9,.99,1]),1))
    print('               a1',np.round(np.quantile(A[:,1],[0,.25,.5,.75,.9,.99,1]),1))
    print('   a1<a0 count',(A[:,1]<A[:,0]).sum(),'mean a0',A[:,0].mean().round(2),'mean a1',A[:,1].mean().round(2),'mean gap',(A[:,1]-A[:,0]).mean().round(2))
    print('   corr(a0,a1)',np.corrcoef(A[:,0],A[:,1])[0,1].round(3),'std a0',A[:,0].std().round(2),'std a1',A[:,1].std().round(2))
    # split-half flip stability
    for h in range(4): print('   quarter',h,(A[h*250:(h+1)*250,1]<A[h*250:(h+1)*250,0]).mean().round(3), end=';')
    print()
