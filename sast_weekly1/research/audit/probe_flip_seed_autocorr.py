import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def rot_angle(Ra,Rb): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0].ravel())))
th,d=10.0,1.2; Rt=rx(th); uv0=proj(Rt,np.array([0.,0.,d]))
rng=np.random.default_rng(20261222); F=[]
for k in range(5000):
    uv=uv0+rng.normal(0,0.4,size=uv0.shape)
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    a=[rot_angle(cv2.Rodrigues(np.asarray(r).reshape(3))[0],Rt) for r in rvs]
    F.append(int(a[1]<a[0]))
F=np.array(F)
print('total',F.mean())
for i in range(10): print(i,F[i*500:(i+1)*500].mean(),end=' | ')
print()
print('lag1 corr',np.corrcoef(F[:-1],F[1:])[0,1].round(4),'lag2',np.corrcoef(F[:-2],F[2:])[0,1].round(4))
print('first 1000',F[:1000].mean(),'next',F[1000:].mean())
print('5 other seeds first1000:')
for s in [9000,9001,9002,11111,1000]:
    rr=np.random.default_rng(s); g=[]
    for k in range(1000):
        uv=uv0+rr.normal(0,0.4,size=uv0.shape); ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        a=[rot_angle(cv2.Rodrigues(np.asarray(r).reshape(3))[0],Rt) for r in rvs]; g.append(int(a[1]<a[0]))
    print(s,np.mean(g))
