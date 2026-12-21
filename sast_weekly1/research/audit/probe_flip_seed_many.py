import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def rot_angle(Ra,Rb): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0].ravel())))
th,d=10.0,1.2; Rt=rx(th); uv0=proj(Rt,np.array([0.,0.,d]))
rates=[]; means=[]
for seed in range(1000,1010):
    rng=np.random.default_rng(seed); flip=0; mn=[]
    for k in range(1000):
        n=rng.normal(0,0.4,size=uv0.shape); uv=uv0+n; mn.append(n.mean())
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        a=[rot_angle(cv2.Rodrigues(np.asarray(r).reshape(3))[0],Rt) for r in rvs]
        flip+=int(a[1]<a[0])
    rates.append(flip/1000); means.append(np.mean(mn))
    print(seed,'flip %.3f'%(flip/1000),'mean noise %.5f'%np.mean(mn))
print('rates mean %.3f std %.3f (binomial .0155)'%(np.mean(rates),np.std(rates)))
print('corr rate vs mean noise',np.corrcoef(rates,means)[0,1])
