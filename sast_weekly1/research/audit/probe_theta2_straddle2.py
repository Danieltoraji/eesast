import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def refine(rv,tv,uv):
    r=np.array(rv,dtype=np.float64).reshape(3,1).copy(); t=np.array(tv,dtype=np.float64).reshape(3,1).copy()
    r,t=cv2.solvePnPRefineLM(P4,uv,K,None,r,t); return cv2.Rodrigues(r)[0]
th,d=2.0,1.2; Rt=rx(th); uv0=proj(Rt,np.array([0.,0.,d])); rng=np.random.default_rng(9001)
D=[]
for k in range(200):
    uv=uv0+rng.normal(0,0.4,size=uv0.shape)
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    R0=refine(rvs[0],tvs[0],uv); R1=refine(rvs[1],tvs[1],uv)
    d0=cv2.Rodrigues(Rt.T@R0)[0].ravel(); d1=cv2.Rodrigues(Rt.T@R1)[0].ravel()
    D.append(np.concatenate([d0,d1]))
D=np.array(D)
print('d0 xyz median',np.round(np.median(D[:,:3],axis=0),2),'d1',np.round(np.median(D[:,3:],axis=0),2))
print('d0 xyz q10/q90',np.round(np.quantile(D[:,:3],[.1,.9],axis=0),1))
cos=np.sum(D[:,:3]*D[:,3:],axis=1)/(np.linalg.norm(D[:,:3],axis=1)*np.linalg.norm(D[:,3:],axis=1)+1e-12)
print('cos between d0,d1 median %.2f frac negative %.2f'%(np.median(cos),np.mean(cos<0)))
print('norm d0 median %.1f d1 %.1f'%(np.median(np.linalg.norm(D[:,:3],axis=1)),np.median(np.linalg.norm(D[:,3:],axis=1))))
