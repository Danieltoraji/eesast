import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def refine(rv,tv,uv):
    r=np.array(rv,dtype=np.float64).reshape(3,1).copy(); t=np.array(tv,dtype=np.float64).reshape(3,1).copy()
    r,t=cv2.solvePnPRefineLM(P4,uv,K,None,r,t); return r.ravel()
th,d=2.0,1.2; Rt=rx(th); uv0=proj(Rt,np.array([0.,0.,d])); rng=np.random.default_rng(9001)
xs=[]
for k in range(200):
    uv=uv0+rng.normal(0,0.4,size=uv0.shape)
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    a=refine(rvs[0],tvs[0],uv); b=refine(rvs[1],tvs[1],uv)
    xs.append((np.degrees(a[0]),np.degrees(b[0]),np.degrees(a[1]),np.degrees(b[1])))
xs=np.array(xs)
print('median rvec x deg: M0 %.2f M1 %.2f; truth 2.0'%(np.median(xs[:,0]),np.median(xs[:,1])))
print('quantiles M0',np.round(np.quantile(xs[:,0],[.1,.5,.9]),1),'M1',np.round(np.quantile(xs[:,1],[.1,.5,.9]),1))
print('fraction M0<2<M1 (straddle): %.2f'%np.mean((xs[:,0]<2)<(xs[:,1]<2)).__float__() if False else '')
print('straddle frac %.2f'%np.mean((xs[:,0]-2)*(xs[:,1]-2)<0))
