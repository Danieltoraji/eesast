import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def rot_angle(Ra,Rb): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0].ravel())))
th,d,sig=20.0,1.2,0.4; Rt=rx(th); uv0=proj(Rt,np.array([0.,0.,d]))
rng=np.random.default_rng(20261222)
for k in range(16): uv=uv0+rng.normal(0,sig,size=uv0.shape)
print('trial 15 uv saved')
for rep in range(5):
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); errs=np.ravel(errs)
    Rc=[cv2.Rodrigues(np.asarray(r).reshape(3))[0] for r in rvs]
    print('rep',rep,'errs',errs,'crot',[round(rot_angle(R,Rt),3) for R in Rc],'rv0',np.round(np.ravel(rvs[0]),4))
print('npz stored for k=15:', np.load('research/audit/mc_th20_d1.2.npz')['c0rot'][15], np.load('research/audit/mc_th20_d1.2.npz')['c1rot'][15], np.load('research/audit/mc_th20_d1.2.npz')['e0'][15], np.load('research/audit/mc_th20_d1.2.npz')['e1'][15])
