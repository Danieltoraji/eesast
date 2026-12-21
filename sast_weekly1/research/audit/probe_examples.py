import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def rot_angle(Ra,Rb): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0].ravel())))
def rms(R,t,uv):
    q=(R@P4.T).T+t; p=(K@q.T).T; p=p[:,:2]/p[:,2:3]; return float(np.sqrt(np.mean((p-uv)**2)))
def refine(rv,tv,uv):
    r=np.array(rv,dtype=np.float64).reshape(3,1).copy(); t=np.array(tv,dtype=np.float64).reshape(3,1).copy()
    r,t=cv2.solvePnPRefineLM(P4,uv,K,None,r,t); return cv2.Rodrigues(r)[0],t.ravel().copy()
# worked example geometry
Rt=rx(25.0); tt=np.array([0.,0.,0.4]); uv=proj(Rt,tt)
ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
Rs=[cv2.Rodrigues(np.asarray(r).reshape(3))[0] for r in rvs]; ts=[np.asarray(t).ravel() for t in tvs]
print('worked ex: errs',np.ravel(errs))
print('rot diff',rot_angle(Rs[0],Rs[1]),'|dt| mm',np.linalg.norm(ts[0]-ts[1])*1000,'|do| mm',np.linalg.norm(-Rs[0].T@ts[0]+Rs[1].T@ts[1])*1000)
M=[refine(rvs[i],tvs[i],uv) for i in range(2)]
print('M2 vs truth rot',rot_angle(M[1][0],Rt),'o diff mm',np.linalg.norm(-M[1][0].T@M[1][1]+Rt.T@tt)*1000,'|dt| mm',np.linalg.norm(M[1][1]-tt)*1000)
# same seed sample mismatch trials at (20,1.2)
th,d=20.0,1.2; sig=0.4; rng=np.random.default_rng(20261222)
Rt=rx(th); uv0=proj(Rt,np.array([0.,0.,d]))
for k in range(71):
    uv=uv0+rng.normal(0,sig,size=uv0.shape)
    if k in (15,70):
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); errs=np.ravel(errs)
        Rc=[cv2.Rodrigues(np.asarray(r).reshape(3))[0] for r in rvs]
        M=[refine(rvs[i],tvs[i],uv) for i in range(2)]
        okd,rvd,tvd=cv2.solvePnP(P4,uv,K,None); Rd=cv2.Rodrigues(rvd)[0]
        print('trial',k,'errs',errs.round(4),'crot',[round(rot_angle(R,Rt),2) for R in Rc],'mrot',[round(rot_angle(m[0],Rt),2) for m in M],'defrot',round(rot_angle(Rd,Rt),2))
# compare solvePnP IPPE_SQUARE vs generic 0 on noise
uv=uv0+rng.normal(0,sig,size=uv0.shape)
ok,rv_sq,tv_sq=cv2.solvePnP(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
print('solvePnP(IPPE_SQ) == generic rvecs[0]:',np.allclose(rv_sq.ravel(),np.ravel(rvs[0])),np.allclose(tv_sq.ravel(),np.ravel(tvs[0])))
# flips vs default large error summary from npz
for th,d in [(25.0,0.4),(20.0,1.2),(10.0,0.5),(10.0,0.8),(10.0,1.2),(2.0,1.2)]:
    Z=np.load(f'research/audit/mc_th{th:g}_d{d:g}.npz')
    print('th',th,'d',d,'N',len(Z['flip']),'flip %.1f%%'%(100*Z['flip'].mean()),'defrot>2theta %.1f%%'%(100*(Z['defrot']>2*th).mean()),'median defrot %.2f'%np.median(Z['defrot']))