import cv2, numpy as np
np.set_printoptions(precision=6, suppress=True)
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]])
L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a)
    return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def rot_angle(Ra,Rb):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0].ravel())))
def init_findExtrinsic(P4, uv, K):
    # replicate the planar branch of cv::findExtrinsicCameraParams2 up to the LevMarq call
    mn = cv2.undistortPoints(uv.reshape(-1,1,2).astype(np.float64), K, None, None, np.eye(3)).reshape(-1,2)
    M = P4.astype(np.float64)
    Mc = M.mean(axis=0)
    MM = (M-Mc).T @ (M-Mc)
    w,u,vt = np.linalg.svd(MM)
    print('  svd w',w)
    Rt = vt.copy(); Tt = -Rt @ Mc
    if vt[0,2]**2 + vt[1,2]**2 < 1e-10:
        Rt = np.eye(3); Tt = -Mc.copy()
    if np.linalg.det(Rt) < 0: Rt = -Rt; Tt = -Tt
    Mxy = M @ Rt[:2].T + Tt[:2]
    H, _ = cv2.findHomography(Mxy.astype(np.float64), mn.astype(np.float64))
    print('  H=', H)
    h1=H[:,0].copy(); h2=H[:,1].copy(); h3=H[:,2].copy()
    h1n=np.linalg.norm(h1); h2n=np.linalg.norm(h2)
    h1/=max(h1n,np.finfo(float).eps); h2/=max(h2n,np.finfo(float).eps)
    tt = h3*(2.0/max(h1n+h2n,np.finfo(float).eps))
    h3=np.cross(h1,h2)
    Hh=np.column_stack([h1,h2,h3])
    rv,_=cv2.Rodrigues(Hh); Rorth,_=cv2.Rodrigues(rv)
    tt = tt + Rorth @ Tt
    Rinit = Rorth @ Rt
    rvinit,_=cv2.Rodrigues(Rinit)
    return Rinit, tt, rvinit
for th,d in [(25.0,0.4),(20.0,0.6),(10.0,0.8),(10.0,1.2),(2.0,1.2)]:
    Rt=rx(th); tt=np.array([0.0,0.0,d]); uv=proj(Rt,tt)
    print('==== theta',th,'d',d)
    Rinit,tinit,rvinit=init_findExtrinsic(P4,uv,K)
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    Rc=[]; tc=[]
    for i in range(2):
        R,_=cv2.Rodrigues(np.asarray(rvs[i]).reshape(3)); Rc.append(R); tc.append(np.asarray(tvs[i]).ravel())
    print('  init   rot_err vs truth %.3f deg, |dt|=%.3f mm'%(rot_angle(Rinit,Rt),np.linalg.norm(tinit-tt)*1000))
    print('  init vs IPPE err-sorted C1/C2 rot angles:', ['%.3f'%rot_angle(Rinit,R) for R in Rc])
    print('  init vs IPPE err-sorted C1/C2 |dt| mm:', ['%.4f'%(np.linalg.norm(tinit-t)*1000) for t in tc])
    print('  IPPE errs:', np.ravel(errs))
    ok,rvdef,tvdef=cv2.solvePnP(P4,uv,K,None)
    print('  default vs truth rot err %.3f deg, |dt|=%.4f mm'%(rot_angle(cv2.Rodrigues(rvdef)[0],Rt), np.linalg.norm(tvdef.ravel()-tt)*1000))
    print('  default vs init rot angle %.4f deg, |dt|=%.4f mm'%(rot_angle(cv2.Rodrigues(rvdef)[0],Rinit), np.linalg.norm(tvdef.ravel()-tinit)*1000))