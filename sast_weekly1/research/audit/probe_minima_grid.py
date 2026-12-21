import cv2, numpy as np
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
def rms(R,t,uv):
    q=(R@P4.T).T+t; p=(K@q.T).T; p=p[:,:2]/p[:,2:3]
    return float(np.sqrt(np.mean((p-uv)**2)))
def refine(rv,tv,uv):
    r=np.array(rv,dtype=np.float64).reshape(3,1).copy(); t=np.array(tv,dtype=np.float64).reshape(3,1).copy()
    r,t=cv2.solvePnPRefineLM(P4,uv,K,None,r,t)
    return cv2.Rodrigues(r)[0], t.ravel().copy()
for th in [10.0,14.0,20.0,25.0]:
  for d in [0.4,0.6,0.8,1.0,1.2]:
    Rt=rx(th); tt=np.array([0.0,0.0,d]); uv=proj(Rt,tt)
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    R1,t1=refine(rvs[0],tvs[0],uv); R2,t2=refine(rvs[1],tvs[1],uv)
    print('th=%4.1f d=%4.2f  errs=%8.4f/%8.4f  LMdiffs: rot=%7.3f |dt|=%7.4f mm  RMS1=%.5f RMS2=%.5f  LM1err=%.3f LM2err=%.3f'%(
      th,d,float(np.ravel(errs)[0]),float(np.ravel(errs)[1]),rot_angle(R1,R2),np.linalg.norm(t1-t2)*1000,rms(R1,t1,uv),rms(R2,t2,uv),rot_angle(R1,Rt),rot_angle(R2,Rt)))
