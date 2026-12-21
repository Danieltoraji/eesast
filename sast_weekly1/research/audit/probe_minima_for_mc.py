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
for th,d in [(25.0,0.4),(20.0,1.2),(10.0,0.5),(10.0,0.8),(10.0,1.2),(2.0,1.2),(2.0,0.8)]:
    Rt=rx(th); tt=np.array([0.,0.,d]); uv=proj(Rt,tt)
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    M=[refine(rvs[i],tvs[i],uv) for i in range(2)]
    print('th',th,'d',d,'errs',np.ravel(errs),'M1 err',rot_angle(M[0][0],Rt),'M2 err',rot_angle(M[1][0],Rt),'Msame',rot_angle(M[0][0],M[1][0])<1e-3, 'rms',rms(M[0][0],M[0][1],uv),rms(M[1][0],M[1][1],uv))
