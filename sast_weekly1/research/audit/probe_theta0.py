import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
uv=proj(np.eye(3),np.array([0.,0.,0.4]))
ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
print('theta=0 errs',np.ravel(errs)); print('rvec0',np.ravel(rvs[0]),'rvec1',np.ravel(rvs[1])); print('t0',np.ravel(tvs[0]),'t1',np.ravel(tvs[1]))
print('rot between',np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(rvs[0])[0].T@cv2.Rodrigues(rvs[1])[0])[0])))
ok,rvs0,tvs0,errs0=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE)
print('IPPE theta=0 errs',np.ravel(errs0)); print('rvec0',np.ravel(rvs0[0]),'rvec1',np.ravel(rvs0[1]))
