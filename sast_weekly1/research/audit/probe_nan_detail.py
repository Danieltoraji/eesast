import cv2, numpy as np
np.set_printoptions(precision=4, suppress=True)
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
for th,d in [(20.0,0.65),(2.0,0.95),(10.0,0.95),(30.0,0.6),(40.0,0.575)]:
    uv=proj(rx(th),np.array([0.,0.,d]))
    print('==== th',th,'d',d)
    for flag,nm in [(cv2.SOLVEPNP_IPPE_SQUARE,'SQ'),(cv2.SOLVEPNP_IPPE,'IPPE')]:
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=flag)
        print(' ',nm,'n',len(rvs),'errs',np.ravel(errs))
        for i in range(len(rvs)): print('   rv',np.ravel(rvs[i]),'tv',np.ravel(tvs[i]))
    for sc in [100.0,10.0,0.1,1000.0]:
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4*sc,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        print('   scale',sc,'errs',np.ravel(errs),'finite',all(np.isfinite(np.asarray(r)).all() for r in rvs))
