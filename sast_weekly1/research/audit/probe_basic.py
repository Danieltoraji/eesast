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
def info(tag,rv,tv,uv,Rt,tt):
    R,_=cv2.Rodrigues(np.asarray(rv).reshape(3)); t=np.asarray(tv).ravel()
    print(f'{tag:24s} RMS={rms(R,t,uv):10.6f} rot_err={rot_angle(R,Rt):8.3f} t={np.round(t,6)} |dt|={np.linalg.norm(t-tt)*1000:8.4f} mm')
    return R,t
for th,d in [(25.0,0.4),(20.0,0.6),(10.0,0.8),(10.0,1.2),(2.0,1.2)]:
    Rt=rx(th); tt=np.array([0.0,0.0,d]); uv=proj(Rt,tt)
    print('==== theta',th,'d',d)
    ok,rv,tv=cv2.solvePnP(P4,uv,K,None)
    Rdef,tdef=info('default solvePnP',rv,tv,uv,Rt,tt)
    for flag,name in [(cv2.SOLVEPNP_IPPE_SQUARE,'IPPE_SQUARE'),(cv2.SOLVEPNP_IPPE,'IPPE')]:
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=flag)
        print(name,'n=',len(rvs),'errs=',np.ravel(errs))
        for i in range(len(rvs)): info(f'  {name} C{i+1}',rvs[i],tvs[i],uv,Rt,tt)
        # refine both with LM
        for i in range(len(rvs)):
            rv2=np.array(rvs[i],dtype=np.float64).reshape(3,1).copy(); tv2=np.array(tvs[i],dtype=np.float64).reshape(3,1).copy()
            rv2,tv2=cv2.solvePnPRefineLM(P4,uv,K,None,rv2,tv2)
            info(f'  {name} LM C{i+1}',rv2,tv2,uv,Rt,tt)
        break
print('default reload ',(lambda: None)())
print('default tuple len ok')
