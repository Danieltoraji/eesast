import cv2, numpy as np, json
np.set_printoptions(precision=5, suppress=True)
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
def init_homography_init(uv):
    mn = cv2.undistortPoints(uv.reshape(-1,1,2).astype(np.float64), K, None, None, np.eye(3)).reshape(-1,2)
    M = P4.astype(np.float64); Mc=M.mean(axis=0); MM=(M-Mc).T@(M-Mc)
    w,u,vt=np.linalg.svd(MM)
    Rt=vt.copy(); Tt=-Rt@Mc
    if vt[0,2]**2+vt[1,2]**2 < 1e-10: Rt=np.eye(3); Tt=-Mc.copy()
    if np.linalg.det(Rt)<0: Rt=-Rt; Tt=-Tt
    Mxy=M@Rt[:2].T+Tt[:2]
    H,_=cv2.findHomography(Mxy.astype(np.float64), mn.astype(np.float64))
    h1=H[:,0].copy(); h2=H[:,1].copy(); h3=H[:,2].copy()
    h1n=np.linalg.norm(h1); h2n=np.linalg.norm(h2)
    h1/=max(h1n,np.finfo(float).eps); h2/=max(h2n,np.finfo(float).eps)
    tt=h3*(2.0/max(h1n+h2n,np.finfo(float).eps)); h3=np.cross(h1,h2)
    Hh=np.column_stack([h1,h2,h3])
    rv,_=cv2.Rodrigues(Hh); Rorth,_=cv2.Rodrigues(rv)
    tt=tt+Rorth@Tt; Rinit=Rorth@Rt
    return Rinit, tt
def one(theta,d,N=200,sigma=0.4,seed=20261221,do_init=True):
    rng=np.random.default_rng(seed); Rt=rx(theta); tt0=np.array([0.,0.,d]); uv0=proj(Rt,tt0)
    stats=dict(n=N,flip=0,wrong_default=0,tie=0,default_basin_same_as_init=0,
               init_closer_to_err0=0,init_closer_to_truth=0,flip_and_defaultwrong=0,flip_and_defaultright=0,
               noflip_and_defaultwrong=0,noflip_and_defaultright=0,default_equals_lm_from_init=0,
               default_rms_gt_minerr=0, n_both_minima=0, init_angle=[], default_rotangle=[])
    for k in range(N):
        uv=uv0+rng.normal(0,sigma,size=uv0.shape)
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        errs=np.ravel(errs); Rc=[cv2.Rodrigues(np.asarray(r).reshape(3))[0] for r in rvs]; tc=[np.asarray(t).ravel() for t in tvs]
        ang=[rot_angle(R,Rt) for R in Rc]; good=int(np.argmin(ang))
        flip = (good==1)
        M=[refine(rvs[i],tvs[i],uv) for i in range(2)]
        Rm=[m[0] for m in M]; tm=[m[1] for m in M]
        same_min = rot_angle(Rm[0],Rm[1]) < 1e-3
        if not same_min: stats['n_both_minima']+=1
        okd, rvd, tvd = cv2.solvePnP(P4,uv,K,None)
        Rd=cv2.Rodrigues(rvd)[0]; td=tvd.ravel(); ad=rot_angle(Rd,Rt); stats['default_rotangle'].append(ad)
        # default basin: nearest of the two LM minima (if distinct), by rotation
        if same_min: wrong_def=False
        else:
            near = 0 if rot_angle(Rd,Rm[0])<=rot_angle(Rd,Rm[1]) else 1
            wrong_def = (near != good)
        if flip: stats['flip']+=1; stats['flip_and_defaultwrong' if wrong_def else 'flip_and_defaultright']+=1
        else: stats['noflip_and_defaultwrong' if wrong_def else 'noflip_and_defaultright']+=1
        stats['wrong_default']+=int(wrong_def)
        if do_init:
            Ri,ti=init_homography_init(uv)
            a0=rot_angle(Ri,Rc[0]); a1=rot_angle(Ri,Rc[1])
            stats['init_closer_to_err0']+=int(a0<=a1)
            stats['init_closer_to_truth']+=int(good==int(np.argmin([rot_angle(Ri,Rc[0]),rot_angle(Ri,Rc[1])])))
            stats['init_angle'].append(min(a0,a1))
            # compare default to LM from the init
            ri=refine(cv2.Rodrigues(Ri)[0],ti.reshape(3,1),uv)
            stats['default_equals_lm_from_init']+=int(rot_angle(ri[0],Rd)<1e-3)
        stats['default_rms_gt_minerr']+=int(rms(Rd,td,uv)>min(errs)+1e-9)
    out={k:v for k,v in stats.items() if not isinstance(v,list)}
    out['init_angle_med']=float(np.median(stats['init_angle'])) if stats['init_angle'] else None
    out['default_rotangle_med']=float(np.median(stats['default_rotangle']))
    out['default_rotangle_max']=float(np.max(stats['default_rotangle']))
    out['theta']=theta; out['d']=d; out['sigma']=sigma
    return out
pts=[(25.0,0.4),(20.0,1.2),(10.0,0.5),(10.0,0.8),(10.0,1.2),(2.0,1.2),(2.0,0.8)]
allout=[]
for th,d in pts:
    o=one(th,d,N=200,do_init=True)
    allout.append(o); print(o)
json.dump(allout, open('research/audit/probe_default_mc.json','w'), indent=1)
