import numpy as np, cv2, time, collections
rng=np.random.default_rng(20261221)
K=np.array([[800.,0,320.],[0,800.,240.],[0,0,1.]])
L=0.025
P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
def rx(t):
    a=np.deg2rad(t); c=np.cos(a); s=np.sin(a)
    return np.array([[1.,0,0],[0,c,-s],[0,s,c]])
def project(R,t):
    q=(R@P.T).T+t; uv=(K@q.T).T; return uv[:,:2]/uv[:,2:3],q[:,2]
def rv2R(rv): return cv2.Rodrigues(np.asarray(rv,dtype=np.float64).reshape(3,1))[0]
def rotang(Ra,Rb): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0])))
def rms(R,t,uv):
    p,_=project(R,t); return float(np.sqrt(np.mean((p-uv)**2)))
def refine(R,t,uv):
    rv=cv2.Rodrigues(R)[0]; tv=np.asarray(t,dtype=np.float64).reshape(3,1).copy()
    rv,tv=cv2.solvePnPRefineLM(P,uv,K,None,rv.copy(),tv.copy())
    return cv2.Rodrigues(rv)[0], tv.ravel(), rms(cv2.Rodrigues(rv)[0],tv.ravel(),uv)
def cand_robust(uv):
    for scale in (1.0,100.,10.,0.1,0.01,1000):
      for flag in (cv2.SOLVEPNP_IPPE_SQUARE,cv2.SOLVEPNP_IPPE):
        try: n,rs,ts,es=cv2.solvePnPGeneric(P*scale,uv,K,None,flags=flag)
        except cv2.error: continue
        if n!=2: continue
        R=[rv2R(r) for r in rs]; t=[np.asarray(x).ravel()/scale for x in ts]; e=[float(np.ravel(x)[0]) for x in es]
        if all(np.isfinite(Ri).all() and np.isfinite(ti).all() and np.isfinite(ei) for Ri,ti,ei in zip(R,t,e)): return R,t,e
    return None
for th,d in [(2.,1.2),(10.,1.2),(20.,1.2),(10.,0.8),(10.,0.5),(20.,0.4),(25.,.4),(2.,.3),(20.,.3)]:
    R0=rx(th); t0=np.array([0,0,d]); uv0,_=project(R0,t0)
    CR,ct,ce=cand_robust(uv0)
    print('\nCASE',th,d,'cand0 err',ce[0],'cand1',ce[1],'rot diff',rotang(CR[0],CR[1]))
    # choose closest to truth candidate as true branch
    ctc=[rotang(R,R0) for R in CR]; print(' cand rot close truth',ctc)
    N=200; sig=.4; out=[]
    for k in range(N):
        uv=uv0+rng.normal(0,sig,uv0.shape)
        ret,rvd,tvd=cv2.solvePnP(P,uv,K,None); Rd=rv2R(rvd); td=np.asarray(tvd).ravel(); ad=rotang(Rd,R0)
        cc=cand_robust(uv)
        if cc is None: out.append((ad,np.nan,np.nan,np.nan)); continue
        cR,ct_,ce_=cc
        # smaller err candidate is truth-nearer?
        good=int(np.argmin([rotang(R,R0) for R in cR])); flip=int(ce_[1-good]<ce_[good])
        # default basin: compute distance to M from true candidate, refine both
        out.append((ad,flip,ce_[0],ce_[1],good))
    arr=np.array(out); print(' default rot err q',np.nanpercentile(arr[:,0],[0,50,90,95,99,100]),'>15:',int((arr[:,0]>15).sum()),'N',N)
    print(' IPPE pwrong',np.nanmean(arr[:,1]),'count',int(np.nansum(arr[:,1])),'default wrong',int((arr[:,0]>15).sum()))
    # joint
    both=int(((arr[:,0]>15)&(arr[:,1]==1)).sum()); onlydef=int(((arr[:,0]>15)&(arr[:,1]==0)).sum()); onlyippe=int(((arr[:,0]<=15)&(arr[:,1]==1)).sum())
    print(' both',both,'only default wrong',onlydef,'only ippe flip',onlyippe)