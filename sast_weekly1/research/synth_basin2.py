import numpy as np, cv2, collections
rng=np.random.default_rng(20261222)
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
print('theta d N  same  defaultWrong  pwrong(smallerErrfar)  defaultNearC0  defaultNearGoodMin  crosstab')
for th,d in [(2.,1.2),(5.,1.2),(10.,1.2),(15.,1.2),(20.,1.2),(30.,1.2),(10.,.8),(10.,.5),(20.,.5),(20.,.4),(25.,.4)]:
    R0=rx(th); t0=np.array([0,0,d]); uv0,_=project(R0,t0); N=150; sig=.4
    cat=collections.Counter(); pwrong=0; dw=0; same=0; nearC0=0; nearGood=0
    for k in range(N):
        uv=uv0+rng.normal(0,sig,uv0.shape)
        ret,rvd,tvd=cv2.solvePnP(P,uv,K,None); Rd=rv2R(rvd); td=np.asarray(tvd).ravel()
        cR,ct,ce=cand_robust(uv)
        goodc=int(np.argmin([rotang(R,R0) for R in cR])); badc=1-goodc
        pw=ce[badc] < ce[goodc]; pwrong+=pw
        MR=[]; Me=[]
        for R,t in zip(cR,ct):
            R2,_,e2=refine(R,t,uv); MR.append(R2); Me.append(e2)
        sep=rotang(MR[0],MR[1])
        # good min by rot distance to truth
        gmin=int(np.argmin([rotang(MR[0],R0),rotang(MR[1],R0)]))
        ag=rotang(MR[gmin],R0); ab=rotang(MR[1-gmin],R0)
        if sep<1.0:
            same+=1; w=False
        else:
            # default basin membership by nearer rotation to good vs bad min
            w=rotang(Rd,MR[1-gmin]) < rotang(Rd,MR[gmin]); dw+=w
        if w: cat['dw_'+str(int(pw))]+=1
        if rotang(Rd,MR[0])<1.0: nearC0+=1
        if rotang(Rd,MR[gmin])<1.0: nearGood+=1
    print(f'{th:4.0f} {d:4.1f} {N:3d} {same:4d} {dw:4d} {pwrong:4d} {nearC0:4d} {nearGood:4d} {dict(cat)}')