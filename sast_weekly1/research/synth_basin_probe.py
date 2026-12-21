import numpy as np, cv2, collections
rng=np.random.default_rng(777)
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
for th,d in [(10.,1.2),(20.,1.2),(2.,1.2)]:
    R0=rx(th); t0=np.array([0,0,d]); uv0,_=project(R0,t0); N=200; sig=.4
    cats=collections.Counter(); diffs=[]; difftruth=[]; pwrong=0; fail=0; examples=[]
    for k in range(N):
        uv=uv0+rng.normal(0,sig,uv0.shape)
        ret,rvd,tvd=cv2.solvePnP(P,uv,K,None); Rd=rv2R(rvd); td=np.asarray(tvd).ravel(); ad=rotang(Rd,R0); ed=rms(Rd,td,uv)
        cc=cand_robust(uv); cR,ct,ce=cc
        good=int(np.argmin([rotang(R,R0) for R in cR])); bad=1-good
        if ce[bad] < ce[good]: pwrong+=1
        MR=[]; Mt=[]; Me=[]
        for R,t in zip(cR,ct):
            R2,t2,e2=refine(R,t,uv); MR.append(R2); Mt.append(t2); Me.append(e2)
        # which refined basin is default near?
        a0=rotang(Rd,MR[0]); a1=rotang(Rd,MR[1])
        dmin=min(a0,a1)
        # whether refinements distinct
        distinct=rotang(MR[0],MR[1])>1.0
        if not distinct: cats['refines_same']+=1
        else: cats['refines_distinct']+=1
        if dmin<1.0: cats['default_near_refined']+=1; cats['near_'+str(int(np.argmin([a0,a1]))+1)]+=1
        else:
            cats['default_not_near_refined']+=1
            if len(examples)<3: examples.append((k,ad,a0,a1,ed,Me,ce,rotang(MR[0],MR[1]),rotang(R0,MR[0]),rotang(R0,MR[1])))
        diffs.append((rotang(MR[0],MR[1]),ad,ed,Me[0],Me[1],ce[0],ce[1],a0,a1))
        # default wrong if it is nearer to the min whose truth error is larger? risky
    A=np.array(diffs)
    print('\nCASE theta,d',th,d,'N',N,'pwrong IPPE',pwrong/N,'cats',dict(cats))
    print(' refines distinct median sep',np.median(A[:,0]),'default-refined min angle med',np.median(np.minimum(A[:,7],A[:,8])),'q90',np.percentile(np.minimum(A[:,7],A[:,8]),90))
    print(' default rot err median/90/max',np.median(A[:,1]),np.percentile(A[:,1],90),A[:,1].max())
    print(' ad mean conditional near M',np.mean(A[A[:,7]<A[:,8],1]) if np.any(A[:,7]<A[:,8]) else None)
    print(' # default closer to refined from C1 than C0', int(np.sum(A[:,8]<A[:,7])))
    print(' # default close to any refined <1', int(np.sum(np.minimum(A[:,7],A[:,8])<1)))
    print(' # default rot err>theta',int(np.sum(A[:,1]>th)))
    print(' examples not near refined:')
    for e in examples: print('   ',e)