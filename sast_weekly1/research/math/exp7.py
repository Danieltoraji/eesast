import numpy as np, cv2, math
from scipy.optimize import least_squares
np.set_printoptions(precision=8, suppress=True, linewidth=220)
f=800.0; L=0.025; K=np.array([[f,0,320.0],[0,f,240.0],[0,0,1.0]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def angle(Ra,Rb):
    w,_=cv2.Rodrigues(Ra.T@Rb); return float(np.degrees(np.linalg.norm(w.ravel())))
def cands_from(uv):
    for sc in [1.0,10.0,0.1,100.0,1000.0]:
        try: ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj*sc,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        except cv2.error: continue
        if len(rvs)!=2: continue
        es=np.array([float(np.ravel(e)[0]) for e in errs]);
        if not np.all(np.isfinite(es)): continue
        Rs=[cv2.Rodrigues(r.reshape(3))[0] for r in rvs]; ts=[t.ravel()/sc for t in tvs]
        if not all(np.isfinite(R).all() and np.isfinite(t).all() for R,t in zip(Rs,ts)): continue
        return Rs,ts,es
    return None
def lm(R0,t0,uv):
    def fun(x):
        R,_=cv2.Rodrigues(x[:3]); return (proj(R,x[3:])-uv).ravel()
    try:
        res=least_squares(fun,np.r_[cv2.Rodrigues(R0)[0].ravel(),t0],method='lm',xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=8000)
    except Exception: return None
    R,_=cv2.Rodrigues(res.x[:3]); return R,res.x[3:],math.sqrt(np.mean(res.fun**2))
# theta_c at d=1.2
def exists(th):
    uv=proj(Rx(th),np.array([0.,0.,1.2])); r=cands_from(uv); Rs,ts,es=r[0],r[1],r[2]
    order=sorted(range(2),key=lambda i:angle(Rs[i],Rx(th)))
    out=lm(Rs[order[1]],ts[order[1]],uv)
    return angle(out[0],Rx(th))>0.5
lo,hi=2.0,5.0
for _ in range(20):
    mid=(lo+hi)/2
    if exists(mid): hi=mid
    else: lo=mid
print('theta_c at d=1.2 ~', (lo+hi)/2 ,'deg; exists at 5:',exists(5.0),' at2:',exists(2.0))
# noisy MC at theta=2,d=1.2
rng=np.random.default_rng(424242); sigma=0.4; d=1.2; th=2.0
Rt=Rx(th); tt=np.array([0.,0.,d]); uv0=proj(Rt,tt)
N=400; flip=0; skip=0; tie=0; samebasin=0; wb_far=0; angs=[]; ds=[]
for k in range(N):
    uv=uv0+rng.normal(0,sigma,size=uv0.shape)
    r=cands_from(uv)
    if r is None: skip+=1; continue
    Rs,ts,es=r
    angs_k=[angle(R,Rt) for R in Rs]; good=int(np.argmin(angs_k)); bad=1-good
    if abs(es[good]-es[bad])<=1e-12: tie+=1; continue
    if es[good]>es[bad]: flip+=1
    o1=lm(Rs[0],ts[0],uv); o2=lm(Rs[1],ts[1],uv)
    if o1 is not None and o2 is not None:
        a=angle(o1[0],o2[0]); dd=np.linalg.norm(-o1[0].T@o1[1]+o2[0].T@o2[1]); angs.append(a); ds.append(dd)
        if a<0.5: samebasin+=1
        if a>=0.5: print('  trial',k,'two basins:',a,dd)
    if es[good]>es[bad]:
        o=lm(Rs[good],ts[good],uv)
        if o is not None: wb_far+= (angle(o[0],Rt)>1.0)
print('N',N,'skip',skip,'tie',tie,'flip/(N-skip-tie)',flip/(N-skip-tie),'flip',flip)
print('LM from all cands: same basin',samebasin,'of',len(angs),' max diff deg',max(angs) if angs else None,'max do',max(ds) if ds else None)
print('after LM from RMS-good candidate: far from truth count',wb_far)
# also theta=20,d=1.2 for contrast, same MC N=200 (cheap)
th=20.0; Rt=Rx(th); uv0=proj(Rt,tt); rng=np.random.default_rng(434343); N=200; flip=0; tie=0; skip=0; diffbas=0; far=0
for k in range(N):
    uv=uv0+rng.normal(0,sigma,size=uv0.shape); r=cands_from(uv)
    if r is None: skip+=1; continue
    Rs,ts,es=r; aa=[angle(R,Rt) for R in Rs]; good=int(np.argmin(aa)); bad=1-good
    if abs(es[good]-es[bad])<=1e-12: tie+=1; continue
    if es[good]>es[bad]: flip+=1
    o1=lm(Rs[0],ts[0],uv); o2=lm(Rs[1],ts[1],uv)
    if o1 is not None and o2 is not None and angle(o1[0],o2[0])>=0.5: diffbas+=1
    o=lm(Rs[good],ts[good],uv)
    if o is not None and angle(o[0],Rt)>1.0: far+=1
print('theta20 d1.2: N',N,'flip',flip,'flip/N',flip/(N-skip-tie),'tie',tie,'skip',skip,'LM two-basin',diffbas,'LM-from-good far',far)