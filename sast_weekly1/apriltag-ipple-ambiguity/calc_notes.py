import numpy as np, cv2
np.set_printoptions(precision=4, suppress=True)
K = np.array([[800.,0,320],[0,800.,240],[0,0,1]])
L=0.1
obj = np.array([[-L, L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
def pose(tilt_deg, d):
    return np.array([np.radians(tilt_deg),0,0]), np.array([0.,0.,d])
def proj(rv,tv,noise=0.0,seed=0):
    p,_=cv2.projectPoints(obj,rv,tv,K,None); p=p.reshape(-1,2)
    if noise>0:
        rng=np.random.default_rng(seed); p=p+rng.normal(0,noise,p.shape)
    return p
def solve(p):
    ok,rv,tv,err=cv2.solvePnPGeneric(obj,p.astype(np.float64),K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return ([np.ravel(x) for x in rv],[np.ravel(x) for x in tv],[float(np.ravel(e)[0]) for e in err])
def rdiff(a,b):
    Ra,_=cv2.Rodrigues(a); Rb,_=cv2.Rodrigues(b); d,_=cv2.Rodrigues(Rb@Ra.T); return np.degrees(np.linalg.norm(d))
print("=== T1: noiseless, tilt 20deg, second-solution error vs distance ===")
print("d(m)\terr1(px)\terr2(px)\trot_diff(deg)\tpos_diff(cm)\tratio")
for d in [0.5,1,2,4,8,16]:
    rv,tv=pose(20,d); p=proj(rv,tv)
    rvs,tvs,errs=solve(p)
    if len(rvs)<2: print(d,"only one solution"); continue
    dd=np.linalg.norm(tvs[1]-tvs[0])*100
    print(f"{d}\t{errs[0]:.4f}\t{errs[1]:.4f}\t{rdiff(rvs[0],rvs[1]):.2f}\t{dd:.2f}\t{errs[0]/errs[1]:.3f}")
print()
print("=== T2: noisy sigma=0.4, tilt 10deg (near frontal), median of 40 ===")
print("d(m)\tambig_med\terr1_med\terr2_med\trot_diff_med")
for d in [1,2,3,4,6,8]:
    ras,ers,seps=[],[],[]
    for s in range(40):
        rv,tv=pose(10,d); p=proj(rv,tv,0.4,s)
        rvs,tvs,errs=solve(p)
        if len(rvs)<2: continue
        ras.append(errs[0]/errs[1]); ers.append(errs[0]); seps.append(rdiff(rvs[0],rvs[1]))
    print(f"{d}\t{np.median(ras):.3f}\t\t{np.median(ers):.3f}\t\t{np.median([e for e in ers]):.3f}\t{np.median(seps):.1f}")
print()
print("=== T3: Jacobian SVD (rotation rad + translation/d dimensionless), tilt 20 ===")
print("d(m)\tsigma_max\tsigma_min\tcond\tsmallest_dir=[wx,wy,wz, tx/d,ty/d,tz/d]")
for d in [1,2,4,8]:
    rv,tv=pose(20,d)
    R,_=cv2.Rodrigues(rv)
    base=proj(rv,tv)
    def resid(params):
        wx,wy,wz=params[:3]; dt=params[3:]*d
        dR,_=cv2.Rodrigues(np.array([wx,wy,wz]))
        p,_=cv2.projectPoints(obj,dR@R,tv+dt,K,None)
        return (p.reshape(-1,2)-base).ravel()
    J=np.zeros((8,6)); eps=1e-7
    for i in range(6):
        e=np.zeros(6); e[i]=eps
        J[:,i]=(resid(e)-resid(-e))/(2*eps)
    U,S,Vt=np.linalg.svd(J)
    v=Vt[-1]
    print(f"{d}\t{S[0]:.2f}\t\t{S[-1]:.3f}\t\t{S[0]/S[-1]:.1f}\t{np.round(v,2)}")
print()
print("=== T4: exactness check noiseless ===")
for d in [1,3,8]:
    rv,tv=pose(20,d); p=proj(rv,tv)
    rvs,tvs,errs=solve(p)
    print(d, "err1", round(errs[0],6), "err2", round(errs[1],4), "angle", round(rdiff(rvs[0],rvs[1]),2))
