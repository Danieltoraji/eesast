import numpy as np, cv2, math
from scipy.optimize import least_squares
f=800.0; L=0.025; K=np.array([[f,0,320.0],[0,f,240.0],[0,0,1.0]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def angle(Ra,Rb):
    w,_=cv2.Rodrigues(Ra.T@Rb); return float(np.degrees(np.linalg.norm(w.ravel())))
def setup(th,d):
    Rt=Rx(th); tt=np.array([0.,0.,d]); uv=proj(Rt,tt)
    got=None
    for sc in [1.0,10.0,0.1,100.0]:
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj*sc,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if len(rvs)==2 and all(np.isfinite(np.ravel(e)[0]) for e in errs) and all(np.isfinite(r).all() for r in rvs):
            got=(rvs,tvs,errs,sc); break
    if got is None: raise RuntimeError('no candidates')
    rvs,tvs,errs,sc=got
    cs=[]
    for i in range(2):
        R,_=cv2.Rodrigues(rvs[i].reshape(3)); cs.append((R,tvs[i].ravel()/sc,float(np.ravel(errs)[i])))
    cs.sort(key=lambda c: angle(c[0],Rt))
    return uv,Rt,tt,cs
def lm_from(R0,t0,uv):
    def fun(x):
        R,_=cv2.Rodrigues(x[:3]); return (proj(R,x[3:])-uv).ravel()
    res=least_squares(fun,np.r_[cv2.Rodrigues(R0)[0].ravel(),t0],method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=20000)
    R,_=cv2.Rodrigues(res.x[:3]); return R,res.x[3:],math.sqrt(np.mean(res.fun**2))
def has_m2(th,d,tolang=0.5):
    uv,Rt,tt,cs=setup(th,d); Rm,tm,rm=lm_from(cs[1][0],cs[1][1],uv); a=angle(Rm,Rt); return a>tolang,a,rm
def bisect(f,lo,hi,n=20):
    for _ in range(n):
        mid=(lo+hi)/2
        if f(mid): hi=mid
        else: lo=mid
    return (lo+hi)/2
print('theta=20 d around threshold:')
for d in [0.270,0.272,0.274,0.276,0.278,0.280,0.282,0.285]: print(' ',d,has_m2(20.,d))
print('dc(20) ~',bisect(lambda d: has_m2(20.,d)[0],0.27,0.28,18))
print('theta=25 near threshold:')
for d in [0.21,0.215,0.218,0.220,0.222,0.225,0.23]: print(' ',d,has_m2(25.,d))
print('dc(25) ~',bisect(lambda d: has_m2(25.,d)[0],0.21,0.23,18))
print('d=.4 theta near threshold:')
for th in [13.,13.5,14.,14.1,14.2,14.3,14.5,15.]: print(' ',th,has_m2(th,.4))
print('thc(.4) ~',bisect(lambda th: has_m2(th,.4)[0],14.,15.,18))