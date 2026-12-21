import numpy as np, cv2, math
from scipy.optimize import least_squares
f=800.0; L=0.025; K=np.array([[f,0,320.0],[0,f,240.0],[0,0,1.0]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def rms(R,t,uv):
    return float(np.sqrt(np.mean((proj(R,t)-uv).ravel()**2)))
def angle(Ra,Rb):
    w,_=cv2.Rodrigues(Ra.T@Rb); return float(np.degrees(np.linalg.norm(w.ravel())))
def setup(th,d):
    Rt=Rx(th); tt=np.array([0.,0.,d]); uv=proj(Rt,tt)
    for sc in [1.0,10.0,0.1,100.0]:
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj*sc,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if len(rvs)==2 and all(np.isfinite(np.ravel(e)[0]) for e in errs): break
    cs=[]
    for i in range(2):
        R,_=cv2.Rodrigues(rvs[i].reshape(3)); cs.append((R,tvs[i].ravel()/sc))
    cs.sort(key=lambda c: angle(c[0],Rt))
    return uv,Rt,tt,cs
def lm_Rt(x0,uv):
    def fun(x):
        R,_=cv2.Rodrigues(x[:3]); return (proj(R,x[3:])-uv).ravel()
    res=least_squares(fun,x0,method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=40000)
    R,_=cv2.Rodrigues(res.x[:3]); return R,res.x[3:],math.sqrt(np.mean(res.fun**2))
def t_opt(R,uv,init):
    res=least_squares(lambda t:(proj(R,t)-uv).ravel(),init,method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=20000)
    return res.x, math.sqrt(np.mean(res.fun**2))
print('theta=20 profile')
for d in [0.30,0.40,0.60,0.80,1.00,1.20]:
    uv,Rt,tt,cs=setup(20.0,d)
    m=[]
    for (R0,t0) in cs:
        Rm,tm,rm=lm_Rt(np.r_[cv2.Rodrigues(R0)[0].ravel(),t0],uv); m.append((Rm,tm,rm))
    m.sort(key=lambda z:z[2]); R2,t2,gmin=m[-1]
    wd=cv2.Rodrigues(R2@Rt.T)[0].ravel()
    ss=np.linspace(0,1,51); curve=[]; tmids=None
    for s in ss:
        Rs=cv2.Rodrigues(s*wd)[0]@Rt
        t_res,rr=t_opt(Rs,uv,(1-s)*tt+s*t2)
        curve.append(rr)
        if abs(s-0.5)<1e-9: tmids=t_res
    curve=np.array(curve)
    print(f'd={d:.2f} gmin={gmin:.4f} 坎={curve.max():.4f} at s={ss[np.argmax(curve)]:.2f} mid_dt_cm={np.linalg.norm(tmids-tt)*100:.3f} angleM2={angle(R2,Rt):.3f}')
    print('   curve every5:', np.round(curve[::5],3))