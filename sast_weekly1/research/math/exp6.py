import numpy as np, cv2, math
from scipy.optimize import least_squares
np.set_printoptions(precision=8, suppress=True, linewidth=220)
f=800.0; L=0.025; K=np.array([[f,0,320.0],[0,f,240.0],[0,0,1.0]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def rms(R,t,uv): return float(np.sqrt(np.mean((proj(R,t)-uv).ravel()**2)))
def angle(Ra,Rb):
    w,_=cv2.Rodrigues(Ra.T@Rb); return float(np.degrees(np.linalg.norm(w.ravel())))
def setup(th,d):
    Rt=Rx(th); tt=np.array([0.,0.,d]); uv=proj(Rt,tt)
    got=None
    for sc in [1.0,10.0,0.1,100.0]:
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj*sc,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if len(rvs)==2 and all(np.isfinite(np.ravel(e)[0]) for e in errs): got=(rvs,tvs,errs,sc); break
    rvs,tvs,errs,sc=got; cs=[]
    for i in range(2):
        R,_=cv2.Rodrigues(rvs[i].reshape(3)); cs.append((R,tvs[i].ravel()/sc,float(np.ravel(errs)[i])/1.0))
    cs.sort(key=lambda c: angle(c[0],Rt))
    return uv,Rt,tt,cs
def lm(R0,t0,uv):
    def fun(x):
        R,_=cv2.Rodrigues(x[:3]); return (proj(R,x[3:])-uv).ravel()
    res=least_squares(fun,np.r_[cv2.Rodrigues(R0)[0].ravel(),t0],method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=40000)
    R,_=cv2.Rodrigues(res.x[:3]); return R,res.x[3:],math.sqrt(np.mean(res.fun**2))
print('=== theta=2 d=1.2 ===')
uv,Rt,tt,cs=setup(2.0,1.2)
for i,(R,t,e) in enumerate(cs): print('C',i+1,'rvec deg',np.degrees(cv2.Rodrigues(R)[0].ravel()),'t mm',t*1000,'errs',e,'rms',rms(R,t,uv))
o=[-R.T@t for R,t,e in cs]; print('do m',np.linalg.norm(o[1]-o[0]),'drot',angle(cs[0][0],cs[1][0]))
ms=[]
for i,(R,t,e) in enumerate(cs):
    Rm,tm,rm=lm(R,t,uv); ms.append((Rm,tm,rm)); print('LM from C',i+1,'-> rvec',np.degrees(cv2.Rodrigues(Rm)[0].ravel()),'t mm',tm*1000,'rms',rm,'angle to truth',angle(Rm,Rt),'do',np.linalg.norm(-Rm.T@tm+Rt.T@tt))
print('LM endpoints diff angle',angle(ms[0][0],ms[1][0]),'do',np.linalg.norm(-ms[0][0].T@ms[0][1]+ms[1][0].T@ms[1][1]))
print('=== theta=20 d=1.2 ===')
uv,Rt,tt,cs=setup(20.0,1.2)
for i,(R,t,e) in enumerate(cs): print('C',i+1,'rvec deg',np.degrees(cv2.Rodrigues(R)[0].ravel()),'t mm',t*1000,'errs',e,'rms',rms(R,t,uv))
o=[-R.T@t for R,t,e in cs]; print('do m',np.linalg.norm(o[1]-o[0]),'drot',angle(cs[0][0],cs[1][0]))
ms=[]
for i,(R,t,e) in enumerate(cs):
    Rm,tm,rm=lm(R,t,uv); ms.append((Rm,tm,rm)); print('LM from C',i+1,'-> rvec',np.degrees(cv2.Rodrigues(Rm)[0].ravel()),'t mm',tm*1000,'rms',rm,'angle to truth',angle(Rm,Rt),'do',np.linalg.norm(-Rm.T@tm+Rt.T@tt))
print('LM endpoints diff angle',angle(ms[0][0],ms[1][0]),'do',np.linalg.norm(-ms[0][0].T@ms[0][1]+ms[1][0].T@ms[1][1]))
print('=== theta_c at d=1.2 scan ===')
for th in [2.,5.,10.,15.,20.,25.,30.,35.,40.,45.,50.]:
    uv,Rt,tt,cs=setup(th,1.2); Rm,tm,rm=lm(cs[1][0],cs[1][1],uv); print(th,'-> angle',angle(Rm,Rt),'rms',rm)