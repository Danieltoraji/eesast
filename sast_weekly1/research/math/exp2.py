import numpy as np, cv2, math
from scipy.optimize import least_squares
np.set_printoptions(precision=10, suppress=True, linewidth=220)
f=800.0; cu=320.0; cv=240.0; L=0.025; K=np.array([[f,0,cu],[0,f,cv],[0,0,1.0]])
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t,P):
    q=(R@P.T).T+t; z=q[:,2:3]; uv=(K@q.T).T; return uv[:,:2]/z
def rms8(R,t,uv,P):
    r=(proj(R,t,P)-uv).ravel(); return float(np.sqrt(np.mean(r*r))), r
d=0.4; th=25.0
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
Rt=Rx(th); tt=np.array([0.,0.,d])
uv=proj(Rt,tt,obj)
ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
R1,_=cv2.Rodrigues(rvs[0].reshape(3)); R2,_=cv2.Rodrigues(rvs[1].reshape(3)); t1=tvs[0].ravel(); t2=tvs[1].ravel()
print('errs',errs.ravel())
for i,(R,t) in enumerate([(R1,t1),(R2,t2)]):
    rm,rr=rms8(R,t,uv,obj); print(i,'rms8',rm,'errs',np.ravel(errs)[i])
# Gradient at C2 w.r.t left perturbation (dw, dt): R=exp(dw) R2, t=t2+dt
def resid_wt(x, R0, t0):
    dw=x[:3]; dt=x[3:]; R,_=cv2.Rodrigues(dw); return (proj(R@R0,t0+dt,obj)-uv).ravel()
r0=resid_wt(np.zeros(6),R2,t2)
J=np.zeros((8,6)); h=1e-7
for k in range(6):
    e=np.zeros(6); e[k]=h/2; J[:,k]=(resid_wt(e,R2,t2)-resid_wt(-e,R2,t2))/h
g=2*J.T@r0
print('||grad E|| (E=sum r2) at C2:',np.linalg.norm(g)); print('grad',g)
print('||grad half||:',np.linalg.norm(J.T@r0))
print('eig JtJ at C2',np.linalg.eigvalsh(J.T@J))
# LM from C2 via scipy in (rvec,t)
def fun(x):
    R,_=cv2.Rodrigues(x[:3]); return (proj(R,x[3:],obj)-uv).ravel()
x0=np.r_[rvs[1].ravel(),t2]
res=least_squares(fun,x0,method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=100000)
R2m,_=cv2.Rodrigues(res.x[:3]); t2m=res.x[3:]
print('LM success',res.success,res.message,'nfev',res.nfev)
print('M2 rvec deg',np.degrees(res.x[:3]),'t mm',t2m*1000)
print('M2 rms8',math.sqrt(np.mean(res.fun**2)),'SSE',np.sum(res.fun**2))
tr=np.trace(R2m@Rt.T); ang=math.degrees(math.acos(np.clip((tr-1)/2,-1,1))); print('angle to truth deg',ang)
print('dt mm',((t2m-tt)*1000),'norm',np.linalg.norm(t2m-tt)*1000)
o2m=-R2m.T@t2m; o1m=-Rt.T@tt; print('do m',np.linalg.norm(o2m-o1m),'o2',o2m)
print('M2 R'); print(R2m)
# LM from C1 and from truth
for name,xs in [('C1',np.r_[rvs[0].ravel(),t1]),('truth',np.r_[cv2.Rodrigues(Rt)[0].ravel(),tt])]:
    res2=least_squares(fun,xs,method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=100000)
    print(name,'->rms',math.sqrt(np.mean(res2.fun**2)),'rvec',np.degrees(res2.x[:3]),'t mm',res2.x[3:]*1000)
# cv2 refineLM
for name,rv,tv in [('C1',rvs[0].copy(),tvs[0].copy()),('C2',rvs[1].copy(),tvs[1].copy())]:
    rv2=rv.copy(); tv2=tv.copy(); rr=cv2.solvePnPRefineLM(obj,uv,K,None,rv2,tv2)
    R3,_=cv2.Rodrigues(rv2); print('cv2.refineLM',name,'rvec deg',np.degrees(rv2.ravel()),'t mm',tv2.ravel()*1000,'rms',rms8(R3,tv2.ravel(),uv,obj)[0])