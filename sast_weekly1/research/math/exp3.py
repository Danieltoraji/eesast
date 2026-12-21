import numpy as np, cv2, math
from scipy.optimize import least_squares
np.set_printoptions(precision=8, suppress=True, linewidth=220)
f=800.0; L=0.025; K=np.array([[f,0,320.0],[0,f,240.0],[0,0,1.0]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t,uv=None,P=obj):
    q=(R@P.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def rms8(R,t,uv,P=obj):
    r=(proj(R,t,P=P)-uv).ravel(); return float(np.sqrt(np.mean(r*r)))
def angle(Ra,Rb):
    w,_=cv2.Rodrigues(Ra.T@Rb); return float(np.degrees(np.linalg.norm(w.ravel())))
def setup(th,d):
    Rt=Rx(th); tt=np.array([0.,0.,d]); uv=proj(Rt,tt)
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    cs=[]
    for i in range(len(rvs)):
        R,_=cv2.Rodrigues(rvs[i].reshape(3)); cs.append((R,tvs[i].ravel(),float(np.ravel(errs)[i])))
    cs.sort(key=lambda c: angle(c[0],Rt))
    return uv,Rt,tt,cs
def lm_from(R0,t0,uv,th,d):
    def fun(x):
        R,_=cv2.Rodrigues(x[:3]); return (proj(R,x[3:])-uv).ravel()
    res=least_squares(fun,np.r_[cv2.Rodrigues(R0)[0].ravel(),t0],method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=20000)
    R,_=cv2.Rodrigues(res.x[:3]); return R,res.x[3:],math.sqrt(np.mean(res.fun**2))
print('=== theta=20 G.3 table ===')
for d in [0.20,0.25,0.30,0.40,0.60,0.80,1.00,1.20]:
    uv,Rt,tt,cs=setup(20.0,d)
    C1,C2=cs[0],cs[1]
    Gc= rms8(*C2[:2],uv)
    Rm,tm,rmsm=lm_from(C2[0],C2[1],uv,20.0,d)
    ang=angle(Rm,Rt)
    ex= ang>0.5
    print(f'd={d:.2f} Gcand={Gc:.4f} C1rms={rms8(*C1[:2],uv):.2e} M2exists={ex} rmsm={rmsm:.4f} ang={ang:.3f} dt_mm={np.linalg.norm(tm-tt)*1000:.3f} do_m={np.linalg.norm(-Rm.T@tm+Rt.T@tt):.4f}')
print()
print('=== G.4 nine cases ===')
for d in [0.20,0.50,1.20]:
    for th in [15.0,30.0,45.0]:
        uv,Rt,tt,cs=setup(th,d)
        (RA,tA,_),(RB,tB,_)=cs
        dt=np.linalg.norm(tB-tA)*1000; do=np.linalg.norm((-RB.T@tB)-(-RA.T@tA))*100; an=angle(RA,RB)
        print(f'd={d:.2f} th={th:4.1f} dt={dt:.3f}mm do={do:.2f}cm rot={an:.6f} 2th={2*th}: rmsA={rms8(RA,tA,uv):.2e} rmsB={rms8(RB,tB,uv):.4f}')
print()
print('=== theta thresholds ===')
for th,dlist in [(20.0,[0.2,0.22,0.24,0.25,0.26,0.27,0.28,0.29,0.30,0.32]),(25.0,[0.18,0.20,0.21,0.22,0.23,0.24,0.25])]:
    for d in dlist:
        uv,Rt,tt,cs=setup(th,d); Rm,tm,rmsm=lm_from(cs[1][0],cs[1][1],uv,th,d); ang=angle(Rm,Rt)
        print(f'th={th} d={d:.3f} angle={ang:.3f} rmsm={rmsm:.4f}')
print('=== d=.4 theta sweep ===')
for th in [10.,12.,13.,14.,14.5,15.,16.,20.,25.]:
    uv,Rt,tt,cs=setup(th,.4); Rm,tm,rmsm=lm_from(cs[1][0],cs[1][1],uv,th,.4); print(f'th={th:.1f} angle={angle(Rm,Rt):.3f} rmsm={rmsm:.4f}')