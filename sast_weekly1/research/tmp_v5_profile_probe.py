import numpy as np, cv2, math
from scipy.optimize import least_squares
f=800.; L=.025; K=np.array([[f,0,320.],[0,f,240.],[0,0,1.]]); P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(t):
 a=np.deg2rad(t); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
 q=(R@P.T).T+t; return (K@q.T).T[:,:2]/q[:,2:3]
def rms(R,t,uv): return float(np.sqrt(np.mean((proj(R,t)-uv)**2)))
def best_at(o, uv, starts_R=None):
 # optimize 3D rvec, t=-R o
 def res(rv):
  R=cv2.Rodrigues(rv.reshape(3,1))[0]; t=-R@o; return (proj(R,t)-uv).ravel()
 best=None
 for s in starts_R:
  rv,_=cv2.Rodrigues(s); x0=rv.ravel().copy()
  ls=least_squares(res,x0,method='lm',xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=500)
  val=float(np.sqrt(np.mean(ls.fun**2))); 
  if best is None or val<best[0]: best=(val,cv2.Rodrigues(ls.x)[0])
 return best
th=10.; d=.25; R0=Rx(th); t0=np.array([0,0,d]); uv=proj(R0,t0); ot=-R0.T@t0
print('true',ot,'rms',rms(R0,t0,uv))
starts=[Rx(a) for a in range(-80,81,20)] + [R0] 
for yy,zz in [(-.07,-.22),(-.04341,-.2462),(0.05,-.25),(0.,-.3)]:
 o=np.array([0.,yy,zz]); best=best_at(o,uv,starts); print('o',yy,zz,'rms',best[0],'angle to Rx10',np.degrees(np.linalg.norm(cv2.Rodrigues(R0.T@best[1])[0])))