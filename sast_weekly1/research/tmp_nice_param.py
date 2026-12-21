import numpy as np, cv2, math
f=800.; L=.025; K=np.array([[f,0,320.],[0,f,240.],[0,0,1.]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(th):
 a=math.radians(th);c,s=math.cos(a),math.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
 q=(R@obj.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def ang(Ra,Rb):
 return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0])))
def exists(th,d):
 uv=proj(Rx(th),np.array([0.,0.,d]))
 try: ok,rs,ts,es=cv2.solvePnPGeneric(obj,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
 except cv2.error: return False
 if not ok or len(rs)!=2 or not np.isfinite(es).all(): return False
 aa=[ang(cv2.Rodrigues(r)[0],Rx(th)) for r in rs]; j=max(range(2),key=lambda i:aa[i])
 rv=rs[j].copy(); tv=ts[j].copy(); cv2.solvePnPRefineLM(obj,uv,K,None,rv,tv)
 return ang(cv2.Rodrigues(rv)[0],Rx(th))>2.0
for d in [.15,.2,.25,.3,.4,.5,.6,.8,1.0,1.2]:
 lo,hi=1.0,45.0
 if not exists(hi,d): print(d,'no threshold<45'); continue
 if exists(lo,d): print(d,'threshold<1'); continue
 for _ in range(16):
  mid=(lo+hi)/2
  if exists(mid,d): hi=mid
  else: lo=mid
 print(f'd={d}: threshold ~ {(lo+hi)/2:.2f} deg')