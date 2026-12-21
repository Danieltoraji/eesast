import numpy as np, cv2, collections
rng=np.random.default_rng(20261223)
K=np.array([[800.,0,320.],[0,800.,240.],[0,0,1.]]); L=.025
P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def rx(t):
 a=np.deg2rad(t); c,s=np.cos(a),np.sin(a); return np.array([[1.,0,0],[0,c,-s],[0,s,c]])
def project(R,t):
 q=(R@P.T).T+t; uv=(K@q.T).T; return uv[:,:2]/uv[:,2:3],q[:,2]
def rv2R(r): return cv2.Rodrigues(np.asarray(r,float).reshape(3,1))[0]
def ang(A,B): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(A.T@B)[0])))
def rms(R,t,uv): p,_=project(R,t); return float(np.sqrt(np.mean((p-uv)**2)))
def emu_init(uv):
 mn=cv2.undistortPoints(uv.reshape(-1,1,2),K,None).reshape(-1,2)
 Mc=P.mean(axis=0); M0=P-Mc; w,u,vt=cv2.SVDecomp(M0.T@M0); Rtr=vt.copy()
 if Rtr[0,2]**2+Rtr[1,2]**2<1e-10: Rtr=np.eye(3)
 if np.linalg.det(Rtr)<0: Rtr=-Rtr
 Ttr=-Rtr@Mc; xy=((Rtr@P.T).T+Ttr)[:,:2].astype(float)
 H=cv2.findHomography(xy.reshape(-1,1,2),mn.reshape(-1,1,2))[0]
 h1=H[:,0].copy(); h2=H[:,1].copy(); h3=H[:,2].copy(); n1=np.linalg.norm(h1); n2=np.linalg.norm(h2)
 tinit=h3*(2/(n1+n2)); h1/=n1; h2/=n2; h3=np.cross(h1,h2); M=np.column_stack([h1,h2,h3])
 rv=cv2.Rodrigues(M)[0]; Mrot=cv2.Rodrigues(rv)[0]; tinit=tinit+Mrot@Ttr; return Mrot@Rtr,tinit
def cand(uv):
 for scale in (1.,100.,10.,.1,.01,1000):
  try: n,rs,ts,es=cv2.solvePnPGeneric(P*scale,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
  except: continue
  if n==2: return [rv2R(r) for r in rs],[np.asarray(t).ravel()/scale for t in ts],[float(np.ravel(e)[0]) for e in es]
for th,d in [(2.,1.2),(10.,1.2),(20.,1.2),(25.,.4)]:
 R0=rx(th); t0=np.array([0,0,d]); uv0,_=project(R0,t0); N=150; a0=[];a1=[];db=[];mi=[]
 for k in range(N):
  uv=uv0+rng.normal(0,.4,uv0.shape); Ri,ti=emu_init(uv); cR,ct,ce=cand(uv)
  a0.append(ang(Ri,cR[0])); a1.append(ang(Ri,cR[1])); db.append(ang(Ri,cR[0])<ang(Ri,cR[1]))
  # which IPPE candidate smaller err vs closer to init
  mi.append((np.argmin([ang(Ri,cR[0]),ang(Ri,cR[1])])==np.argmin(ce), np.argmin(ce)))
 print('CASE',th,d,'init closer C0?',sum(db),'/',N,'median init-C0 deg',np.median(a0),'med init-C1',np.median(a1),'argmin matches errs-order',sum(x[0] for x in mi),'lower err C0 count',sum(x[1]==0 for x in mi))