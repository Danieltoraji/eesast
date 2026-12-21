import numpy as np, cv2
rng=np.random.default_rng(20261222)
K=np.array([[800.,0,320.],[0,800.,240.],[0,0,1.]]); L=.025
P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def rx(t):
 a=np.deg2rad(t); c,s=np.cos(a),np.sin(a); return np.array([[1.,0,0],[0,c,-s],[0,s,c]])
def project(R,t):
 q=(R@P.T).T+t; uv=(K@q.T).T; return uv[:,:2]/uv[:,2:3],q[:,2]
def rv2R(r): return cv2.Rodrigues(np.asarray(r,float).reshape(3,1))[0]
def ang(A,B): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(A.T@B)[0])))
def rms(R,t,uv): p,_=project(R,t); return float(np.sqrt(np.mean((p-uv)**2)))
def refine(R,t,uv):
 rv=cv2.Rodrigues(R)[0]; tv=np.asarray(t,float).reshape(3,1).copy(); rv,tv=cv2.solvePnPRefineLM(P,uv,K,None,rv.copy(),tv.copy()); R2=cv2.Rodrigues(rv)[0]; t2=tv.ravel(); return R2,t2,rms(R2,t2,uv)
def cand(uv):
 for scale in (1.,100.,10.,.1,.01,1000):
  try: n,rs,ts,es=cv2.solvePnPGeneric(P*scale,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
  except: continue
  if n==2: return [rv2R(r) for r in rs],[np.asarray(t).ravel()/scale for t in ts],[float(np.ravel(e)[0]) for e in es]
for th,d in [(2.,1.2),(10.,1.2),(20.,1.2)]:
 R0=rx(th); t0=np.array([0,0,d]); uv0,_=project(R0,t0); N=150; vals=[]
 for k in range(N):
  uv=uv0+rng.normal(0,.4,uv0.shape); cR,ct,ce=cand(uv); MR=[]; Mt=[]; Me=[]
  for R,t in zip(cR,ct):
   R2,t2,e2=refine(R,t,uv); MR.append(R2); Mt.append(t2); Me.append(e2)
  sep=ang(MR[0],MR[1]); gmin=int(np.argmin([ang(MR[0],R0),ang(MR[1],R0)])); bad=1-gmin
  vals.append((sep, ang(MR[gmin],R0), ang(MR[bad],R0), np.linalg.norm(-MR[gmin].T@Mt[gmin]-(-MR[bad].T@Mt[bad])), np.linalg.norm(-R0.T@t0-(-MR[gmin].T@Mt[gmin])), np.linalg.norm(-R0.T@t0-(-MR[bad].T@Mt[bad])), Me[gmin],Me[bad], ce[0],ce[1]))
 V=np.array(vals); good=V[:,0]>1; Vg=V[good]
 print('\nCASE',th,d,'count distinct',good.sum(),'/',N)
 print(' sep q',np.percentile(Vg[:,0],[10,50,90])); print(' err min-good q',np.percentile(Vg[:,1],[10,50,90])); print(' err min-bad q',np.percentile(Vg[:,2],[10,50,90])); print(' o-dist q',np.percentile(Vg[:,3],[10,50,90])); print(' o err good/bad med',np.median(Vg[:,4]),np.median(Vg[:,5])); print(' rms good/bad med',np.median(Vg[:,6]),np.median(Vg[:,7])); print(' ce0/ce1 med',np.median(Vg[:,8]),np.median(Vg[:,9]))
 print(' fraction where second min rot error>10deg',np.mean(Vg[:,2]>10),' >20',np.mean(Vg[:,2]>20),'>30',np.mean(Vg[:,2]>30))