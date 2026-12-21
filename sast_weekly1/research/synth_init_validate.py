import numpy as np, cv2
K=np.array([[800.,0,320.],[0,800.,240.],[0,0,1.]]); L=.025
P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def rx(t):
 a=np.deg2rad(t); c,s=np.cos(a),np.sin(a); return np.array([[1.,0,0],[0,c,-s],[0,s,c]])
def project(R,t):
 q=(R@P.T).T+t; uv=(K@q.T).T; return uv[:,:2]/uv[:,2:3],q[:,2]
def rv2R(r): return cv2.Rodrigues(np.asarray(r,float).reshape(3,1))[0]
def ang(A,B): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(A.T@B)[0])))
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
rng=np.random.default_rng(555)
for th,d in [(25.,.4),(10.,1.2),(2.,1.2)]:
 R0=rx(th); t0=np.array([0,0,d]); uv0,_=project(R0,t0); dm=[]
 for k in range(30):
  uv=uv0+rng.normal(0,.4,uv0.shape); Ri,ti=emu_init(uv)
  rv=cv2.Rodrigues(Ri)[0]; tv=ti.reshape(3,1).copy(); ret,rvg,tvg=cv2.solvePnP(P,uv,K,None,rv.copy(),tv.copy(),True)
  Rd=rv2R(rvg); td=tvg.ravel(); ret2,rv2,tv2=cv2.solvePnP(P,uv,K,None); Rdef=rv2R(rv2); tdef=tv2.ravel()
  dm.append((ang(Rd,Rdef),np.linalg.norm(td-tdef)))
 print('validate',th,d,'max angle diff',max(x[0] for x in dm),'max t diff',max(x[1] for x in dm))