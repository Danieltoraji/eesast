import numpy as np, cv2
K=np.array([[800.,0,320.],[0,800.,240.],[0,0,1.]])
L=0.025
P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
def rx(t):
    a=np.deg2rad(t); c=np.cos(a); s=np.sin(a)
    return np.array([[1.,0,0],[0,c,-s],[0,s,c]])
def project(R,t):
    q=(R@P.T).T+t; z=q[:,2]; uv=(K@q.T).T; return uv[:,:2]/uv[:,2:3],z
def rotang(Ra,Rb):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0])))
def rms(R,t,uv):
    p,_=project(R,t); return float(np.sqrt(np.mean((p-uv)**2)))
th=25.; d=0.4; R0=rx(th); t0=np.array([0,0,d])
uv,z=project(R0,t0)
mn = cv2.undistortPoints(uv.reshape(-1,1,2),K,None).reshape(-1,2)
Mc=P.mean(axis=0)
M0=P-Mc
w,u,vt=cv2.SVDecomp(M0.T@M0)
print('sv',w.ravel())
Rtr=vt.copy()
print('Rtr',Rtr,'det',np.linalg.det(Rtr))
if Rtr[0,2]**2+Rtr[1,2]**2 < 1e-10: Rtr=np.eye(3)
if np.linalg.det(Rtr)<0: Rtr=-Rtr
Ttr=-Rtr@Mc
xy=((Rtr@P.T).T+Ttr)[:,:2].astype(np.float64)
H=cv2.findHomography(xy.reshape(-1,1,2),mn.reshape(-1,1,2))[0]
print('H',H)
h1=H[:,0].copy(); h2=H[:,1].copy(); h3=H[:,2].copy()
n1=np.linalg.norm(h1); n2=np.linalg.norm(h2)
tinit=h3*(2/(n1+n2)); h1=h1/n1; h2=h2/n2; h3=np.cross(h1,h2)
M=np.column_stack([h1,h2,h3]); rv,_=cv2.Rodrigues(M); Mrot=cv2.Rodrigues(rv)[0]
print('M before polar',M,'det',np.linalg.det(M))
print('polar rvec',rv.ravel(),'diff to R0',rotang(R0,Mrot))
tinit=tinit+Mrot@Ttr
Rinit=Mrot@Rtr
print('init R diff deg',rotang(R0,Rinit),'t',tinit,'dt',np.linalg.norm(tinit-t0),'rms',rms(Rinit,tinit,uv))
rr=cv2.Rodrigues(Rinit)[0]; tt=tinit.reshape(3,1).copy(); cv2.solvePnPRefineLM(P,uv,K,None,rr,tt); Ri=cv2.Rodrigues(rr)[0]
print('emulated init then LM rms',rms(Ri,tt.ravel(),uv),'rot',rotang(R0,Ri),'t',tt.ravel())
n,rs,ts,es=cv2.solvePnPGeneric(P,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
for i,(r,t) in enumerate(zip(rs,ts)):
    print('cand',i,'rot to init',rotang(cv2.Rodrigues(r)[0],Rinit),'t diff',np.linalg.norm(t.ravel()-tinit))