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
print('z',z)
ret,rv,tv=cv2.solvePnP(P,uv,K,None)
print('solvePnP ret',ret,'rv',rv.ravel(),'tv',tv.ravel(),'rms',rms(cv2.Rodrigues(rv)[0],tv.ravel(),uv))
Rdef=cv2.Rodrigues(rv)[0]; tdef=tv.ravel()
print('def rot diff deg',rotang(R0,Rdef),'t diff',np.linalg.norm(tdef-t0))
n,rs,ts,es=cv2.solvePnPGeneric(P,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
print('IPPE n',n)
for i,(r,t,e) in enumerate(zip(rs,ts,es)):
    R=cv2.Rodrigues(r)[0]; tt=t.ravel(); print(i,'err',e,'rms',rms(R,tt,uv),'rot',rotang(R0,R),'t',tt,'dt',np.linalg.norm(tt-t0),'o',-R.T@tt,'do',np.linalg.norm((-R.T@tt)-(-R0.T@t0)))
    print('  vs def rot',rotang(R,Rdef),'dt',np.linalg.norm(tt-tdef))
for i,(r,t,e) in enumerate(zip(rs,ts,es)):
    rr=r.copy(); tt=t.copy(); cv2.solvePnPRefineLM(P,uv,K,None,rr,tt)
    R=cv2.Rodrigues(rr)[0]; print('LM from',i,'rms',rms(R,tt.ravel(),uv),'rot',rotang(R0,R),'t',tt.ravel(),'do',np.linalg.norm((-R.T@tt.ravel())-(-R0.T@t0)))