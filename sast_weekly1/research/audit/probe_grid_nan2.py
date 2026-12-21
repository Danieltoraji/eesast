import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
ds=np.linspace(0.30,1.20,37); ths=np.linspace(2.0,40.0,20)
badS=set(); badI=set()
for ith,th in enumerate(ths):
  for id_,d in enumerate(ds):
    uv=proj(rx(th),np.array([0.,0.,d]))
    for flag,bads in [(cv2.SOLVEPNP_IPPE_SQUARE,badS),(cv2.SOLVEPNP_IPPE,badI)]:
      ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=flag)
      fin=all(np.isfinite(np.asarray(r)).all() and np.isfinite(np.asarray(t)).all() and np.isfinite(np.ravel(e)[0]) for r,t,e in zip(rvs,tvs,errs)) if len(rvs) else False
      if not fin: bads.add((ith,id_))
print('S bad',len(badS),'I bad',len(badI),'both',len(badS&badI))
print('sample ds:',repr(ds[18]), 'th:',repr(ths[9]))
for ith,id_ in sorted(badS)[:10]:
    th=ths[ith]; d=ds[id_]; uv=proj(rx(th),np.array([0.,0.,d]))
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    print('SQbad th %.6f d %.10f errs %s'%(th,d,np.ravel(errs)))
# reproduce theta=20,d=0.65 exactly from grid: 0.65 =? ds[14]? 
print('ds around 0.65:',[repr(x) for x in ds[13:16]])
th=ths[9]; d=ds[14]; print('grid th',th,'d',d, 'is 0.65?', d==0.65)
uv=proj(rx(th),np.array([0.,0.,d])); ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); print(np.ravel(errs))
