import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
ds=np.linspace(0.30,1.20,37); ths=np.linspace(2.0,40.0,20)
bad=[]; badg=[]
for th in ths:
  for d in ds:
    uv=proj(rx(th),np.array([0.,0.,d]))
    for flag,nm in [(cv2.SOLVEPNP_IPPE_SQUARE,'SQ'),(cv2.SOLVEPNP_IPPE,'IPPE')]:
      ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=flag)
      fin=all(np.isfinite(np.asarray(r)).all() and np.isfinite(np.asarray(t)).all() and np.isfinite(np.ravel(e)[0]) for r,t,e in zip(rvs,tvs,errs)) if len(rvs) else False
      if not fin or len(rvs)!=2:
        (bad if nm=='SQ' else badg).append((round(float(th),2),round(float(d),4),len(rvs)))
print('IPPE_SQUARE nonfinite or n!=2:',len(bad),bad[:30])
print('IPPE nonfinite:',len(badg),badg[:30])
