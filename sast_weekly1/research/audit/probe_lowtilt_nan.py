import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
print('scan low tilt: IPPE_SQUARE vs IPPE finite candidates count')
for th in [0.0,0.5,1.0,2.0,4.0,6.0,8.0,10.0]:
  for d in [0.3,0.4,0.5,0.6,0.8,1.0,1.2]:
    uv=proj(rx(th),np.array([0.,0.,d]))
    outs=[]
    for flag,name in [(cv2.SOLVEPNP_IPPE_SQUARE,'SQ'),(cv2.SOLVEPNP_IPPE,'IPPE')]:
      try:
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=flag)
        fin=all(np.isfinite(np.asarray(r)).all() and np.isfinite(np.asarray(t)).all() and np.isfinite(np.ravel(e)[0]) for r,t,e in zip(rvs,tvs,errs)) if len(rvs) else False
        outs.append(f'{name}:n={len(rvs)},fin={fin},errs={np.round(np.ravel(errs),4)}')
      except Exception as e: outs.append(f'{name}:EXC {e}')
    print(f'th={th:4.1f} d={d:4.2f} | '+' | '.join(outs))
