import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t,P=P4):
    q=(R@P.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
Rt=rx(25.0); uv=proj(Rt,np.array([0.,0.,0.4]))
print('--- useExtrinsicGuess test: default vs guess=truth vs bad guess')
ok,r0,t0=cv2.solvePnP(P4,uv,K,None)
print('default rvec',np.round(r0.ravel(),6),'t',np.round(t0.ravel(),6))
rv=np.array(cv2.Rodrigues(Rt)[0]).reshape(3,1); tv=np.array([[0.],[0.],[0.4]])
ok,r1,t1=cv2.solvePnP(P4,uv,K,None,rv.copy(),tv.copy(),True,cv2.SOLVEPNP_ITERATIVE)
print('guess=truth ->',np.round(r1.ravel(),6),np.round(t1.ravel(),6), 'ok',ok)
bad=rv.copy()+0.2; badt=tv.copy()+0.1
ok,r2,t2=cv2.solvePnP(P4,uv,K,None,bad.copy(),badt.copy(),True,cv2.SOLVEPNP_ITERATIVE)
print('bad guess ->',np.round(r2.ravel(),6),np.round(t2.ravel(),6), 'rot err deg',np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(r2)[0].T@Rt)[0])))
print('--- useExtrinsicGuess with IPPE_SQUARE (should be ignored per solvepnp.cpp:791)')
ok,r3,t3=cv2.solvePnP(P4,uv,K,None,bad.copy(),badt.copy(),True,cv2.SOLVEPNP_IPPE_SQUARE)
print('ok',ok,'rvec',np.round(r3.ravel(),6),'t',np.round(t3.ravel(),6))
ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,useExtrinsicGuess=False,flags=cv2.SOLVEPNP_IPPE_SQUARE)
print('generic rvecs[0]',np.round(np.ravel(rvs[0]),6))
print('--- 3 points with ITERATIVE + useExtrinsicGuess')
P3=P4[:3]; uv3=proj(Rt,np.array([0.,0.,0.4]),P3)
try:
    ok,r4,t4=cv2.solvePnP(P3,uv3,K,None,rv.copy(),tv.copy(),True,cv2.SOLVEPNP_ITERATIVE); print('3pt ok',ok,r4.ravel(),t4.ravel())
except Exception as e: print('3pt exc',e)
try:
    ok,r5,t5=cv2.solvePnP(P3,uv3,K,None); print('3pt no-guess ok',ok)
except Exception as e: print('3pt no-guess exc:',str(e)[:200])
print('--- non-planar IPPE => catch -> 0 solutions')
Pnp=P4.copy(); Pnp[:,2]=np.array([0.,0.01,0.02,0.03])
uvn=proj(Rt,np.array([0.,0.,0.4]),Pnp)
try:
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(Pnp,uvn,K,None,flags=cv2.SOLVEPNP_IPPE); print('nonplanar IPPE',ok,len(rvs))
except Exception as e: print('nonplanar IPPE exc:',str(e)[:200])
try:
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(Pnp,uvn,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); print('nonplanar SQ',ok,len(rvs))
except Exception as e: print('nonplanar SQ exc:',str(e)[:200])
print('--- 5 nonplanar points ITERATIVE -> DLT needs 6?')
P5=np.vstack([P4, np.array([[0.0,0.0,0.01]])]); P5[:,2]=np.array([0.,0.01,0.02,0.03,0.04]); uv5=proj(Rt,np.array([0.,0.,0.4]),P5)
try:
    ok,r6,t6=cv2.solvePnP(P5,uv5,K,None); print('5 nonplanar ITER ok',ok)
except Exception as e: print('5 nonplanar ITER exc:',str(e)[:200])
print('--- wrong corner order for IPPE_SQUARE')
perm=[1,0,3,2]
try:
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4[perm],uv[perm],K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); print('perm ok',len(rvs),np.ravel(errs))
except Exception as e: print('perm exc:',str(e)[:200])
try:
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv[perm],K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); print('perm2 ok',len(rvs),np.ravel(errs))
except Exception as e: print('perm2 exc:',str(e)[:200])