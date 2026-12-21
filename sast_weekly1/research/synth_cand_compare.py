import numpy as np, cv2
K=np.array([[800.,0,320.],[0,800.,240.],[0,0,1.]]); L=.025; D=.4; th=25
P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
a=np.deg2rad(th); c,s=np.cos(a),np.sin(a); R0=np.array([[1,0,0],[0,c,-s],[0,s,c]])
rvec=np.deg2rad(th)*np.array([1.,0,0]); uv=cv2.projectPoints(P,rvec.reshape(3,1),np.array([[0.],[0.],[D]]),K,None)[0].reshape(-1,2)
ok,rv,tv,err=cv2.solvePnPGeneric(P,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
for i in range(2):
 R=cv2.Rodrigues(rv[i])[0]; print(i,'err',err[i],'rvec deg',np.degrees(rv[i].ravel()),'rv norm',np.degrees(np.linalg.norm(rv[i])))
 print(np.array2string(R,precision=16)); print('t',tv[i].ravel())
 print('angle to Rx+',np.degrees(np.linalg.norm(cv2.Rodrigues(R0.T@R)[0])))
 print('angle to Rx-',np.degrees(np.linalg.norm(cv2.Rodrigues(R0.T@R)[0])))
# compare Rx(-25) exactly
a2=np.deg2rad(-th); Rm=np.array([[1,0,0],[0,np.cos(a2),-np.sin(a2)],[0,np.sin(a2),np.cos(a2)]])
print('c2 vs Rx(-25): angle',np.degrees(np.linalg.norm(cv2.Rodrigues(Rm.T@cv2.Rodrigues(rv[1])[0])[0])),'t diff',np.linalg.norm(tv[1].ravel()-np.array([0,0,D])))
print('orthographic cand2 RMS', np.sqrt(np.mean((cv2.projectPoints(P,cv2.Rodrigues(Rm)[0],np.array([[0.],[0.],[D]]),K,None)[0].reshape(-1,2)-uv)**2)))
print('IPPE cand2 RMS', err[1])