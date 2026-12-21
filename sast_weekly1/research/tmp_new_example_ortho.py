import numpy as np, cv2
K=np.array([[800.,0,320.],[0,800.,240.],[0,0,1.]]); f=800.; L=.025; D=.25; th=30.
P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
a=np.deg2rad(th); c,s=np.cos(a),np.sin(a); R0=np.array([[1,0,0],[0,c,-s],[0,s,c]])
uv=cv2.projectPoints(P,np.array([[a],[0],[0]]),np.array([[0.],[0.],[D]]),K,None)[0].reshape(-1,2)
X=P[:,0]; Y=P[:,1]; U=uv[:,0]-320; V=uv[:,1]-240
A=np.column_stack([X,Y,np.ones(4)])
ax=np.linalg.lstsq(A,U,rcond=None)[0]; ay=np.linalg.lstsq(A,V,rcond=None)[0]
print('coef',ax,ay)
C=np.array([[ax[0],ax[1]],[ay[0],ay[1]]]); tau=np.array([ax[2],ay[2]])
sv=np.linalg.svd(C)[1]; print('sing',sv)
ss=sv[0]; B=C/ss; tx,ty=tau/ss; d=f/ss
print('s,t',ss,tx,ty,d,'B',B)
beta=B[0,0]*B[1,0]+B[0,1]*B[1,1]; alpha=np.sqrt(max(0,1-B[0,0]**2-B[0,1]**2)); print('alpha,beta',alpha,beta)
for sign in [1,-1]:
  r13=sign*alpha; r23=-beta/r13 if abs(r13)>1e-12 else sign*np.sqrt(max(0,1-B[1,0]**2-B[1,1]**2))
  R=np.array([[B[0,0],B[0,1],r13],[B[1,0],B[1,1],r23],[0,0,0.]])
  r3=np.cross(R[0],R[1]); R[2]=r3
  print('sign',sign,'R',R,'t',np.array([tx,ty,d]),'det',np.linalg.det(R))
  print(' rot angle to Rx+',np.degrees(np.linalg.norm(cv2.Rodrigues(R0.T@R)[0])))
  print(' RMS', np.sqrt(np.mean((cv2.projectPoints(P,cv2.Rodrigues(R)[0].ravel()[:,None],np.array([[tx],[ty],[d]]),K,None)[0].reshape(-1,2)-uv)**2)))
# summary for new example
cand=[]
for sign in [1,-1]:
  r13=sign*alpha; r23=-beta/r13 if abs(r13)>1e-12 else sign*np.sqrt(max(0,1-B[1,0]**2-B[1,1]**2))
  R=np.array([[B[0,0],B[0,1],r13],[B[1,0],B[1,1],r23],[0,0,0.]]); R[2]=np.cross(R[0],R[1])
  tt=np.array([tx,ty,d]); cand.append((R,tt))
print('candidate Rvecs:',[np.degrees(cv2.Rodrigues(R)[0].ravel()).round(6).tolist() for R,_ in cand])
print('candidate ts:',[tt.round(9).tolist() for _,tt in cand])
print('candidate o:',[(-R.T@tt).round(9).tolist() for R,tt in cand])
print('candidate RMS:',[round(float(np.sqrt(np.mean((cv2.projectPoints(P,cv2.Rodrigues(R)[0].ravel()[:,None],tt.reshape(3,1),K,None)[0].reshape(-1,2)-uv)**2))),8) for R,tt in cand])
print('dist o',np.linalg.norm((-cand[0][0].T@cand[0][1])-(-cand[1][0].T@cand[1][1])))
print('true o',(-R0.T@np.array([0,0,D])).round(9).tolist())