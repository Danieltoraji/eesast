import numpy as np, cv2, math
from scipy.ndimage import minimum_filter, label
f=800.; L=.025; K=np.array([[f,0,320.],[0,f,240.],[0,0,1.]]); P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def profile(theta,d,ys,zs):
 a=np.deg2rad(theta); c,s=np.cos(a),np.sin(a); R0=np.array([[1,0,0],[0,c,-s],[0,s,c]]); uv0=cv2.projectPoints(P,cv2.Rodrigues(R0)[0],np.array([0,0,d]),K,None)[0].reshape(-1,2)
 YY,ZZ=np.meshgrid(ys,zs,indexing='ij'); O=np.column_stack([np.zeros(YY.size),YY.ravel(),ZZ.ravel()]);
 best=np.full(YY.size,1e9); ba=np.zeros(YY.size)
 for alpha in np.arange(-80,80.01,2.0):
  a=np.deg2rad(alpha); cc,ss=np.cos(a),np.sin(a); R=np.array([[1,0,0],[0,cc,-ss],[0,ss,cc]])
  q=(P@R.T)[None,:,:]+(-R@O.T).T[:,None,:]
  uv=(q@K.T)[:,:,:2]/q[:,:,2:3]
  rms=np.sqrt(np.mean((uv-uv0[None,:,:])**2,axis=(1,2)))
  m=rms<best; best[m]=rms[m]; ba[m]=alpha
 F=best.reshape(YY.shape); A=ba.reshape(YY.shape)
 mask=F==minimum_filter(F,size=5); lab,n=label(mask)
 mins=[(round(float(F[lab==k].min()),3), round(float(np.mean(YY[lab==k])),3), round(float(np.mean(ZZ[lab==k])),3), round(float(np.mean(A[lab==k])),1)) for k in range(1,n+1)]
 return F,A,mins
ys=np.arange(-.2,.221,.01); zs=np.arange(-.35,-.119,.01)
for th in [10,25,30]:
 F,A,mins=profile(th,.25,ys,zs); print('th',th,'mins',mins)