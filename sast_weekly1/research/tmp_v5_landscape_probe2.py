import numpy as np, cv2, math
from scipy.optimize import minimize_scalar
from scipy.ndimage import minimum_filter, label
f=800.; L=.025; K=np.array([[f,0,320.],[0,f,240.],[0,0,1.]]); P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def make(theta,d,ys,zs):
 a=np.deg2rad(theta); c,s=np.cos(a),np.sin(a); R0=np.array([[1,0,0],[0,c,-s],[0,s,c]]); uv0=cv2.projectPoints(P,cv2.Rodrigues(R0)[0],np.array([0,0,d]),K,None)[0].reshape(-1,2)
 YY,ZZ=np.meshgrid(ys,zs,indexing='ij'); O=np.column_stack([np.zeros(YY.size),YY.ravel(),ZZ.ravel()]);
 def rms_alpha(al,o):
  a=np.deg2rad(al); cc,ss=np.cos(a),np.sin(a); R=np.array([[1,0,0],[0,cc,-ss],[0,ss,cc]]); q=P@R.T+(-R@o)[None,:]; uv=(q@K.T)[:,:2]/q[:,2:3]; return float(np.sqrt(np.mean((uv-uv0)**2)))
 best=np.full(YY.size,1e9); ba=np.zeros(YY.size)
 for alpha in np.arange(-80,80.01,2.0):
  a=np.deg2rad(alpha); cc,ss=np.cos(a),np.sin(a); R=np.array([[1,0,0],[0,cc,-ss],[0,ss,cc]]); q=(P@R.T)[None,:,:]+(-R@O.T).T[:,None,:]; uv=(q@K.T)[:,:,:2]/q[:,:,2:3]; rms=np.sqrt(np.mean((uv-uv0[None,:,:])**2,axis=(1,2))); m=rms<best; best[m]=rms[m]; ba[m]=alpha
 for i in range(YY.size):
  ret=minimize_scalar(lambda al: rms_alpha(al,O[i]),bounds=(ba[i]-2,ba[i]+2),method='bounded',options={'xatol':1e-4}); best[i]=ret.fun; ba[i]=ret.x
 F=best.reshape(YY.shape); A=ba.reshape(YY.shape); mask=F==minimum_filter(F,size=3); lab,n=label(mask); mins=[(round(float(F[lab==k].min()),3), round(float(np.mean(YY[lab==k])),3), round(float(np.mean(ZZ[lab==k])),3), round(float(np.mean(A[lab==k])),1)) for k in range(1,n+1)]; return F,A,mins,uv0,YY,ZZ