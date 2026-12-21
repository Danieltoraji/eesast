import numpy as np, cv2
from scipy.optimize import least_squares
K=np.array([[800.,0,320.],[0,800.,240.],[0,0,1.]]); L=.025
P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(al):
 a=np.deg2rad(al); return np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
def refine(th,d, yy,zz,alp,t0=None):
 R0=Rx(th); uv0=cv2.projectPoints(P,cv2.Rodrigues(R0)[0],np.array([0,0,d]),K,None)[0].reshape(-1,2)
 o=np.array([0.,yy,zz]); R=Rx(alp); t=-R@o; x0=np.r_[cv2.Rodrigues(R)[0].ravel(),t]
 def res(x):
  R=cv2.Rodrigues(x[:3].reshape(3,1))[0]; q=P@R.T+x[3:][None,:]; uv=(q@K.T)[:,:2]/q[:,2:3]; return (uv-uv0).ravel()
 ls=least_squares(res,x0,method='lm',xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=2000)
 R=cv2.Rodrigues(ls.x[:3].reshape(3,1))[0]; t=ls.x[3:]; oo=-R.T@t; ang=np.degrees(np.linalg.norm(cv2.Rodrigues(R0.T@R)[0]))
 return np.sqrt(np.mean(ls.fun**2)), ang, oo, np.degrees(ls.x[:3]).round(4), t.round(6)
for th,args in [(25,(.07,-.25,-15.3)),(30,(.11,-.23,-25.1))]:
 print(th, refine(th,.25,*args))