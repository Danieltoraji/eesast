import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def rot_angle(Ra,Rb): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0].ravel())))
def refine(rv,tv,uv):
    r=np.array(rv,dtype=np.float64).reshape(3,1).copy(); t=np.array(tv,dtype=np.float64).reshape(3,1).copy()
    r,t=cv2.solvePnPRefineLM(P4,uv,K,None,r,t); return cv2.Rodrigues(r)[0],t.ravel().copy()
def centre(R,t): return -R.T@t
pts=[(10.0,1.2,9002),(20.0,1.2,9003),(2.0,1.2,9001)]
for th,d,seed in pts:
    rng=np.random.default_rng(seed); Rt=rx(th); uv0=proj(Rt,np.array([0.,0.,d])); N=1000
    flip=0; aD=[]; cgap=[]; mgap=[]; c_ocgap=[]; m_ocgap=[]; ad15=0
    for k in range(N):
        uv=uv0+rng.normal(0,0.4,size=uv0.shape)
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        Rc=[cv2.Rodrigues(np.asarray(x).reshape(3))[0] for x in rvs]; tc=[np.asarray(x).ravel() for x in tvs]
        cr=[rot_angle(Rc[0],Rt),rot_angle(Rc[1],Rt)]; flip+=int(cr[1]<cr[0])
        cgap.append(rot_angle(Rc[0],Rc[1])); c_ocgap.append(np.linalg.norm(centre(Rc[0],tc[0])-centre(Rc[1],tc[1])))
        M=[refine(rvs[i],tvs[i],uv) for i in range(2)]
        mgap.append(rot_angle(M[0][0],M[1][0])); m_ocgap.append(np.linalg.norm(centre(M[0][0],M[0][1])-centre(M[1][0],M[1][1])))
        okd,rvd,tvd=cv2.solvePnP(P4,uv,K,None); ad=rot_angle(cv2.Rodrigues(rvd)[0],Rt); aD.append(ad); ad15+=int(ad>15)
    aD=np.array(aD); mgap=np.array(mgap)
    print('===',th,d,'N',N)
    print(' flip %.1f%%  aD>15 %.1f%%  aD>theta %.1f%%  med aD %.2f  p90 aD %.2f  max %.2f'%(100*flip/N,100*ad15/N,100*np.mean(aD>th),np.median(aD),np.quantile(aD,.9),aD.max()))
    print(' candidate gap: rot %.2f deg  |do| %.3f m'%(np.median(cgap),np.median(c_ocgap)))
    print(' minima gap:    rot %.2f deg  |do| %.3f m ; frac>1deg %.0f%%'%(np.median(mgap),np.median(m_ocgap),100*np.mean(mgap>1)))
    print(' minima gap rot quantiles',np.round(np.quantile(mgap,[.1,.25,.5,.75,.9]),1))
    print(' aD quantiles',np.round(np.quantile(aD,[.1,.25,.5,.75,.9]),1))
