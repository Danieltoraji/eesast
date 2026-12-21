import cv2, numpy as np
K = np.array([[800.0,0,320.0],[0,800.0,240.0],[0,0,1.0]]); L=0.025
P4 = np.array([[-L,L,0.0],[L,L,0.0],[L,-L,0.0],[-L,-L,0.0]])
def rx(deg):
    a=np.deg2rad(deg); c,s=np.cos(a),np.sin(a); return np.array([[1.0,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@P4.T).T+t; p=(K@q.T).T; return p[:,:2]/p[:,2:3]
def rot_angle(Ra,Rb): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0].ravel())))
def rms(R,t,uv):
    q=(R@P4.T).T+t; p=(K@q.T).T; p=p[:,:2]/p[:,2:3]; return float(np.sqrt(np.mean((p-uv)**2)))
def refine(rv,tv,uv):
    r=np.array(rv,dtype=np.float64).reshape(3,1).copy(); t=np.array(tv,dtype=np.float64).reshape(3,1).copy()
    r,t=cv2.solvePnPRefineLM(P4,uv,K,None,r,t); return cv2.Rodrigues(r)[0],t.ravel().copy()
th,d,sig=10.0,0.5,0.4
Rt=rx(th); tt=np.array([0.,0.,d]); uv0=proj(Rt,tt)
rng=np.random.default_rng(20261221)
bad=0; rows=[]
for k in range(200):
    uv=uv0+rng.normal(0,sig,size=uv0.shape)
    ok,rvd,tvd=cv2.solvePnP(P4,uv,K,None); Rd=cv2.Rodrigues(rvd)[0]; td=tvd.ravel()
    ad=rot_angle(Rd,Rt); rd_=rms(Rd,td,uv)
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); errs=np.ravel(errs)
    M=[refine(rvs[i],tvs[i],uv) for i in range(2)]
    am=[rot_angle(M[i][0],Rt) for i in range(2)]; rm=[rms(M[i][0],M[i][1],uv) for i in range(2)]
    if ad>8:
        bad+=1; rows.append((k,round(ad,3),round(rd_,4),errs.round(4).tolist(),np.round(am,3).tolist(),np.round(rm,5).tolist(),round(rot_angle(M[0][0],M[1][0]),3)))
print('bad',bad)
for x in rows[:30]: print(x)
# distribution quantiles
