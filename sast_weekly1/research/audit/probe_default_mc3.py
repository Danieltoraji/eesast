import cv2, numpy as np, time, json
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
pts=[(25.0,0.4),(20.0,1.2),(10.0,0.5),(10.0,0.8),(10.0,1.2),(2.0,1.2)]
N=1500; seed=424242
out=[]
for th,d in pts:
    t0=time.time(); rng=np.random.default_rng(seed); Rt=rx(th); tt=np.array([0.,0.,d]); uv0=proj(Rt,tt)
    flip=0; wd=0; m=0; both=0; fo=0; wo=0; ne=0; near0=0; ndis=0; ini=0; big=0
    for k in range(N):
        uv=uv0+rng.normal(0,0.4,size=uv0.shape)
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); errs=np.ravel(errs)
        Rc=[cv2.Rodrigues(np.asarray(x).reshape(3))[0] for x in rvs]
        cr=[rot_angle(Rc[0],Rt), rot_angle(Rc[1],Rt)]
        f=int(cr[1]<cr[0]); flip+=f
        M=[refine(rvs[i],tvs[i],uv) for i in range(2)]
        mr=[rot_angle(M[0][0],Rt), rot_angle(M[1][0],Rt)]
        okd,rvd,tvd=cv2.solvePnP(P4,uv,K,None); dr=rot_angle(cv2.Rodrigues(rvd)[0],Rt)
        big+=int(dr>th)
        gap=rot_angle(M[0][0],M[1][0]); near=min(mr); far=max(mr)
        if gap>1.0:
            ndis+=1
            if rot_angle(cv2.Rodrigues(rvd)[0],M[0][0])<=rot_angle(cv2.Rodrigues(rvd)[0],M[1][0]): near0+=1
        meaningful=(near<8 and far-near>10)
        if meaningful:
            m+=1
            b0=abs(dr-mr[0])<=abs(dr-mr[1]); wrong=np.where(mr[0]<=mr[1], not b0, b0)
            both+=int(f and wrong); fo+=int(f and not wrong); wo+=int(wrong and not f); ne+=int(not f and not wrong); wd+=int(wrong)
    rec=dict(th=th,d=d,N=N,flip=flip/N,big=big/N,meaningful=m,flip_m=(both+fo)/m if m else None,wrong_m=(both+wo)/m if m else None,both=both,fo=fo,wo=wo,ne=ne,near0=near0,ndis=ndis,sec=round(time.time()-t0,1))
    out.append(rec); print(rec)
json.dump(out,open('research/audit/probe_default_mc3.json','w'),indent=1)
