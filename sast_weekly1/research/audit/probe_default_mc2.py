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
def run(th,d,N=400,sig=0.4,seed=20261222):
    rng=np.random.default_rng(seed); Rt=rx(th); tt=np.array([0.,0.,d]); uv0=proj(Rt,tt)
    Z=dict(defrot=np.zeros(N), defrms=np.zeros(N), flip=np.zeros(N,bool), e0=np.zeros(N), e1=np.zeros(N), 
           c0rot=np.zeros(N), c1rot=np.zeros(N), m0rot=np.zeros(N), m1rot=np.zeros(N), m0rms=np.zeros(N), m1rms=np.zeros(N),
           mm_gap=np.zeros(N), c_gap=np.zeros(N), which_near=np.zeros(N,int))
    for k in range(N):
        uv=uv0+rng.normal(0,sig,size=uv0.shape)
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(P4,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE); errs=np.ravel(errs)
        Rc=[cv2.Rodrigues(np.asarray(x).reshape(3))[0] for x in rvs]
        Z['e0'][k]=errs[0]; Z['e1'][k]=errs[1]; Z['c0rot'][k]=rot_angle(Rc[0],Rt); Z['c1rot'][k]=rot_angle(Rc[1],Rt)
        good=int(np.argmin([Z['c0rot'][k],Z['c1rot'][k]])); Z['flip'][k]=(good==1)
        M=[refine(rvs[i],tvs[i],uv) for i in range(2)]
        Z['m0rot'][k]=rot_angle(M[0][0],Rt); Z['m1rot'][k]=rot_angle(M[1][0],Rt)
        Z['m0rms'][k]=rms(M[0][0],M[0][1],uv); Z['m1rms'][k]=rms(M[1][0],M[1][1],uv)
        Z['mm_gap'][k]=rot_angle(M[0][0],M[1][0]); Z['c_gap'][k]=rot_angle(Rc[0],Rc[1])
        ok,rvd,tvd=cv2.solvePnP(P4,uv,K,None); Rd=cv2.Rodrigues(rvd)[0]; td=tvd.ravel()
        Z['defrot'][k]=rot_angle(Rd,Rt); Z['defrms'][k]=rms(Rd,td,uv)
        Z['which_near'][k]=0 if rot_angle(Rd,M[0][0])<=rot_angle(Rd,M[1][0]) else 1
    np.savez(f'research/audit/mc_th{th:g}_d{d:g}.npz', **Z)
    print('== theta',th,'d',d,'N',N)
    print(' flip rate %.3f'%(Z['flip'].mean()))
    for q in [0.5,0.9,0.95,0.99,1.0]: print('  defrot q%.2f %.2f'%(q,np.quantile(Z['defrot'],q)), end=';')
    print()
    for thr in [th, 0.5*Z['m1rot'].max()]: pass
    # wrong by rotation threshold: > theta (halfway to mirrored branch) or > half noiseless gap
    for frac in [0.5]:
        thr=frac*th*2
        wd=Z['defrot']>thr
        print('  defrot>%.1f deg: %d (%.3f)'%(thr,wd.sum(),wd.mean()))
        print('  contingency flip=1:',Z['flip'].sum(),'wd&flip', (wd&Z['flip']).sum(),'wd&!flip',(wd&~Z['flip']).sum(),'!wd&flip',(~wd&Z['flip']).sum(),'!wd&!flip',(~wd&~Z['flip']).sum())
    print('  mm_gap med %.2f; frac mm_gap<0.1: %.2f'%(np.median(Z['mm_gap']),(Z['mm_gap']<0.1).mean()))
    print('  which_near==0 %.3f'%(Z['which_near']==0).mean())
pts=[(25.0,0.4),(20.0,1.2),(10.0,0.5),(10.0,0.8),(10.0,1.2),(2.0,1.2)]
for th,d in pts: run(th,d)
