import numpy as np, cv2, time
rng=np.random.default_rng(12345)
K=np.array([[800.,0,320.],[0,800.,240.],[0,0,1.]])
L=0.025
P=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
def rx(t):
    a=np.deg2rad(t); c=np.cos(a); s=np.sin(a)
    return np.array([[1.,0,0],[0,c,-s],[0,s,c]])
def project(R,t,P=P):
    q=(R@P.T).T+t; uv=(K@q.T).T; return uv[:,:2]/uv[:,2:3], q[:,2]
def rv2R(rv): return cv2.Rodrigues(np.asarray(rv,dtype=np.float64).reshape(3,1))[0]
def rotang(Ra,Rb): return float(np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T@Rb)[0])))
def rms(R,t,uv):
    p,_=project(R,t); return float(np.sqrt(np.mean((p-uv)**2)))
def refine(R,t,uv):
    rv=cv2.Rodrigues(R)[0]; tv=np.asarray(t,dtype=np.float64).reshape(3,1).copy()
    rv,tv=cv2.solvePnPRefineLM(P,uv,K,None,rv.copy(),tv.copy())
    return cv2.Rodrigues(rv)[0], tv.ravel(), rms(cv2.Rodrigues(rv)[0],tv.ravel(),uv)
def emu_init(uv):
    mn=cv2.undistortPoints(uv.reshape(-1,1,2),K,None).reshape(-1,2)
    Mc=P.mean(axis=0); M0=P-Mc
    w,u,vt=cv2.SVDecomp(M0.T@M0)
    Rtr=vt.copy()
    if Rtr[0,2]**2+Rtr[1,2]**2 < 1e-10: Rtr=np.eye(3)
    if np.linalg.det(Rtr)<0: Rtr=-Rtr
    Ttr=-Rtr@Mc
    xy=((Rtr@P.T).T+Ttr)[:,:2].astype(np.float64)
    H=cv2.findHomography(xy.reshape(-1,1,2),mn.reshape(-1,1,2))[0]
    h1=H[:,0].copy(); h2=H[:,1].copy(); h3=H[:,2].copy()
    n1=np.linalg.norm(h1); n2=np.linalg.norm(h2)
    tinit=h3*(2/(n1+n2)); h1=h1/n1; h2=h2/n2; h3=np.cross(h1,h2)
    M=np.column_stack([h1,h2,h3]); rv,_=cv2.Rodrigues(M); Mrot=cv2.Rodrigues(rv)[0]
    tinit=tinit+Mrot@Ttr; Rinit=Mrot@Rtr
    return Rinit,tinit
th=25.; d=0.4; R0=rx(th); t0=np.array([0,0,d]); uv0,_=project(R0,t0)
N=300; sig=0.4
rec=[]
tstart=time.time()
for k in range(N):
    uv=uv0+rng.normal(0,sig,uv0.shape)
    ret,rvd,tvd=cv2.solvePnP(P,uv,K,None); Rd=rv2R(rvd); td=np.asarray(tvd).ravel(); ed=rms(Rd,td,uv)
    n,rs,ts,es=cv2.solvePnPGeneric(P,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    Rc=[rv2R(r) for r in rs]; tc=[np.asarray(t).ravel() for t in ts]; ec=[float(np.ravel(e)[0]) for e in es]
    # refine both candidates
    mins=[]; Rm=[]; tm=[]; em=[]
    for R,t in zip(Rc,tc):
        R2,t2,e2=refine(R,t,uv); Rm.append(R2); tm.append(t2); em.append(e2)
    # classify closest to truth by rotation; record default, candidates, mins
    a_true=[rotang(R,R0) for R in [Rd]+Rc+Rm]
    initR, initt=emu_init(uv)
    rec.append(dict(ad=a_true[0], ac=a_true[1:3], am=a_true[3:5], ec=ec, em=em, ed=ed, adinit=rotang(initR,R0), einit=rms(initR,initt,uv), amin=min(a_true[3:5]), adistmin=min(abs(a_true[0]-a_true[3]),abs(a_true[0]-a_true[4])), acinit=[rotang(Rc[0],initR),rotang(Rc[1],initR)], td=td, R=Rd, Rm=Rm, Rc=Rc))
print('elapsed',time.time()-tstart)
import collections
ad=np.array([r['ad'] for r in rec]); ac=np.array([r['ac'] for r in rec]); am=np.array([r['am'] for r in rec]); ec=np.array([r['ec'] for r in rec]); em=np.array([r['em'] for r in rec]); ed=np.array([r['ed'] for r in rec]); adinit=np.array([r['adinit'] for r in rec]); acinit=np.array([r['acinit'] for r in rec])
def stat(x): return np.percentile(x,[0,25,50,75,90,95,99,100])
print('default rot err',stat(ad))
print('cand rot err c0',stat(ac[:,0]),'c1',stat(ac[:,1]))
print('min rot err m0',stat(am[:,0]),'m1',stat(am[:,1]))
print('default rms',stat(ed)); print('cand errs e0',stat(ec[:,0]),'e1',stat(ec[:,1]))
print('min rms',stat(em[:,0]),'m1',stat(em[:,1]))
print('init rot err',stat(adinit))
print('init->cand angle [c0,c1] med',np.median(acinit,axis=0),'mean',np.mean(acinit,axis=0))
for cut in [1,2,5,10,15,20,25,30,35,40,45]: print('default rot err >',cut,':',int((ad>cut).sum()),'/',N)
print('default near M2 (ad - am[:,0] vs am[:,1])?')
# compare to which M: choose min by rotation
near=np.array([np.argmin([abs(r['ad']-r['am'][0]),abs(r['ad']-r['am'][1])]) for r in rec])
near2=np.array([np.argmin([abs(r['ad']-r['ac'][0]),abs(r['ad']-r['ac'][1])]) for r in rec])
print('default nearest candidate index',collections.Counter(near2),'nearest min index',collections.Counter(near))
print('candidate smaller err is farther truth count (rot):',int(np.sum((ac[:,1]+1e-9<ac[:,0]))),'/',N)
print('IPPE smaller err e0; e0 wrong candidate count',int(np.sum(ac[:,1]<ac[:,0])),'/',N)
print('default is very close (<.5deg) to M0/M1 counts',int(np.sum(am[:,0]<.5)),int(np.sum(am[:,1]<.5)))
print('default equal to candidate0 within .5deg',int(np.sum(ac[:,0]<.5)),'cand1',int(np.sum(ac[:,1]<.5)))
err_wrong=np.sum(ad>15); print('default wrong >15 deg',err_wrong)
print('default wrong >15 examples:')
for i,r in enumerate(rec):
    if ad[i]>15: print(i,'ad',ad[i],'am',r['am'],'ac',r['ac'],'ec',r['ec'],'em',r['em'],'ed',r['ed'],'adinit',r['adinit'])
print('ad quantiles for sig=',sig,'N',N)