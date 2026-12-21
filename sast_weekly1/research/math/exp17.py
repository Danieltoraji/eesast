import numpy as np, cv2, math
f=800.; L=.025; K=np.array([[f,0,320.],[0,f,240.],[0,0,1.]]); obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; u=(K@q.T).T; return u[:,:2]/z
def angle(Ra,Rb):
    w,_=cv2.Rodrigues(Ra.T@Rb); return float(np.degrees(np.linalg.norm(w.ravel())))
def cands(uv):
    for sc in [1.,10.,.1,100.]:
        ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj*sc,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        es=np.array([float(np.ravel(e)[0]) for e in errs])
        if len(rvs)==2 and np.all(np.isfinite(es)):
            Rs=[cv2.Rodrigues(r.reshape(3))[0] for r in rvs]; ts=[t.ravel()/sc for t in tvs]
            if all(np.isfinite(R).all() for R in Rs): return Rs,ts,es
    return None
rng=np.random.default_rng(777); sig=.4; N=300; th=10.; Rt=Rx(th)
print('G.3 upper table recheck theta=10, N=300 independent seed')
for d in [.3,.5,.7,.8,1.0,1.2]:
    uv0=proj(Rt,np.array([0.,0.,d])); amb=[]; wrong=0; ties=0; angs=[]; skip=0
    for k in range(N):
        uv=uv0+rng.normal(0,sig,size=uv0.shape); r=cands(uv)
        if r is None: skip+=1; continue
        Rs,ts,es=r; a=[angle(R,Rt) for R in Rs]; good=int(np.argmin(a)); bad=1-good
        amb.append(min(es)/max(es)); angs.append(angle(Rs[0],Rs[1]))
        if abs(es[good]-es[bad])<1e-12: ties+=1
        elif es[good]>es[bad]: wrong+=1
    print(f'd={d:.2f} med_amb={np.median(amb):.3f} wrong/(N-ties)={wrong/(N-ties):.3f} ties={ties} skip={skip} med_pair_angle={np.median(angs):.1f}')