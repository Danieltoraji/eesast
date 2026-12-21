import numpy as np, cv2, math, json
from scipy.optimize import least_squares
np.set_printoptions(precision=6, suppress=True, linewidth=220)
f=800.0; L=0.025; K=np.array([[f,0,320.0],[0,f,240.0],[0,0,1.0]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def rms(R,t,uv): return float(np.sqrt(np.mean((proj(R,t)-uv).ravel()**2)))
def angle(Ra,Rb):
    w,_=cv2.Rodrigues(Ra.T@Rb); return float(np.degrees(np.linalg.norm(w.ravel())))
def cands_from(uv):
    for sc in [1.0,10.0,0.1,100.0,1000.0]:
        try: ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj*sc,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
        except cv2.error: continue
        if len(rvs)!=2: continue
        es=np.array([float(np.ravel(e)[0]) for e in errs])
        if not np.all(np.isfinite(es)): continue
        Rs=[cv2.Rodrigues(r.reshape(3))[0] for r in rvs]; ts=[t.ravel()/sc for t in tvs]
        if not all(np.isfinite(R).all() and np.isfinite(t).all() for R,t in zip(Rs,ts)): continue
        return Rs,ts,es
    return None
def refine(R0,t0,uv):
    rv=cv2.Rodrigues(R0)[0].copy(); tv=t0.reshape(3,1).copy()
    cv2.solvePnPRefineLM(obj,uv,K,None,rv,tv)
    R,_=cv2.Rodrigues(rv); t=tv.ravel(); return R,t,rms(R,t,uv)
d=1.2; th=2.0; sig=0.4
Rt=Rx(th); tt=np.array([0.,0.,d]); uv0=proj(Rt,tt)
rng=np.random.default_rng(20261221); N=300
out=[]; skip=0
for k in range(N):
    uv=uv0+rng.normal(0,sig,size=uv0.shape); r=cands_from(uv)
    if r is None: skip+=1; continue
    Rs,ts,es=r
    aa=[angle(R,Rt) for R in Rs]; good=int(np.argmin(aa))
    flip=int(np.argmin(es)!=good)
    m1=refine(Rs[0],ts[0],uv); m2=refine(Rs[1],ts[1],uv)
    # candidate errors sorted near/far by rotation
    o=[-Rs[i].T@ts[i] for i in range(2)]
    oc=[np.linalg.norm(o[i]-(-Rt.T@tt)) for i in range(2)]
    out.append(dict(flip=flip, a_near=min(aa), a_far=max(aa), oc_near=oc[int(np.argmin(aa))], oc_far=oc[int(np.argmax(aa))],
                    pair_ang=angle(Rs[0],Rs[1]), pair_o=np.linalg.norm(o[0]-o[1]),
                    m_ang=angle(m1[0],m2[0]), m_o=np.linalg.norm(-m1[0].T@m1[1]+m2[0].T@m2[1]),
                    m1_rms=m1[2], m2_rms=m2[2], m1_ang=angle(m1[0],Rt), m2_ang=angle(m2[0],Rt),
                    m1_o=np.linalg.norm(-m1[0].T@m1[1]+Rt.T@tt), m2_o=np.linalg.norm(-m2[0].T@m2[1]+Rt.T@tt),
                    e1=float(es[0]), e2=float(es[1]), good=good))
print('N used',len(out),'skip',skip)
def stat(key):
    a=np.array([q[key] for q in out]); print(f'{key:10s} med {np.median(a):8.4f} p25 {np.percentile(a,25):8.4f} p75 {np.percentile(a,75):8.4f} min {a.min():8.4f} max {a.max():8.4f}')
for k in ['flip','a_near','a_far','oc_near','oc_far','pair_ang','pair_o','m_ang','m_o','m1_ang','m2_ang','m1_o','m2_o','m1_rms','m2_rms']: stat(k)
print('flip rate',np.mean([q['flip'] for q in out]))
two=sum(1 for q in out if q['m_ang']>1.0); print('two distinct minima (>1deg):',two,'/',len(out))
print('RMS-good candidate -> LM: median angle err', np.median([q['m1_ang'] if q['good']==0 else q['m2_ang'] for q in out]), 'median oc err',np.median([q['m1_o'] if q['good']==0 else q['m2_o'] for q in out]))
print('far-from-truth quantiles (ordered minima):', np.percentile([max(q['m1_ang'],q['m2_ang']) for q in out],[25,50,75]), np.percentile([max(q['m1_o'],q['m2_o']) for q in out],[25,50,75]))
print('near-to-truth quantiles (ordered minima):', np.percentile([min(q['m1_ang'],q['m2_ang']) for q in out],[25,50,75]), np.percentile([min(q['m1_o'],q['m2_o']) for q in out],[25,50,75]))
print('per-trial example two-basin:')
for q in [q for q in out if q['m_ang']>5][:5]: print({k:(round(v,4) if isinstance(v,(float,np.floating)) else v) for k,v in q.items()})
json.dump(out,open(r'F:\working\eesast\sast_weekly1\research\math\theta2_d12_stats.json','w'))
print('saved json')