import numpy as np, cv2, math
np.set_printoptions(precision=6, suppress=True, linewidth=220)
f=800.0; L=0.025; K=np.array([[f,0,320.0],[0,f,240.0],[0,0,1.0]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def rms(R,t,uv): return float(np.sqrt(np.mean((proj(R,t)-uv).ravel()**2)))
def grad(R,t,uv):
    def rv(x):
        Rr,_=cv2.Rodrigues(x[:3]); return (proj(Rr@R,t+x[3:])-uv).ravel()
    r0=rv(np.zeros(6)); J=np.zeros((8,6)); h=1e-6/2
    for k in range(6):
        e=np.zeros(6); e[k]=h; J[:,k]=(rv(e)-rv(-e))/(2*h)
    return 2*J.T@r0, 2*J.T@J
d=1.2; th=2.0; sig=0.4
Rt=Rx(th); tt=np.array([0.,0.,d]); uv0=proj(Rt,tt)
rng=np.random.default_rng(20261221)
for k in range(4):
    uv=uv0+rng.normal(0,sig,size=uv0.shape)
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    print('trial',k,'errs',np.ravel(errs))
    for i in range(2):
        print('  C',i,'rvecdeg',np.degrees(rvs[i].ravel()),'tmm',tvs[i].ravel()*1000)
    ms=[]
    for i in range(2):
        rv=rvs[i].copy(); tv=tvs[i].copy(); cv2.solvePnPRefineLM(obj,uv,K,None,rv,tv)
        R,_=cv2.Rodrigues(rv); ms.append((R,tv.ravel(),rv))
        g,H=grad(R,tv.ravel(),uv); w=np.linalg.eigvalsh(H)
        print('   M',i,'rvecdeg',np.degrees(rv.ravel()),'tmm',tv.ravel()*1000,'rms',rms(R,tv.ravel(),uv),'|grad|',np.linalg.norm(g),'eigH',w)
    print('   pair angle',np.degrees(np.linalg.norm(cv2.Rodrigues(ms[0][0].T@ms[1][0])[0])))