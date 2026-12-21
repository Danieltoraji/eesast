import numpy as np, cv2, math
from scipy.optimize import minimize_scalar
f=800.0; L=0.025; K=np.array([[f,0,320.0],[0,f,240.0],[0,0,1.0]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def rms(R,t,uv): return float(np.sqrt(np.mean((proj(R,t)-uv).ravel()**2)))
th0=20.0; Rt=Rx(th0); tt=np.array([0.,0.,1.0])
print('G.1 strict compensation table (theta0 assumed 20 deg):')
for d in [0.20,0.50,0.80,1.20]:
  for delta_deg in [5.0,10.0]:
    uv0=proj(Rt,np.array([0.,0.,d]))
    th=th0-delta_deg; R2=Rx(th)
    def fobj(w): return rms(R2,np.array([0.,0.,d+w]),uv0)
    r=minimize_scalar(fobj,bounds=(-0.1,0.1),method='bounded',options={'xatol':1e-12})
    # formulas
    s0=np.sin(np.radians(th0)); c0=np.cos(np.radians(th0)); dl=np.radians(delta_deg)
    wstar=d*dl*s0*c0/(1+c0*c0); rmsstar=f*L*dl*s0/(d*np.sqrt(2*(1+c0*c0)))
    print(f'd={d:.2f} delta={delta_deg:4.1f}: w_formula={wstar*100:.3f}cm w_num={r.x*100:.3f}cm rms_formula={rmsstar:.3f} rms_num={r.fun:.3f}')