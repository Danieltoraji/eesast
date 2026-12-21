import numpy as np, cv2, math
f=800.0; L=0.025; K=np.array([[f,0,320.0],[0,f,240.0],[0,0,1.0]]); obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def proj(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; x=(K@q.T).T; return x[:,:2]/z
def jac(R,t,uv):
    def rv(x):
        Rr,_=cv2.Rodrigues(x[:3]); return (proj(Rr@R,t+x[3:])-uv).ravel()
    J=np.zeros((8,6)); h=1e-6/2
    for k in range(6):
        e=np.zeros(6); e[k]=h; J[:,k]=(rv(e)-rv(-e))/(2*h)
    return J
for th,d in [(25.,.4),(0.,.4),(20.,.4)]:
    R=Rx(th); t=np.array([0.,0.,d]); uv=proj(R,t); J=jac(R,t,uv); sv=np.linalg.svd(J,compute_uv=False)
    print('th',th,'d',d,'sv',sv, 'min2',sv[-2:], 'cond',sv[0]/sv[-1])
    C=np.linalg.inv(J.T@J); print('  cov diag sqrt (sigma=1):',np.sqrt(np.diag(C)), 'degrees rot',np.degrees(np.sqrt(np.diag(C)[:3])))
    # alternate param scaling t by d
    J2=J.copy(); J2[:,3:]*=d; s2=np.linalg.svd(J2,compute_uv=False); print('  scaled t by d, cond',s2[0]/s2[-1], 'min2',s2[-2:])
    # column normalized -> correlation?
    Jn=J/np.linalg.norm(J,axis=0); sn=np.linalg.svd(Jn,compute_uv=False); print('  col norm cond',sn[0]/sn[-1])