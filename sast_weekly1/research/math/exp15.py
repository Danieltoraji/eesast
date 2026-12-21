import numpy as np, cv2, math
np.set_printoptions(precision=6, suppress=True, linewidth=220)
f=800.; L=.025; d=.4; K=np.array([[f,0,320.],[0,f,240.],[0,0,1.]])
def Rx(a):
    c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a):
    c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rz(a):
    c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
def test(R,t):
    q=(R@obj.T).T+t; z=q[:,2:3]; uv=(K@q.T).T; uv=uv[:,:2]/z
    u=uv[:,0]-320; v=uv[:,1]-240; x=obj[:,0]; y=obj[:,1]; A=np.column_stack([x,y,np.ones(4)])
    au=np.linalg.lstsq(A,u,rcond=None)[0]; av=np.linalg.lstsq(A,v,rcond=None)[0]; C=np.array([[au[0],au[1]],[av[0],av[1]]]); sv=np.linalg.svd(C,compute_uv=False); B=C/sv[0]
    al2=1-B[0,0]**2-B[0,1]**2; beta=B[0,0]*B[1,0]+B[0,1]*B[1,1]; rhs=1-B[1,0]**2-B[1,1]**2
    print('R=',R.ravel(),'t',t); print(' C=',C.ravel(),'sv',sv,'B=',B.ravel()); print(' alpha2',al2,'compatgap',rhs-beta**2/al2 if al2>0 else 'alpha0')
test(Rx(np.radians(25)),np.array([0,0,.4]))
test(Rx(np.radians(20))@Ry(np.radians(15)),np.array([0,0,.4]))
test(Rz(np.radians(10))@Rx(np.radians(20)),np.array([.02,.01,.4]))
test(Rx(np.radians(25))@Rz(np.radians(20)),np.array([0,0,.4]))