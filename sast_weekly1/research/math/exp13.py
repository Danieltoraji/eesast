import numpy as np, math
f=800.0; L=0.025; d=.4; th=25.0
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
q=(Rx(th)@obj.T).T+np.array([0.,0.,d]); uv=(q[:,:2]/q[:,2:3])*f+np.array([320.,240.])
x=obj[:,0]; y=obj[:,1]; A=np.column_stack([x,y,np.ones(4)]); u=uv[:,0]-320; v=uv[:,1]-240
for idx in ([0,1,2],[0,1,3],[0,2,3],[1,2,3]):
    au=np.linalg.solve(A[idx],u[idx]); av=np.linalg.solve(A[idx],v[idx]); C=np.array([[au[0],au[1]],[av[0],av[1]]])
    sv=np.linalg.svd(C,compute_uv=False); B=C/sv[0]; al2=1-B[0,0]**2-B[0,1]**2; beta=B[0,0]*B[1,0]+B[0,1]*B[1,1]; rhs=1-B[1,0]**2-B[1,1]**2
    print(idx,'C',C.ravel(),'sv',sv,'alpha',math.sqrt(max(al2,0)),'beta',beta,'rhs',rhs,'beta2/alpha2',beta**2/al2 if al2>0 else None,'compatgap',rhs-beta**2/al2 if al2>0 else None)