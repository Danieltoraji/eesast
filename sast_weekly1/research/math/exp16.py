import numpy as np, cv2, math
np.set_printoptions(precision=9, suppress=True, linewidth=220)
f=800.; L=.025; d=.4; cu=320.; cv=240.
uv=np.array([[271.29,284.15],[368.71,284.15],[371.36,193.46],[268.64,193.46]])
x=np.array([-L,L,L,-L]); y=np.array([L,L,-L,-L]); A=np.column_stack([x,y,np.ones(4)])
u=uv[:,0]-cu; v=uv[:,1]-cv
au=np.linalg.lstsq(A,u,rcond=None)[0]; av=np.linalg.lstsq(A,v,rcond=None)[0]; C=np.array([[au[0],au[1]],[av[0],av[1]]]); sv=np.linalg.svd(C,compute_uv=False); B=C/sv[0]
print('au',au,'av',av); print('C',C,'sv',sv,'B',B)
al2=1-B[0,0]**2-B[0,1]**2; beta=B[0,0]*B[1,0]+B[0,1]*B[1,1]; print('alpha2',al2,'beta',beta,'row2rem',1-B[1,0]**2-B[1,1]**2,'beta2/alpha2',beta**2/al2)
print('consistency u',u[0]-u[1]-u[2]+u[3],'v',v[0]-v[1]-v[2]+v[3])
# IPPE on rounded pixels
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float); K=np.array([[f,0,cu],[0,f,cv],[0,0,1.]])
ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
for i in range(2): print('ippe',i,np.degrees(rvs[i].ravel()),tvs[i].ravel()*1000,np.ravel(errs)[i])