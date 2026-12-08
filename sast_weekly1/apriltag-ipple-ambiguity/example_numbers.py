import numpy as np, cv2
np.set_printoptions(precision=6, suppress=True)
F=800.0; K=np.array([[F,0,320],[0,F,240],[0,0,1]],dtype=np.float64)
L=0.025; OBJ=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
d=0.40; tilt=25.0
rv=np.array([np.radians(tilt),0,0]); tv=np.array([0.,0.,d])
pts,_=cv2.projectPoints(OBJ,rv,tv,K,None); pts=pts.reshape(-1,2)
print("pixels (p1..p4):"); print(pts)
R,_=cv2.Rodrigues(rv)
H=K@np.column_stack([R[:,0],R[:,1],tv])
print("H (up to scale):"); print(H)
M=np.linalg.inv(K)@H
print("lambda=|m1|:",np.linalg.norm(M[:,0]))
ok,rvs,tvs,errs=cv2.solvePnPGeneric(OBJ,pts,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
print("cand1 err",float(np.ravel(errs[0])[0]),"rvec",np.ravel(rvs[0]),"tvec",np.ravel(tvs[0]))
print("cand2 err",float(np.ravel(errs[1])[0]),"rvec",np.ravel(rvs[1]),"tvec",np.ravel(tvs[1]))
# orthographic projections for +/-25
s=F/d
for th in [25,-25]:
    c=np.cos(np.radians(th))
    u=s*OBJ[:,0]+320; v=s*OBJ[:,1]*c+240
    print(f"orthographic tilt {th:+d}: u={np.round(u,3)} v={np.round(v,3)}")
