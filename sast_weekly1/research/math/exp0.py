import numpy as np, cv2, math
np.set_printoptions(precision=8, suppress=True, linewidth=200)
f=800.0; cu=320.0; cv=240.0; L=0.025; d=0.4; th=25.0; t=np.radians(th)
K=np.array([[f,0,cu],[0,f,cv],[0,0,1.0]])
def Rx(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])
R=Rx(t); tv=np.array([0,0,d])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
P=(R@obj.T).T+tv
uv=K@P.T; uv=(uv[:2]/uv[2]).T
print('proj',uv)
ok,rv,tvs,errs=cv2.solvePnPGeneric(obj,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
print('ok',ok,'errs',errs.ravel())
for i in range(len(rv)):
    Ri,_=cv2.Rodrigues(rv[i]); ti=tvs[i].ravel()
    print('IPPE',i,'rvec',rv[i].ravel(),'t',ti)
    print('R=',Ri)
    print('o=-R^T t', -Ri.T@ti)
    q=(Ri@obj.T).T+ti; pr=K@q.T; pr=(pr[:2]/pr[2]).T
    rms=math.sqrt(np.mean(np.sum((pr-uv)**2,axis=1)))
    print('recomp RMS',rms,'sse',np.sum((pr-uv)**2))
    # rotation angle from truth & relative angle
    Rd=Ri@R.T; ang=math.degrees(math.acos(max(-1,min(1,(np.trace(Rd)-1)/2))))
    print('angle to Rtruth',ang,'trace',np.trace(Rd))
    print('dt',ti-tv,'do',(-Ri.T@ti)-(-R.T@tv), 'norm dt',np.linalg.norm(ti-tv),'norm do',np.linalg.norm((-Ri.T@ti)-(-R.T@tv)))
print('rvec truth',cv2.Rodrigues(R)[0].ravel())