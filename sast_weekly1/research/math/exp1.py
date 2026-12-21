import numpy as np, cv2, math
np.set_printoptions(precision=10, suppress=True, linewidth=220)
f=800.0; cu=320.0; cv=240.0; L=0.025; d=0.4; th=25.0; t=np.radians(th)
K=np.array([[f,0,cu],[0,f,cv],[0,0,1.0]])
def Rx(a):
    c,s=math.cos(a),math.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
R=Rx(t); tv=np.array([0,0,d])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
P=(R@obj.T).T+tv; uv=(K@P.T); uv=(uv[:2]/uv[2]).T
print('pixel uv high precision:'); print(repr(uv))
u=uv[:,0]-cu; v=uv[:,1]-cv; x=obj[:,0]; y=obj[:,1]
A=np.column_stack([x,y,np.ones(4)])
print('A rank',np.linalg.matrix_rank(A),'det ATA',np.linalg.det(A.T@A))
print('A=',A)
print('consistency alternating u', u[0]-u[1]-u[2]+u[3], ' v', v[0]-v[1]-v[2]+v[3])
for arr,name in [(u,'u'),(v,'v')]:
    coef,res,rank,sv=np.linalg.lstsq(A,arr,rcond=None)
    print(name,'ls coeff',coef,'residual',res, 'sv',sv)
au=np.linalg.lstsq(A,u,rcond=None)[0]; av=np.linalg.lstsq(A,v,rcond=None)[0]
a11,a12,taux=au; a21,a22,tauy=av
C=np.array([[a11,a12],[a21,a22]])
print('C=',C); print('sv C',np.linalg.svd(C,compute_uv=False))
sv=np.linalg.svd(C,compute_uv=False); s=sv[0]
B=C/s
print('s',s,'B',B)
al=np.sqrt(max(0,1-B[0,0]**2-B[0,1]**2)); beta=B[0,0]*B[1,0]+B[0,1]*B[1,1]
print('alpha',al,'beta',beta, 'row2 norm2', B[1,0]**2+B[1,1]**2, '1-beta^2/alpha^2', 1-beta**2/al**2 if al else None)
# completion branches via general formula for alpha>0
cands=[]
for sgn in [+1,-1]:
    r13=sgn*al; r23=-beta/r13 if al>1e-15 else None
    print('branch',sgn,'r13',r13,'r23',r23)
# handle alpha=0 separately: r13=0, r23=+-sqrt(1-b21^2-b22^2)
if al<1e-12:
    rr=math.sqrt(max(0,1-B[1,0]**2-B[1,1]**2))
    for sgn in [+1,-1]:
        r13=0.0; r23=sgn*rr
        r1=np.array([B[0,0],B[0,1],r13]); r2=np.array([B[1,0],B[1,1],r23]); r3=np.cross(r1,r2)
        Rc=np.vstack([r1,r2,r3]); cands.append(Rc)
        print('cand R sgn',sgn); print(Rc); print('det',np.linalg.det(Rc),'orth err',np.linalg.norm(Rc@Rc.T-np.eye(3)))
else:
    for sgn in [+1,-1]:
        r13=sgn*al; r23=-beta/r13
        r1=np.array([B[0,0],B[0,1],r13]); r2=np.array([B[1,0],B[1,1],r23]); r3=np.cross(r1,r2)
        cands.append(np.vstack([r1,r2,r3]))
for i,Rc in enumerate(cands):
    tx=taux/s; ty=tauy/s; tz=f/s
    tc=np.array([tx,ty,tz])
    q=(Rc@obj.T).T+tc; pr=(K@q.T); pr=(pr[:2]/pr[2]).T
    rms=math.sqrt(np.mean(np.sum((pr-uv)**2,axis=1))); rms8=math.sqrt(np.mean((pr-uv).ravel()**2))
    print('ORTHO cand',i,'rms(point)',rms,'rms8',rms8,'t',tc,'angle to truth',math.degrees(math.acos(max(-1,min(1,(np.trace(Rc@R.T)-1)/2)))))
    print(Rc)
    print('rvec',cv2.Rodrigues(Rc)[0].ravel())
    print('o',-Rc.T@tc)
# Also try the exact-solve alternative: solve 3 eqs per coordinate (first 3 corners), then pipeline
for idx in ([0,1,2],[0,1,3],[0,2,3],[1,2,3]):
    cu_=np.linalg.solve(A[idx],u[idx]); cv_=np.linalg.solve(A[idx],v[idx])
    C2=np.array([[cu_[0],cu_[1]],[cv_[0],cv_[1]]]); s2=np.linalg.svd(C2,compute_uv=False)[0]; B2=C2/s2
    al2=np.sqrt(max(0,1-B2[0,0]**2-B2[0,1]**2)); print('3-corner set',idx,'s',s2,'B',B2.ravel(),'alpha',al2)