import numpy as np, cv2, math
np.set_printoptions(precision=12, suppress=True, linewidth=220)
f=800.0; cu=320.0; cv=240.0; L=0.025; d=0.4; th=25.0
K=np.array([[f,0,cu],[0,f,cv],[0,0,1.0]])
def Rx(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
obj=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
Rt=Rx(th); tt=np.array([0.,0.,d])
q=(Rt@obj.T).T+tt; uv=(K@q.T).T; uv=uv[:,:2]/uv[:,2:3]
print('uv=',repr(uv))
u=uv[:,0]-cu; v=uv[:,1]-cv; x=obj[:,0]; y=obj[:,1]
A=np.column_stack([x,y,np.ones(4)])
M=np.zeros((8,6)); M[:4,:3]=A; M[4:,3:]=A
print('rank M',np.linalg.matrix_rank(M),'shape',M.shape)
print('A^T A eig',np.linalg.eigvalsh(A.T@A)); print('M^T M eig',np.linalg.eigvalsh(M.T@M))
print('singvals M',np.linalg.svd(M,compute_uv=False))
print('consistent altern sum u',u[0]-u[1]-u[2]+u[3],'v',v[0]-v[1]-v[2]+v[3])
au=np.linalg.lstsq(A,u,rcond=None)[0]; av=np.linalg.lstsq(A,v,rcond=None)[0]
print('LS a=',au,av)
ru=A@au-u; rv=A@av-v; print('resid u',ru,'resid v',rv,'SSE',ru@ru+rv@rv,'rms8 LS',math.sqrt((ru@ru+rv@rv)/8))
C=np.array([[au[0],au[1]],[av[0],av[1]]])
print('C',repr(C)); svC=np.linalg.svd(C,compute_uv=False); print('svC',svC,'s',svC[0],'f/s',f/svC[0])
B=C/svC[0]; print('B',repr(B)); print('B singular values',np.linalg.svd(B,compute_uv=False))
al=math.sqrt(max(0,1-B[0,0]**2-B[0,1]**2)); beta=B[0,0]*B[1,0]+B[0,1]*B[1,1]
print('alpha',al,'beta',beta,'alpha^2',1-B[0,0]**2-B[0,1]**2)
rr=math.sqrt(max(0,1-B[1,0]**2-B[1,1]**2)); print('sqrt(1-row2norm2)',rr)
# construct two candidates
tx=au[2]/svC[0]; ty=av[2]/svC[0]; tz=f/svC[0]; tc=np.array([tx,ty,tz]); print('ortho t',repr(tc))
for sg in [1,-1]:
    r1=np.array([B[0,0],B[0,1],0.0]); r2=np.array([B[1,0],B[1,1],sg*rr]); r3=np.cross(r1,r2); Rc=np.vstack([r1,r2,r3])
    rrms=float(np.sqrt(np.mean((((K@((Rc@obj.T).T+tc).T).T[:,:2]/((Rc@obj.T).T+tc)[:,2:3])-uv).ravel()**2)))
    qq=(Rc@obj.T).T+tc; qq=(K@qq.T).T; p2=qq[:,:2]/qq[:,2:3]
    rms=float(np.sqrt(np.mean((p2-uv).ravel()**2)))
    print('ortho cand sg',sg,'rvecdeg',np.degrees(cv2.Rodrigues(Rc)[0].ravel()),'t mm',tc*1000,'rms8',rms,'angle to truth',math.degrees(math.acos(np.clip((np.trace(Rc@Rt.T)-1)/2,-1,1))))
# IPPE exact comparison
ok,rvs,tvs,errs=cv2.solvePnPGeneric(obj,uv,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
for i in range(2):
    Ri,_=cv2.Rodrigues(rvs[i].reshape(3)); ti=tvs[i].ravel(); qi=(Ri@obj.T).T+ti; uu=(K@qi.T).T; pp=uu[:,:2]/uu[:,2:3]
    print('IPPE',i,'rvecdeg',np.degrees(rvs[i].ravel()),'t mm',ti*1000,'errs',np.ravel(errs)[i],'rms8 recalc',np.sqrt(np.mean((pp-uv).ravel()**2)),'angle truth',np.degrees(cv2.Rodrigues(Ri@Rt.T)[0].ravel()))
    print('   o=',-Ri.T@ti)
# comparisons
o_ortho=[]; o_ippe=[];
for sg in [1,-1]:
    r1=np.array([B[0,0],B[0,1],0.0]); r2=np.array([B[1,0],B[1,1],sg*rr]); Rc=np.vstack([r1,r2,np.cross(r1,r2)]); o_ortho.append((Rc,tc,-Rc.T@tc))
for i in range(2):
    Ri,_=cv2.Rodrigues(rvs[i].reshape(3)); ti=tvs[i].ravel(); o_ippe.append((Ri,ti,-Ri.T@ti))
print('ortho opt centers',[o[2] for o in o_ortho]); print('ippe opt centers',[o[2] for o in o_ippe])
print('ortho sep',np.linalg.norm(o_ortho[0][2]-o_ortho[1][2]),'ippe sep',np.linalg.norm(o_ippe[0][2]-o_ippe[1][2]))
for i in range(2): print('pair',i,'ortho-vs-ippe t diff mm',np.linalg.norm(o_ortho[i][1]-o_ippe[i][1])*1000,'o diff mm',np.linalg.norm(o_ortho[i][2]-o_ippe[i][2])*1000,'R angle',np.degrees(np.linalg.norm(cv2.Rodrigues(o_ortho[i][0].T@o_ippe[i][0])[0])))
# random rotation checks for sv(B) and completion
rng=np.random.default_rng(1); errsmax=0; bad=0; n=1000
for _ in range(n):
    Q,_=np.linalg.qr(rng.normal(size=(3,3))); Q=Q*np.sign(np.linalg.det(Q));
    Bq=Q[:2,:2]; svq=np.linalg.svd(Bq,compute_uv=False); errsmax=max(errsmax,abs(svq[0]-1),abs(svq[1]-abs(Q[2,2])))
    a2=1-Bq[0,0]**2-Bq[0,1]**2; b2=Bq[0,0]*Bq[1,0]+Bq[0,1]*Bq[1,1]
    if a2>1e-12:
        for sg in [1,-1]:
            r1=np.array([Bq[0,0],Bq[0,1],sg*math.sqrt(a2)]); r2=np.array([Bq[1,0],Bq[1,1],-b2/(sg*math.sqrt(a2))]); Rq=np.vstack([r1,r2,np.cross(r1,r2)])
            if np.linalg.det(Rq)<0 or np.linalg.norm(Rq@Rq.T-np.eye(3))>1e-8: bad+=1
print('random rotations: max |sv-[1,|r33|]| =',errsmax,'bad completions',bad,'of',n)
# random check that candidate completions have B exactly
cnt=0
for _ in range(200):
    Q,_=np.linalg.qr(rng.normal(size=(3,3))); Q=Q*np.sign(np.linalg.det(Q)); Bq=Q[:2,:2]
    a2=1-Bq[0,0]**2-Bq[0,1]**2; b2=Bq[0,0]*Bq[1,0]+Bq[0,1]*Bq[1,1]
    if a2<1e-8: continue
    for sg in [1,-1]:
        r1=np.array([Bq[0,0],Bq[0,1],sg*math.sqrt(a2)]); r2=np.array([Bq[1,0],Bq[1,1],-b2/(sg*math.sqrt(a2))]); Rq=np.vstack([r1,r2,np.cross(r1,r2)])
        # rounded B match: top-left2
        if np.linalg.norm(Rq[:2,:2]-Bq)<1e-8: cnt+=1
print('completion B matches',cnt,'of 400')