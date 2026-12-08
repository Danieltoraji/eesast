# -*- coding: utf-8 -*-
"""study_5cm.py — 新参数（标签 5cm，深度 0.1-1.2m）下的数值研究"""
import numpy as np, cv2
np.set_printoptions(precision=4, suppress=True)
F=800.0; CX,CY=320.0,240.0
K=np.array([[F,0,CX],[0,F,CY],[0,0,1]],dtype=np.float64)
L=0.025  # 5cm tag
OBJ=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
def pose(tilt_deg,d): return np.array([np.radians(tilt_deg),0,0],dtype=np.float64), np.array([0.,0.,d])
def proj(rv,tv,noise=0.,seed=0):
    p,_=cv2.projectPoints(OBJ,rv,tv,K,None); p=p.reshape(-1,2)
    if noise>0:
        rng=np.random.default_rng(seed); p=p+rng.normal(0,noise,p.shape)
    return p
def rms(pts,rv,tv):
    p,_=cv2.projectPoints(OBJ,np.asarray(rv,dtype=np.float64),np.asarray(tv,dtype=np.float64),K,None)
    e=p.reshape(-1,2)-pts
    return float(np.sqrt(np.mean(np.sum(e*e,axis=1))))
def rot_deg(rv):
    R,_=cv2.Rodrigues(np.asarray(rv).reshape(3)); return R
def rdiff(a,b):
    Ra=rot_deg(a);Rb=rot_deg(b);d,_=cv2.Rodrigues(Rb@Ra.T);return float(np.degrees(np.linalg.norm(d)))
def solve2(pts):
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(OBJ,pts,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [np.ravel(x) for x in rvs],[np.ravel(x) for x in tvs],[float(np.ravel(e)[0]) for e in errs]

print("SETUP: f=800, cx,cy=320,240, 640x480, tag=5cm (L=0.025), depth 0.1-1.2 m")
print()
print("=== T0: 图像宽度 l=2fL/d, eps=L/d ===")
for d in [0.10,0.15,0.20,0.30,0.50,0.70,0.80,1.00,1.20]:
    print(f"d={d:.2f}  eps={L/d:.3f}  width={2*F*L/d:.1f}px")
print()
print("=== T1: noiseless second candidate (tilt 20deg) ===")
print("d\tIPPE_err1\tIPPE_err2\tmyrms_sol1\tmyrms_sol2\tLMrefine_rms\tangle_diff")
rows=[]
for d in [0.10,0.15,0.20,0.30,0.50,0.70,1.00,1.20]:
    rv,tv=pose(20,d); pts=proj(rv,tv)
    rvs,tvs,errs=solve2(pts)
    my1=rms(pts,rvs[0],tvs[0]); my2=rms(pts,rvs[1],tvs[1])
    r2,t2=cv2.solvePnPRefineLM(OBJ,pts,K,None,rvs[1].copy(),tvs[1].copy(),(cv2.TERM_CRITERIA_COUNT+cv2.TERM_CRITERIA_EPS,500,1e-14))
    lm=rms(pts,r2,t2)
    ang=rdiff(rvs[0],rvs[1])
    print(f"{d:.2f}\t{errs[0]:.4f}\t{errs[1]:.4f}\t{my1:.4f}\t{my2:.4f}\t{lm:.4f}\t{ang:.1f}")
    rows.append((d,my2,lm))
print()
print("=== T1b: G*d^2 for IPPE and LM-refined ===")
for d,my2,lm in rows:
    print(f"d={d:.2f}  IPPE*d^2={my2*d*d:.4f}  LM*d^2={lm*d*d:.4f}")
print()
print("=== T2: ordering flip prob & ambiguity (tilt 10deg, sigma=0.4, 300 seeds) ===")
print("d\tP(true branch has larger residual)\tmedian ambiguity\tmedian angle diff")
for d in [0.10,0.20,0.30,0.50,0.70,0.80,1.00,1.20]:
    rv,tv=pose(10,d); wrong=0;n=300;rats=[];angs=[]
    for s in range(n):
        pts=proj(rv,tv,0.4,s)
        rvs,tvs,errs=solve2(pts)
        a0=rdiff(rvs[0],rv);a1=rdiff(rvs[1],rv)
        e0,e1=errs[0],errs[1]
        good_er= e0 if a0<=a1 else e1
        bad_er = e1 if a0<=a1 else e0
        rats.append(min(e0,e1)/max(e0,e1)); angs.append(rdiff(rvs[0],rvs[1]))
        if good_er>bad_er: wrong+=1
    print(f"{d:.2f}\t{wrong/n:.2f}\t\t\t\t{np.median(rats):.2f}\t\t\t{np.median(angs):.1f}")
print()
print("=== T3: critical distance d* for sigma (G=c/d^2, c from IPPE at 20deg) ===")
c=np.mean([my2*d*d for d,my2,lm in rows]) if rows else 0
print("c(IPPE)=",round(c,4)," c(LM)=",round(np.mean([lm*d*d for d,my2,lm in rows]),4))
for sig in [0.1,0.2,0.3,0.4,0.5]:
    print(f"sigma={sig}: d* = sqrt(c/sigma) = {np.sqrt(c/sig):.2f} m")
