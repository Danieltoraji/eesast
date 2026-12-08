# -*- coding: utf-8 -*-
"""study_5cm_tables.py — 新参数下的完整数值表（统一误差口径：8 个像素残差的均方根）"""
import numpy as np, cv2
np.set_printoptions(precision=4, suppress=True)
F=800.0; CX,CY=320.0,240.0
K=np.array([[F,0,CX],[0,F,CY],[0,0,1]],dtype=np.float64)
L=0.025
OBJ=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
def pose(tilt_deg,d): return np.array([np.radians(tilt_deg),0,0],dtype=np.float64), np.array([0.,0.,d])
def proj(rv,tv,noise=0.,seed=0):
    p,_=cv2.projectPoints(OBJ,rv,tv,K,None); p=p.reshape(-1,2)
    if noise>0:
        rng=np.random.default_rng(seed); p=p+rng.normal(0,noise,p.shape)
    return p
def rms8(pts,rv,tv):
    p,_=cv2.projectPoints(OBJ,np.asarray(rv,dtype=np.float64),np.asarray(tv,dtype=np.float64),K,None)
    e=(p.reshape(-1,2)-pts).ravel()
    return float(np.sqrt(np.mean(e*e)))
def R_of(rv):
    R,_=cv2.Rodrigues(np.asarray(rv,dtype=np.float64).reshape(3)); return R
def rdiff(a,b):
    Ra=R_of(a);Rb=R_of(b);d,_=cv2.Rodrigues(Rb@Ra.T);return float(np.degrees(np.linalg.norm(d)))
def solve2(pts):
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(OBJ,pts,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [np.ravel(x) for x in rvs],[np.ravel(x) for x in tvs],[float(np.ravel(e)[0]) for e in errs]
def fit_w(pts, tilt_deg, d, w_grid):
    # 固定旋转为 tilt_deg，优化沿光轴平移 w，使 rms8 最小（网格+细化）
    rv=np.array([np.radians(tilt_deg),0,0],dtype=np.float64)
    best=None
    for w in w_grid:
        tv=np.array([0.,0.,d+w])
        e=rms8(pts,rv,tv)
        if best is None or e<best[0]: best=(e,w)
    w0=best[1]
    for it in range(60):
        step=0.02*max(1e-3,abs(w0))*0.1+1e-6 if it>0 else 0.01
        # golden-ish: try two sides with shrinking step
        step=max(1e-9, abs(w0)*1e-3 if it>0 else 0.01)
        for dw in (step,-step):
            tv=np.array([0.,0.,d+w0+dw]); e=rms8(pts,rv,tv)
            if e<best[0]: best=(e,w0+dw); w0=w0+dw
    return best[1],best[0]
print("=== T4: first-order compensation (tilt0=20deg, noiseless; per-coordinate RMS) ===")
print("d(m)\tdelta=5: w_first(cm) w_num(cm) rms_first(px) rms_num(px) | delta=10: same")
for d in [0.10,0.20,0.30,0.50,0.80,1.20]:
    rv,tv=pose(20,d); pts=proj(rv,tv)
    line=f"{d:.2f}"
    for delta_deg in [5,10]:
        delta=np.radians(delta_deg); s0=np.sin(np.radians(20)); c0=np.cos(np.radians(20))
        wf=d*delta*s0*c0/(1+c0*c0)
        rf=F*L*delta*s0/(d*np.sqrt(2*(1+c0*c0)))
        w_num,e_num=fit_w(pts,20-delta_deg,d,np.linspace(-0.6,0.6,1201))
        line+=f"\t{wf*100:.1f} {w_num*100:.1f} {rf:.3f} {e_num:.3f}"
    print(line)
print()
print("=== T5: Monte Carlo (sigma=0.5px, 200 runs) ===")
print("d\ttilt\tpose_std(deg)\tdepth_std(cm)\tcorr\tP95_disp(cm)\tfrac(pose<5deg & disp>10cm)")
for d in [0.2,0.5,1.2]:
    for tilt in [10,20]:
        rv,tv=pose(tilt,d); dt=[];dq=[];corr=[];disp=[]
        for s in range(200):
            pts=proj(rv,tv,0.5,s)
            rvs,tvs,errs=solve2(pts)
            # choose solution closest to truth
            a0=rdiff(rvs[0],rv); a1=rdiff(rvs[1],rv)
            i=0 if a0<=a1 else 1
            dt.append(rdiff(rvs[i],rv)); dq.append(abs(tvs[i][2]-d)*100); disp.append(np.linalg.norm(tvs[i]-tv)*100)
        print(f"{d:.2f}\t{tilt}\t{np.std(dt):.2f}\t\t{np.std(dq):.2f}\t\t{np.corrcoef(dt,dq)[0,1]:.2f}\t{np.percentile(disp,95):.1f}\t\t{np.mean((np.array(dt)<5)&(np.array(disp)>10))*100:.1f}%")
print()
print("=== T6: landscape profile (tilt0=20, noiseless, per-coordinate RMS) ===")
print("d\ttrue_rms\tflip_rms\tmid_rms\tmid_translation(cm)")
for d in [0.10,0.20,0.30,0.50,0.80,1.20]:
    rv,tv=pose(20,d); pts=proj(rv,tv)
    # 翻转解：把旋转改为 -20°，重新拟合平移
    rv_flip=np.array([np.radians(-20),0,0]); 
    w,e_flip=fit_w(pts,-20,d,np.linspace(-0.6,0.6,2401))
    # 路径中点：旋转 0°，拟合平移
    w2,e_mid=fit_w(pts,0,d,np.linspace(-0.6,0.6,2401))
    rvs,tvs,errs=solve2(pts)
    print(f"{d:.2f}\t{errs[0]:.4f}\t{e_flip:.2f}\t{e_mid:.2f}\t{abs(w2)*100:.1f}")
print()
print("=== T7: flip solution position error (noiseless) ===")
print("d\ttilt15 pos(cm) & angle | tilt30 | tilt45")
for d in [0.10,0.20,0.30,0.50,0.80,1.20]:
    line=f"{d:.2f}"
    for tilt in [15,30,45]:
        rv,tv=pose(tilt,d); pts=proj(rv,tv)
        rvs,tvs,errs=solve2(pts)
        if len(rvs)<2: line+="\t n/a"; continue
        pos=np.linalg.norm(tvs[1]-tvs[0])*100; ang=rdiff(rvs[0],rvs[1])
        line+=f"\t{pos:.1f}/{ang:.0f}"
    print(line)
print()
print("=== T8: sensitivities at d=0.2 and 0.8 (pixels per unit) ===")
for d in [0.2,0.8]:
    print(f"d={d}: lateral f/d={F/d:.0f} px/m; depth fL/d^2={F*L/d**2:.1f} px/m; tilt(20deg) fL*sin20/d={F*L*np.sin(np.radians(20))/d:.2f} px/rad")
