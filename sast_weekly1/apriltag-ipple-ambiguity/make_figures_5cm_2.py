# -*- coding: utf-8 -*-
"""make_figures_5cm_2.py — 图 4（代价函数剖面）与图 5（两个极小的残差差随距离）"""
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]; plt.rcParams["axes.unicode_minus"]=False
F=800.0; CX,CY=320.0,240.0
K=np.array([[F,0,CX],[0,F,CY],[0,0,1]],dtype=np.float64)
L=0.025
OBJ=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
def pose(tilt,d): return np.array([np.radians(tilt),0,0],dtype=np.float64), np.array([0.,0.,d])
def proj(rv,tv,noise=0.,seed=0):
    p,_=cv2.projectPoints(OBJ,rv,tv,K,None); p=p.reshape(-1,2)
    if noise>0:
        rng=np.random.default_rng(seed); p=p+rng.normal(0,noise,p.shape)
    return p
def rms8(pts,R,t):
    R=np.asarray(R,dtype=np.float64)
    if R.size==9:
        p,_=cv2.projectPoints(OBJ,R,np.asarray(t,dtype=np.float64),K,None)
    else:
        Rm,_=cv2.Rodrigues(R.reshape(3))
        p,_=cv2.projectPoints(OBJ,Rm,np.asarray(t,dtype=np.float64),K,None)
    e=(p.reshape(-1,2)-pts).ravel(); return float(np.sqrt(np.mean(e*e)))
def R_of(rv):
    R,_=cv2.Rodrigues(np.asarray(rv,dtype=np.float64).reshape(3)); return R
def logR(R):
    rv,_=cv2.Rodrigues(R); return rv.ravel()
def expR(w):
    R,_=cv2.Rodrigues(np.asarray(w,dtype=np.float64)); return R
def rdiff_deg(a,b):
    Ra=R_of(a) if np.size(a)==3 else np.asarray(a); Rb=R_of(b) if np.size(b)==3 else np.asarray(b)
    d,_=cv2.Rodrigues(Rb@Ra.T); return float(np.degrees(np.linalg.norm(d)))
def solve2(pts):
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(OBJ,pts,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [np.ravel(x) for x in rvs],[np.ravel(x) for x in tvs],[float(np.ravel(e)[0]) for e in errs]
def fit_t(pts,R,t0):
    t=np.asarray(t0,dtype=np.float64).copy()
    for it in range(100):
        e0=proj(R,t).ravel()-pts.ravel()
        J=np.zeros((8,3)); eps=1e-7
        for i in range(3):
            dt=np.zeros(3); dt[i]=eps
            J[:,i]=(proj(R,t+dt).ravel()-proj(R,t-dt).ravel())/(2*eps)
        dx,_,_,_=np.linalg.lstsq(J,-e0,rcond=None); t=t+dx
        if np.linalg.norm(dx)<1e-13: break
    return t
print("=== landscape profile (tilt 20deg, noiseless, per-coordinate RMS) ===")
print("d\ttrue_flip_err\tflip_err\tmidpoint_err\tmid_t_drag(cm)\tpath_max_err")
data={}
for d in [0.10,0.20,0.30,0.40,0.60,0.80,1.00,1.20]:
    rv,tv=pose(20,d); pts=proj(rv,tv)
    rvs,tvs,errs=solve2(pts)
    R1,R2=R_of(rvs[0]),R_of(rvs[1]); wd=logR(R2@R1.T)
    ss=np.linspace(0,1,101); curve=[]; drags=[]
    for s in ss:
        Rt=expR(s*wd)@R1
        tt=fit_t(pts,Rt,tvs[0] if s<0.5 else tvs[1])
        curve.append(rms8(pts,Rt,tt)); drags.append(np.linalg.norm(tt-tvs[0])*100)
    curve=np.array(curve); drags=np.array(drags)
    mid=curve[50]; drag=drags[50]; mx=curve.max()
    print(f"{d:.2f}\t{errs[0]:.3f}/{errs[1]:.3f}\t{curve[-1]:.3f}\t\t{mid:.2f}\t\t{drag:.1f}\t\t{mx:.2f}")
    data[d]=(ss,curve)
print()
print("=== G(d) (second minimum residual, per-coordinate RMS) tilt=20 ===")
ds=np.linspace(0.10,1.30,25); G=[]
for d in ds:
    rv,tv=pose(20,d); pts=proj(rv,tv); rvs,tvs,errs=solve2(pts)
    G.append(errs[1] if len(errs)>1 else 0.0)
G=np.array(G); print("d*G*d^2 median:",np.median(G*ds**2))
np.save("G_vs_d.npy",np.vstack([ds,G]))
print()
print("=== flip probability vs d (sigma=0.4, tilt=10, 300 seeds) ===")
ds2=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2]
flip=[];amb=[]
for d in ds2:
    rv,tv=pose(10,d); wrong=0;n=300;rat=[]
    for s in range(n):
        pts=proj(rv,tv,0.4,s); rvs,tvs,errs=solve2(pts)
        a0=rdiff_deg(rvs[0],rv); a1=rdiff_deg(rvs[1],rv)
        eg=e0=errs[0]; eb=errs[1]
        if a0<=a1: eg,eb=errs[0],errs[1]
        else: eg,eb=errs[1],errs[0]
        rat.append(min(errs)/max(errs))
        if eg>eb: wrong+=1
    flip.append(wrong/n); amb.append(np.median(rat))
    print(f"d={d:.1f}  flip={wrong/n:.2f}  amb={np.median(rat):.2f}")
np.save("flip_vs_d.npy",np.vstack([ds2,flip,amb]))

# ---- fig4
fig,ax=plt.subplots(figsize=(7.6,4.2))
cols={0.20:"#8fb3d9",0.40:"#4a86c5",0.80:"#1f5f9e",1.20:"#0b2f55"}
for d,(ss,curve) in data.items():
    if d in cols:
        ax.plot(ss,curve,color=cols[d],lw=1.8,label=f"{d*100:.0f} cm")
ax.axhline(0.3,ls="--",color="gray"); ax.text(0.55,0.42,"典型角点噪声 0.3 px",fontsize=8)
ax.set_ylim(0,8); ax.set_xlabel("沿“真解 → 第二个候选位姿”的旋转插值（0=真解，1=第二候选）")
ax.set_ylabel("重新优化平移后的重投影误差（px）"); ax.set_title("代价函数沿两个极小之间路径的剖面"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures_5cm/fig4_landscape.png",dpi=180); plt.close(fig)

# ---- fig5
fig,axs=plt.subplots(1,2,figsize=(12,3.9))
ax=axs[0]
for sig,c in [(0.2,"#7fb3d5"),(0.3,"#f5b041"),(0.4,"#e07b28"),(0.5,"#c0392b")]:
    ax.axhline(sig,ls="--",color=c,lw=1.2,label=f"噪声 σ={sig}px")
ax.plot(ds,G,'o-',color="#1f6fb2",ms=3,label="第二个极小的残差 G(d)")
ax.set_xlabel("距离 d (m)"); ax.set_ylabel("重投影误差（px）"); ax.set_ylim(0,3); ax.set_xlim(0.1,1.3)
ax.set_title("(a) G(d) 与噪声的比较（倾斜 20°）"); ax.legend(fontsize=8)
ax=axs[1]
ax.plot(ds2,flip,'o-',color="#c0392b",ms=3,label="选错分支的概率（模拟）")
ax.set_xlabel("距离 d (m)"); ax.set_ylabel("选错概率",color="#c0392b"); ax.set_ylim(0,0.6); ax.set_xlim(0.1,1.3)
ax2=ax.twinx(); ax2.plot(ds2,amb,'s--',color="#1f6fb2",ms=2,label="歧义度（中位数）"); ax2.set_ylabel("歧义度",color="#1f6fb2"); ax2.axhline(0.2,ls=":",color="k")
ax.set_title("(b) 歧义度与选错概率随距离的变化（σ=0.4px，倾斜 10°）")
fig.tight_layout(); fig.savefig("figures_5cm/fig5_gap_and_flip.png",dpi=180); plt.close(fig)
print("fig4-5 done")
