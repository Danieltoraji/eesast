# -*- coding: utf-8 -*-
"""fig2（单图版）：歧义度与两候选姿态差随倾斜角的变化"""
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]; plt.rcParams["axes.unicode_minus"]=False
F=800.0; K=np.array([[F,0,320],[0,F,240],[0,0,1]],dtype=np.float64)
L=0.025; OBJ=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
def pose(tilt,d): return np.array([np.radians(tilt),0,0],dtype=np.float64), np.array([0.,0.,d])
def proj(rv,tv,noise=0.,seed=0):
    p,_=cv2.projectPoints(OBJ,rv,tv,K,None); p=p.reshape(-1,2)
    if noise>0:
        rng=np.random.default_rng(seed); p=p+rng.normal(0,noise,p.shape)
    return p
def R_of(rv):
    R,_=cv2.Rodrigues(np.asarray(rv).reshape(3)); return R
def rdiff(a,b):
    Ra=R_of(a);Rb=R_of(b);d,_=cv2.Rodrigues(Rb@Ra.T);return float(np.degrees(np.linalg.norm(d)))
def solve2(pts):
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(OBJ,pts,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [np.ravel(x) for x in rvs],[np.ravel(x) for x in tvs],[float(np.ravel(e)[0]) for e in errs]
tilts=np.arange(0,46,2); amb_med=[]; sep_med=[]
for tilt in tilts:
    amb=[];sep=[]
    for s in range(60):
        rv,tv=pose(tilt,0.60); pts=proj(rv,tv,0.4,s)
        rvs,tvs,errs=solve2(pts)
        if len(rvs)<2: continue
        amb.append(min(errs)/max(errs)); sep.append(rdiff(rvs[0],rvs[1]))
    amb_med.append(np.median(amb)); sep_med.append(np.median(sep))
fig,ax=plt.subplots(figsize=(7.0,4.0))
ax.plot(tilts,amb_med,'o-',ms=3,color="#1f6fb2",label="歧义度（两候选重投影误差之比较小者/较大者）")
ax.axhline(0.2,ls="--",color="#c0392b",lw=1.2); ax.text(31,0.215,"PhotonVision 建议阈值 0.2",fontsize=8,color="#c0392b")
ax.set_xlabel("标签相对相机的真实倾斜角 (°)"); ax.set_ylabel("歧义度（中位数）",color="#1f6fb2"); ax.set_ylim(0,0.65)
ax2=ax.twinx(); ax2.plot(tilts,sep_med,'s--',ms=2,color="#e07b28",alpha=.8); ax2.set_ylabel("两个候选姿态之差 (°)",color="#e07b28")
ax.set_title("越正对越难分：歧义度与姿态差随倾斜角的变化（0.6 m、σ=0.4 px）")
fig.tight_layout(); fig.savefig("figures_5cm/fig2_ambiguity_vs_tilt.png",dpi=180); plt.close(fig)
print("fig2 single-panel done")
