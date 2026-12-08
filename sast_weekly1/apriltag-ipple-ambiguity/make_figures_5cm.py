# -*- coding: utf-8 -*-
"""make_figures_5cm.py — 新参数（标签 5cm，深度 0.1-1.2m）下的插图"""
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
def rms8(pts,rv,tv):
    p,_=cv2.projectPoints(OBJ,np.asarray(rv,dtype=np.float64),np.asarray(tv,dtype=np.float64),K,None)
    e=(p.reshape(-1,2)-pts).ravel(); return float(np.sqrt(np.mean(e*e)))
def R_of(rv):
    R,_=cv2.Rodrigues(np.asarray(rv,dtype=np.float64).reshape(3)); return R
def logR(R):
    rv,_=cv2.Rodrigues(R); return rv.ravel()
def expR(w):
    R,_=cv2.Rodrigues(np.asarray(w,dtype=np.float64)); return R
def rdiff(a,b):
    d,_=cv2.Rodrigues(R_of(b)@R_of(a).T); return float(np.degrees(np.linalg.norm(d)))
def solve2(pts):
    ok,rvs,tvs,errs=cv2.solvePnPGeneric(OBJ,pts,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [np.ravel(x) for x in rvs],[np.ravel(x) for x in tvs],[float(np.ravel(e)[0]) for e in errs]

def fit_translation(pts,R,t0):
    t=np.asarray(t0,dtype=np.float64).copy()
    for it in range(80):
        e0=proj(R,t).ravel()-pts.ravel()
        J=np.zeros((8,3)); eps=1e-7
        for i in range(3):
            dt=np.zeros(3); dt[i]=eps
            J[:,i]=(proj(R,t+dt).ravel()-proj(R,t-dt).ravel())/(2*eps)
        dx,_,_,_=np.linalg.lstsq(J,-e0,rcond=None)
        t=t+dx
        if np.linalg.norm(dx)<1e-12: break
    return t
def rot_interp(R1,R2,s):
    w1=logR(R1); w2=logR(R2)
    # 相对旋转的指数插值
    dR=R2@R1.T; wd=logR(dR)
    return expR(s*wd)@R1

# ---------------- fig1: 双候选 3D
tilt,dist=25.0,0.40
rv,tv=pose(tilt,dist); pts=proj(rv,tv)
sols=solve2(pts); rvs,tvs,errs=sols
fig=plt.figure(figsize=(7.2,5.8)); ax=fig.add_subplot(projection="3d")
dirs=(np.linalg.inv(K)@np.vstack([pts.T,np.ones(4)])).T; dirs=dirs[:,:3]/dirs[:,2:3]
for dvec in dirs:
    ax.plot([0,dvec[0]*1.1],[0,dvec[1]*1.1],[0,dvec[2]*1.1],color="#bbbbbb",lw=0.8)
def corners(rv0,tv0):
    R=R_of(rv0); return (OBJ@R.T)+np.asarray(tv0).reshape(1,3)
for i,(c,lab) in enumerate([("#1f6fb2",f"候选 1（误差 {errs[0]:.2f}px）"),("#e07b28",f"候选 2（误差 {errs[1]:.2f}px）")]):
    pp=corners(rvs[i],tvs[i]); loop=np.vstack([pp,pp[:1]])
    ax.plot(loop[:,0],loop[:,1],loop[:,2],color=c,lw=2.2,label=lab)
ax.scatter([0],[0],[0],color="k",s=20); ax.text(0,0,0," 相机光心")
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)"); ax.legend(loc="upper right")
ax.set_xlim(-0.10,0.10); ax.set_ylim(-0.10,0.10); ax.set_zlim(0.30,0.50)
ax.view_init(elev=18, azim=-72)
ax.set_title(f"同一组角点的两个候选位姿（d={dist*100:.0f} cm，倾斜 {tilt:.0f}°）")
fig.set_size_inches(7.6,6.2)
fig.tight_layout(); fig.savefig("figures_5cm/fig1_dual_solution.png",dpi=180); plt.close(fig)

# ---------------- fig2: 歧义度/姿态差 vs 倾角 + 投影对比
tilts=np.arange(0,46,2)
med_amb=[]; med_sep=[]
for tilt in tilts:
    amb=[];sep=[]
    for s in range(60):
        rv,tv=pose(tilt,0.60)
        pts=proj(rv,tv,0.4,s)
        rvs,tvs,errs=solve2(pts)
        if len(rvs)<2: continue
        amb.append(min(errs[0],errs[1])/max(errs[0],errs[1]))
        sep.append(rdiff(rvs[0],rvs[1]))
    med_amb.append(np.median(amb)); med_sep.append(np.median(sep))
fig,axs=plt.subplots(1,3,figsize=(13,3.9))
ax=axs[0]; ax.plot(tilts,med_amb,'o-',ms=3,color="#1f6fb2"); ax.axhline(0.2,ls="--",color="r"); ax.set_xlabel("真实倾斜角 (°)"); ax.set_ylabel("歧义度（中位数）"); ax.set_title("(a) 越正对越难分（σ=0.4px，0.6 m）")
ax2=ax.twinx(); ax2.plot(tilts,med_sep,'s-',ms=2,color="#e07b28",alpha=.7); ax2.set_ylabel("两候选姿态差 (°)",color="#e07b28")
for k,tt in enumerate([8,30]):
    axx=axs[k+1]
    rv,tv=pose(tt,0.60); pts=proj(rv,tv)
    rvs,tvs,errs=solve2(pts)
    for i,(c) in enumerate(["#1f6fb2","#e07b28"]):
        q=corners(rvs[i],tvs[i]); uv,_=cv2.projectPoints(q,np.zeros(3),np.zeros(3),K,None)
        uv=uv.reshape(-1,2)
        axx.plot(np.r_[uv[:,0],uv[0,0]],np.r_[uv[:,1],uv[0,1]],'o-',color=c,ms=3,lw=1.2,label=f"候选{i+1}投影")
    axx.set_title(f"({'bc'[k]}) 倾斜 {tt}°：两候选投影"+("几乎重合" if tt<15 else "立刻分开"))
    axx.set_xlabel("u (px)"); axx.set_ylabel("v (px)"); axx.legend(fontsize=7); axx.invert_yaxis(); axx.set_aspect("equal")
fig.tight_layout(); fig.savefig("figures_5cm/fig2_ambiguity_vs_tilt.png",dpi=180); plt.close(fig)

# ---------------- fig3: 代偿曲线 + MC 散点
deltas=np.arange(1,15.1,1.0)
fig,axs=plt.subplots(1,2,figsize=(11,3.9))
ax=axs[0]
for d in [0.2,0.4,0.8,1.2]:
    rv,tv=pose(20,d); pts=proj(rv,tv); rr=[]
    for dl in deltas:
        rvn=np.array([np.radians(20-dl),0,0])
        tt=fit_translation(pts,R_of(rvn),tv)
        rr.append(rms8(pts,rvn,tt))
    ax.plot(deltas,rr,'o-',ms=2,label=f"d={d*100:.0f} cm")
ax.axhline(0.3,ls="--",color="gray"); ax.text(10,0.33,"典型角点噪声 0.3 px",fontsize=8)
ax.set_xlabel("人为把倾角改小 Δθ (°)"); ax.set_ylabel("仅优化平移后的重投影误差（px）"); ax.set_title("(a) 距离越远，旋转改动越能被平移补偿"); ax.legend(fontsize=8)
ax=axs[1]
for d,c in [(0.2,"#2a9d5c"),(1.2,"#c0392b")]:
    xs=[];ys=[]
    for s in range(200):
        rv,tv=pose(20,d); pts=proj(rv,tv,0.5,s)
        rvs,tvs,errs=solve2(pts)
        i=0 if rdiff(rvs[0],rv)<=rdiff(rvs[1],rv) else 1
        xs.append(np.degrees(rvs[i][0])-20.0)
        ys.append(abs(tvs[i][2]-d)*100)
    ax.scatter(xs,ys,s=8,alpha=.6,color=c,label=f"d={d*100:.0f} cm")
ax.set_xlabel("倾斜角误差 (°)"); ax.set_ylabel("深度误差 |ΔZ| (cm)"); ax.set_title("(b) 姿态误差与深度误差同时出现"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures_5cm/fig3_coupling.png",dpi=180); plt.close(fig)
print("fig1-3 done")
