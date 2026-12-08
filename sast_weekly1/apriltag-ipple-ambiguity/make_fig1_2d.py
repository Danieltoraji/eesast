# -*- coding: utf-8 -*-
"""fig1 2D 侧视图：两个候选位姿穿过同一组视线"""
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]; plt.rcParams["axes.unicode_minus"]=False
F=800.0; K=np.array([[F,0,320],[0,F,240],[0,0,1]],dtype=np.float64)
L=0.025; OBJ=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],dtype=np.float64)
d=0.40; tilt=25.0
rv=np.array([np.radians(tilt),0,0]); tv=np.array([0.,0.,d])
pts,_=cv2.projectPoints(OBJ,rv,tv,K,None); pts=pts.reshape(-1,2)
ok,rvs,tvs,errs=cv2.solvePnPGeneric(OBJ,pts,K,None,flags=cv2.SOLVEPNP_IPPE_SQUARE)
def corners(rv0,tv0):
    R,_=cv2.Rodrigues(np.ravel(rv0)); return (OBJ@R.T)+np.ravel(tv0).reshape(1,3)
fig,ax=plt.subplots(figsize=(7.2,4.4))
for i,(c,ls,lab) in enumerate([( "#1f6fb2","-",f"候选1（误差{float(np.ravel(errs[0])[0]):.2f}px）"),("#e07b28","--",f"候选2（误差{float(np.ravel(errs[1])[0]):.2f}px）")]):
    X=corners(rvs[i],tvs[i])
    # 侧视图：横轴 Z，纵轴 Y；每个候选的方块投影为一条线段（x 方向两个点重合）
    yz=np.unique(np.round(X[:,[1,2]],7),axis=0)
    ax.plot(yz[:,1],yz[:,0],ls,color=c,lw=2.4,label=lab)
    for (yy,zz) in yz:
        ax.plot([0,zz],[0,yy],color="#bbbbbb",lw=0.8,zorder=0)
ax.scatter([0],[0],color="k",s=25); ax.annotate("相机光心",(0,0),textcoords="offset points",xytext=(5,-12),fontsize=9)
ax.set_xlabel("Z：深度方向（m）"); ax.set_ylabel("Y（m）")
ax.set_xlim(-0.02,0.5); ax.set_ylim(-0.12,0.12)
ax.set_title("两个候选位姿与同一组视线（侧视图，d=40 cm，倾斜 25°）")
ax.legend(loc="upper right",fontsize=9); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig("figures_5cm/fig1_dual_solution.png",dpi=180); plt.close(fig)
print("fig1 2D done")
