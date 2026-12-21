#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v5 §5.1: two orthographic approximate candidates for d=0.25 m, theta=30 deg."""
from pathlib import Path
import math
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch
from matplotlib.lines import Line2D
from scipy.optimize import least_squares

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'article'/'figures'/'v5'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans SC','DejaVu Sans'],'axes.unicode_minus':False,'mathtext.fontset':'dejavusans','font.size':10.5})
F=800.0; L=0.025; D=0.25; TILT=30.0
K=np.array([[F,0,320.],[0,F,240.],[0,0,1.]])
OBJ=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
BLUE='#1f6fb2'; ORANGE='#d97706'; INK='#0f172a'; SLATE='#475569'; RAY='#9aa8b8'; GRID='#dbe3ec'

def Rx(deg):
    a=math.radians(deg); c,s=math.cos(a),math.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]],float)
def corners_camera(R,t): return OBJ@R.T + t[None,:]
def orthographic_candidates():
    R0=Rx(TILT); t0=np.array([0.,0.,D])
    uv=cv2.projectPoints(OBJ,cv2.Rodrigues(R0)[0],t0.reshape(3,1),K,None)[0].reshape(-1,2)
    X=OBJ[:,0]; Y=OBJ[:,1]; A=np.column_stack([X,Y,np.ones(4)])
    ax=np.linalg.lstsq(A,uv[:,0]-320,rcond=None)[0]; ay=np.linalg.lstsq(A,uv[:,1]-240,rcond=None)[0]
    C=np.array([[ax[0],ax[1]],[ay[0],ay[1]]]); s=np.linalg.svd(C)[1][0]; B=C/s
    tx,ty=ax[2]/s,ay[2]/s; d=F/s
    alpha=math.sqrt(max(0.,1-B[0,0]**2-B[0,1]**2)); beta=B[0,0]*B[1,0]+B[0,1]*B[1,1]
    out=[]
    for sg in (1,-1):
        # enforce sign convention used in article: candidate 1 near Rx(+TILT)
        r13=sg*alpha; r23=-beta/r13 if abs(r13)>1e-12 else sg*math.sqrt(max(0.,1-B[1,0]**2-B[1,1]**2))
        R=np.array([[B[0,0],B[0,1],r13],[B[1,0],B[1,1],r23],[0.,0.,0.]])
        R[2]=np.cross(R[0],R[1])
        out.append((R,np.array([tx,ty,d])))
    out.sort(key=lambda rt: np.degrees(np.linalg.norm(cv2.Rodrigues(Rx(TILT).T@rt[0])[0])))
    return uv,out

def add_arrow(ax,start,end,color,lw=1.6,style='-|>',ms=11,zorder=5,ls='-'):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle=style,mutation_scale=ms,linewidth=lw,color=color,linestyle=ls,shrinkA=0,shrinkB=0,zorder=zorder,capstyle='round',joinstyle='round'))
def savefig(fig,stem):
    for ext in ('png','svg'): fig.savefig(OUT/(stem+'.'+ext),dpi=220)
    plt.close(fig); print('wrote',OUT/(stem+'.png'))

def fig_camera_view(Rs,ts):
    fig=plt.figure(figsize=(8.5,4.2)); ax=fig.add_axes([.075,.125,.895,.70]); ax.set_aspect('equal')
    for R,t in zip(Rs,ts):
        q=np.unique(np.round(corners_camera(R,t)[:,[1,2]],9),axis=0)
        # unique endpoints by sorted z: lower-y far point and upper-y near point
        for yy,zz in q: ax.plot([0,zz],[0,yy],color=RAY,lw=.9,zorder=1)
    styles=[('-',BLUE,'o'),('--',ORANGE,'s')]
    labels=[r'候选 1：$R_x(+30^\circ)$',r'候选 2：$R_x(-30^\circ)$']
    for i,((ls,c,mk),lab) in enumerate(zip(styles,labels)):
        q=np.unique(np.round(corners_camera(Rs[i],ts[i])[:,[1,2]],9),axis=0); q=q[np.argsort(q[:,1])]
        ax.plot(q[:,1],q[:,0],ls,color=c,lw=2.8,marker=mk,ms=4.8,mew=0,label=lab,zorder=4,solid_capstyle='round')
    ax.scatter([0],[0],s=32,color=INK,zorder=6); add_arrow(ax,(0,0),(0,.035),SLATE,lw=1.2,ms=10,zorder=3)
    ax.text(.036,0,r'$z_c$',fontsize=12.5,color=SLATE,va='center',ha='left')
    ax.annotate('相机光心',xy=(0,0),xytext=(-.012,.020),fontsize=10.5,color=INK,ha='left',va='bottom',arrowprops=dict(arrowstyle='-',color='#64748b',lw=.8,shrinkA=0,shrinkB=3))
    ybar=-.041
    ax.plot([0,0],[-.004,ybar-.003],color='#94a3b8',lw=.8,ls=(0,(3,3)),zorder=1); ax.plot([D,D],[-.004,ybar-.003],color='#94a3b8',lw=.8,ls=(0,(3,3)),zorder=1)
    add_arrow(ax,(0,ybar),(D,ybar),'#64748b',lw=1.0,style='<->',ms=8,zorder=2); ax.text(D/2,ybar+.004,r'$d=0.25\,\mathrm{m}$',ha='center',va='bottom',fontsize=10.5,color=SLATE)
    ax.legend(loc='upper right',frameon=True,framealpha=.96,edgecolor='#cbd5e1',fontsize=9.6)
    ax.set_xlim(-.018,.30); ax.set_ylim(-.055,.060)
    ax.set_xlabel(r'相机系深度 $z_c$ (m)'); ax.set_ylabel(r'相机系 $y_c$ (m)')
    ax.grid(True,lw=.65,alpha=.7); ax.tick_params(labelsize=9.5)
    fig.text(.075,.94,'同一组像素角点，两个正交近似候选',fontsize=16.5,fontweight='bold',color=INK,ha='left',va='top')
    fig.text(.075,.868,r'相机系侧视（沿 $x_c$ 轴看；方形标签压成线段）· $d=0.25$ m，$\theta=30^\circ$，$L=0.025$ m',fontsize=10.4,color=SLATE,ha='left',va='top')
    savefig(fig,'ch5_dual_solution_camera')

def fig_world_view(Rs,ts):
    centers=[-R.T@t for R,t in zip(Rs,ts)]; o1,o2=centers
    def xy(p): return (p[2],p[1])
    fig=plt.figure(figsize=(7.6,6.3)); ax=fig.add_axes([.10,.11,.87,.74]); ax.set_aspect('equal')
    add_arrow(ax,xy((0,0,0)),xy((0,0,.065)),SLATE,lw=1.25,ms=10,zorder=3); add_arrow(ax,xy((0,0,0)),xy((0,.065,0)),SLATE,lw=1.25,ms=10,zorder=3)
    ax.text(.066,0,r'$z_w$',fontsize=12,color=SLATE,va='center'); ax.text(0,.068,r'$y_w$',fontsize=12,color=SLATE,va='bottom',ha='center'); ax.text(.004,.006,r'$x_w$ $\otimes$',fontsize=10.5,color=SLATE)
    ax.plot([0,0],[-L,L],color=INK,lw=5.4,solid_capstyle='butt',zorder=5); ax.annotate('标签固定',xy=(0,.026),xytext=(.018,.06),fontsize=10.5,color=INK,ha='left',va='bottom',arrowprops=dict(arrowstyle='-|>',mutation_scale=8,color='#64748b',lw=.9,shrinkA=0,shrinkB=2))
    for i,(R,o,c) in enumerate(zip(Rs,centers,(BLUE,ORANGE))):
        A=R.T; xc,yc,zc=A[:,0],A[:,1],A[:,2]
        body=np.array([[0.,-.018],[0.,.018],[-.045,.022],[-.045,-.022]])
        ax.add_patch(Polygon(np.array([xy(o+u*zc+v*yc) for u,v in body]),closed=True,facecolor=c,alpha=.13,edgecolor=c,lw=1.2,zorder=2))
        add_arrow(ax,xy(o),xy(o+.065*zc),c,lw=1.9,ms=11,zorder=5); add_arrow(ax,xy(o),xy(o+.032*yc),c,lw=1.5,ms=10,zorder=5)
        ax.scatter(*xy(o),s=42,color=c,edgecolor='white',lw=1.2,zorder=7)
        ax.text(xy(o)[0]-.010,xy(o)[1]+(.015 if i==0 else -.021),f'$o_{i+1}$',color=c,fontsize=13,ha='right' if i==0 else 'left',va='center',fontweight='bold')
    dsep=float(np.linalg.norm(o2-o1)); ang=float(np.degrees(np.linalg.norm(cv2.Rodrigues(Rs[0].T@Rs[1])[0])))
    ax.plot([o1[2],o2[2]],[o1[1],o2[1]],color='#94a3b8',lw=1.0,ls=(0,(3,3)),zorder=1)
    ax.text(-.257,.035,f'光心距\n{dsep:.3f} m',fontsize=10.2,color=SLATE,ha='left',va='bottom',linespacing=1.3)
    ax.text(-.257,-.135,f'朝向差\n{ang:.0f}°',fontsize=10.2,color=SLATE,ha='left',va='top',linespacing=1.3)
    h1=Line2D([0],[0],color=BLUE,lw=2.8,label=r'候选 1（$R_x(+30^\circ)$）'); h2=Line2D([0],[0],color=ORANGE,lw=2.8,label=r'候选 2（$R_x(-30^\circ)$）')
    ax.legend(handles=[h1,h2],loc='lower right',frameon=True,framealpha=.96,edgecolor='#cbd5e1',fontsize=9.3)
    ax.set_xlim(-.33,.085); ax.set_ylim(-.17,.17)
    ax.set_xlabel(r'世界系 $z_w$ (m)'); ax.set_ylabel(r'世界系 $y_w$ (m)'); ax.grid(True,lw=.65,alpha=.7); ax.tick_params(labelsize=9.5)
    fig.text(.085,.947,'固定世界系：标签不动，相机有两个候选位姿',fontsize=16.5,fontweight='bold',color=INK,ha='left',va='top')
    fig.text(.085,.895,r'世界系原点在标签中心 · 光心 $\mathbf{o}_i=-R_i^{\top}\mathbf{t}_i$，朝向 $R_i^{\top}$  '+f'· 光心距 {dsep:.3f} m · 朝向差 {ang:.0f}°',fontsize=10.0,color=SLATE,ha='left',va='top')
    savefig(fig,'ch5_dual_camera_world')

if __name__=='__main__':
    uv,cands=orthographic_candidates(); Rs=[c[0] for c in cands]; ts=[c[1] for c in cands]
    print('candidates', [np.degrees(cv2.Rodrigues(R)[0]).ravel().tolist() for R in Rs], [t.tolist() for t in ts])
    fig_camera_view(Rs,ts); fig_world_view(Rs,ts)