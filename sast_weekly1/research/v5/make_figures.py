#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build v5 figures: 4.2 within-basin profile; 5.2 branch evolution; 5.3 wrong-branch probability and position offset."""
from pathlib import Path
import csv, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.optimize import minimize_scalar

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'article'/'figures'/'v5'; DATA=HERE/'data'
OUT.mkdir(parents=True,exist_ok=True); DATA.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans SC','DejaVu Sans'],'axes.unicode_minus':False,'mathtext.fontset':'dejavusans','font.size':10.5})
F=800.0; CX=320.0; CY=240.0; L=0.025; D=0.25
K=np.array([[F,0,CX],[0,F,CY],[0,0,1.0]],float)
OBJ=np.array([[-L,L,0],[L,L,0],[L,-L,0],[-L,-L,0]],float)
YS=np.linspace(-0.18,0.18,73); ZS=np.linspace(-0.34,-0.03,63)

def Rx(deg):
    a=math.radians(deg); c,s=math.cos(a),math.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]],float)
def proj(R,t):
    q=OBJ@R.T + t[None,:]
    return (q@K.T)[:,:2]/q[:,2:3]
def rms_of(R,t,uv):
    return float(np.sqrt(np.mean((proj(R,t)-uv)**2)))
def profile_field(theta_deg,d):
    R0=Rx(theta_deg); t0=np.array([0.,0.,d]); uv0=proj(R0,t0)
    YY,ZZ=np.meshgrid(YS,ZS,indexing='ij'); O=np.column_stack([np.zeros(YY.size),YY.ravel(),ZZ.ravel()])
    best=np.full(YY.size,1e9); besta=np.zeros(YY.size)
    for alpha in np.arange(-80,80.01,2.0):
        R=Rx(alpha); q=OBJ@R.T + (-R@O.T).T[:,None,:]
        uv=(q@K.T)[:,:,:2]/q[:,:,2:3]
        rr=np.sqrt(np.mean((uv-uv0[None,:,:])**2,axis=(1,2)))
        m=rr<best; best[m]=rr[m]; besta[m]=alpha
    def f_one(al,i):
        R=Rx(al); t=-R@O[i]; q=OBJ@R.T+t[None,:]; uv=(q@K.T)[:,:2]/q[:,2:3]
        return float(np.sqrt(np.mean((uv-uv0)**2)))
    for i in range(YY.size):
        ret=minimize_scalar(lambda al: f_one(al,i), bounds=(besta[i]-2,besta[i]+2), method='bounded', options={'xatol':1e-4})
        best[i]=ret.fun; besta[i]=ret.x
    return YY,ZZ,best.reshape(YY.shape),besta.reshape(YY.shape),uv0

def load_profiles():
    out={}
    for th in (10,25,30):
        fp=DATA/f'profile_theta{th}.npz'
        if fp.exists(): z=np.load(fp); out[th]=(z['Y'],z['Z'],z['RMS'],z['A'],z['uv0'])
        else:
            YY,ZZ,FIELD,ALPHA,uv0=profile_field(th,D); np.savez(fp,Y=YS,Z=ZS,RMS=FIELD,A=ALPHA,uv0=uv0); out[th]=(YS,ZS,FIELD,ALPHA,uv0)
    return out

def add_profile_marks(ax,th,show_second=True):
    o=np.array([0.,-D*math.sin(math.radians(th)),-D*math.cos(math.radians(th))])
    ax.scatter([o[2]],[o[1]],marker='o',s=58,facecolor='#e11d48',edgecolor='white',lw=1.4,zorder=8,label='真值光心')
    ax.annotate('真值光心',xy=(o[2],o[1]),xytext=(o[2]+0.028,o[1]+0.032),fontsize=9.3,color='#9f1239',ha='left',va='bottom',bbox=dict(facecolor='white',alpha=.72,edgecolor='none',pad=1.0),arrowprops=dict(arrowstyle='-',color='#9f1239',lw=.8),zorder=10)
    ax.plot([0,0],[-L,L],color='#111827',lw=4.0,solid_capstyle='butt',zorder=7)
    ax.annotate('标签',xy=(0,0.018),xytext=(-0.045,0.145),fontsize=9.2,color='#111827',ha='left',va='bottom',arrowprops=dict(arrowstyle='-',color='#64748b',lw=.8))
    if show_second and th in (25,30):
        sec={25:(0.079532,-0.243330),30:(0.108050,-0.232044)}[th]
        ax.scatter([sec[1]],[sec[0]],marker='x',s=58,color='#f59e0b',lw=2.0,zorder=9,label='另一局部极小')
        ax.annotate('另一极小',xy=(sec[1],sec[0]),xytext=(sec[1]+0.022,sec[0]+0.032),fontsize=9.0,color='#b45309',ha='left',va='bottom',bbox=dict(facecolor='white',alpha=.72,edgecolor='none',pad=1.0),arrowprops=dict(arrowstyle='-',color='#b45309',lw=.8),zorder=10)

def add_arrows(ax,ALPHA,step_i=10,step_j=10):
    ii,jj=np.meshgrid(np.arange(4,YS.size,step_i),np.arange(4,ZS.size,step_j),indexing='ij')
    for i,j in zip(ii.ravel(),jj.ravel()):
        a=math.radians(ALPHA[i,j])
        ax.annotate('',xy=(ZS[j]+math.cos(a)*0.020, YS[i]+math.sin(a)*0.020),xytext=(ZS[j],YS[i]),arrowprops=dict(arrowstyle='-|>',color='#f59e0b',lw=.9,alpha=.95),zorder=6)

def make_fig41(profiles):
    YY,ZZ,FIELD,ALPHA,uv0=profiles[10]
    fig,ax=plt.subplots(figsize=(8.6,6.2),constrained_layout=True)
    im=ax.pcolormesh(ZZ,YY,FIELD,cmap='viridis',norm=LogNorm(vmin=0.05,vmax=30),shading='auto',rasterized=True)
    add_profile_marks(ax,10,show_second=False); add_arrows(ax,ALPHA)
    ax.set_aspect('equal',adjustable='box'); ax.set_xlim(-0.36,0.02); ax.set_ylim(-0.18,0.18)
    ax.set_xlabel(r'世界系 $z_w$ (m)'); ax.set_ylabel(r'世界系 $y_w$ (m)')
    ax.set_title(r'同一分支内的“其他点”：$d=0.25$ m, $\theta=10^\circ$（无噪声，$x_w=0$ 截面）',fontsize=12.0)
    cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.02); cb.set_label('重投影 RMS (px)')
    fig.savefig(OUT/'ch4_within_basin_profile.png',dpi=220); fig.savefig(OUT/'ch4_within_basin_profile.svg'); plt.close(fig)

def make_fig53(profiles):
    fig,axs=plt.subplots(1,3,figsize=(17.0,5.4),constrained_layout=True,sharex=False,sharey=False)
    ims=[]
    for ax,th,lab in zip(axs,(10,25,30),('a','b','c')):
        YY,ZZ,FIELD,ALPHA,uv0=profiles[th]
        im=ax.pcolormesh(ZZ,YY,FIELD,cmap='viridis',norm=LogNorm(vmin=0.05,vmax=30),shading='auto',rasterized=True); ims.append(im)
        add_profile_marks(ax,th,show_second=True); add_arrows(ax,ALPHA,step_i=11,step_j=11)
        ax.set_aspect('equal',adjustable='box'); ax.set_xlim(-0.36,0.02); ax.set_ylim(-0.18,0.18)
        ax.set_xlabel(r'$z_w$ (m)'); ax.set_ylabel(r'$y_w$ (m)')
        nmin={10:1,25:2,30:2}[th]
        ax.set_title(r'({}) $\theta={}^\circ$：{} 个局部极小'.format(lab,th,nmin),fontsize=12.5)
    cb=fig.colorbar(ims[0],ax=list(axs),fraction=.022,pad=.015); cb.set_label('重投影 RMS (px)')
    fig.savefig(OUT/'ch5_branch_evolution.png',dpi=220); fig.savefig(OUT/'ch5_branch_evolution.svg'); plt.close(fig)

def make_fig54():
    rows=list(csv.DictReader(open(HERE.parent/'experiments'/'noise_grid_summary.csv',encoding='utf-8')))
    ds=sorted(set(float(r['d']) for r in rows)); ts=sorted(set(float(r['theta']) for r in rows))
    P=np.full((len(ts),len(ds)),np.nan); CL=np.zeros((len(ts),len(ds)),int)
    for r in rows:
        i=ts.index(float(r['theta'])); j=ds.index(float(r['d'])); CL[i,j]=int(r['clear_dMM10_n']); n=int(r['default_bad_clear_dMM10_n']);
        if CL[i,j]>0: P[i,j]=n/CL[i,j]
    with open(DATA/'wrong_branch_probability.csv','w',newline='',encoding='utf-8') as fo:
        w=csv.writer(fo); w.writerow(['d','theta','N','clear_n','bad_n','p_wrong','insufficient'])
        for i,t in enumerate(ts):
            for j,dv in enumerate(ds):
                cl=int(CL[i,j]); bad=int(round(P[i,j]*cl)) if cl else 0
                w.writerow([dv,t,400,cl,bad,'' if cl==0 else f'{P[i,j]:.4f}',int(0<cl<40)])
    fig,ax=plt.subplots(figsize=(8.6,6.4),constrained_layout=True)
    Pplot=P.copy(); Pplot[(CL>0)&(CL<40)]=np.nan
    Pm=np.ma.masked_invalid(Pplot); ax.set_facecolor('#f1f5f9')
    im=ax.pcolormesh(ds,ts,Pm,cmap='magma',vmin=0,vmax=.6,shading='auto',rasterized=True)
    ax.set_xlabel(r'距离 $d$ (m)'); ax.set_ylabel(r'倾角 $\theta$ (度)')
    ax.set_xticks(ds); ax.set_yticks(ts); ax.set_title('默认 solvePnP 落入错误分支的条件频率（σ=0.4 px, 每格400次）',fontsize=12)
    for i in range(len(ts)):
        for j in range(len(ds)):
            if np.isnan(P[i,j]): continue
            if CL[i,j]>=40:
                rgb=im.cmap(im.norm(P[i,j]))[:3]; lum=0.2126*rgb[0]+0.7152*rgb[1]+0.0722*rgb[2]; col='#111827' if lum>0.55 else 'white'
                ax.text(ds[j],ts[i],f'{P[i,j]*100:.0f}%',ha='center',va='center',fontsize=8.7,color=col)
            else:
                ax.scatter([ds[j]],[ts[i]],marker='o',s=26,facecolor='white',edgecolor='#475569',lw=1,zorder=6)
    cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.02); cb.set_label('错误分支频率（条件于 clear）')
    # legend note
    import matplotlib.patches as mpatches
    ax.text(0.0,-0.17,'浅灰 = 无明确第二分支（不适用）；白点 = clear 样本 <40/400（未着色）',transform=ax.transAxes,fontsize=9.2,color='#475569',ha='left',va='top')
    ax.text(0.0,-0.225,'clear：多初值找到的两局部极小旋转差 >10°',transform=ax.transAxes,fontsize=9.2,color='#475569',ha='left',va='top')
    fig.savefig(OUT/'ch5_wrong_branch_probability.png',dpi=220); fig.savefig(OUT/'ch5_wrong_branch_probability.svg'); plt.close(fig)

def make_fig55():
    rows=list(csv.DictReader(open(DATA/'wrong_branch_position_offset.csv',encoding='utf-8')))
    ds=sorted(set(float(r['d']) for r in rows)); ts=sorted(set(float(r['theta']) for r in rows))
    M=np.full((len(ts),len(ds)),np.nan); C=np.zeros((len(ts),len(ds)),int); W=np.zeros((len(ts),len(ds)),int)
    for r in rows:
        i=ts.index(float(r['theta'])); j=ds.index(float(r['d']))
        C[i,j]=int(r['clear_n']); W[i,j]=int(r['wrong_n'])
        if C[i,j]>=40 and W[i,j]>=20: M[i,j]=float(r['offset_median_m'])
    fig,ax=plt.subplots(figsize=(8.6,6.4),constrained_layout=True)
    ax.set_facecolor('#f1f5f9')
    im=ax.pcolormesh(ds,ts,np.ma.masked_invalid(M*100),cmap='viridis',vmin=0,vmax=160,shading='auto',rasterized=True)
    ax.set_xlabel(r'距离 $d$ (m)'); ax.set_ylabel(r'倾角 $\theta$ (度)')
    ax.set_xticks(ds); ax.set_yticks(ts)
    ax.set_title('选错分支后的位置偏移（错支试验的中位数，σ=0.4 px）',fontsize=12)
    for i in range(len(ts)):
        for j in range(len(ds)):
            if not np.isnan(M[i,j]):
                rgb=im.cmap(im.norm(M[i,j]))[:3]; lum=0.2126*rgb[0]+0.7152*rgb[1]+0.0722*rgb[2]; col='#111827' if lum>0.55 else 'white'
                ax.text(ds[j],ts[i],f'{M[i,j]*100:.0f}',ha='center',va='center',fontsize=8.7,color=col)
            elif C[i,j]>=40 and 0<W[i,j]<20:
                ax.scatter([ds[j]],[ts[i]],marker='o',s=26,facecolor='white',edgecolor='#475569',lw=1,zorder=6)
    cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.02); cb.set_label('错支时的光心偏移中位数 (cm)')
    ax.text(0.0,-0.17,'浅灰 = 无足够数据（无第二分支/无错支样本）；白点 = clear≥40 但 0<错支样本<20/400（未着色）',transform=ax.transAxes,fontsize=9.2,color='#475569',ha='left',va='top')
    ax.text(0.0,-0.225,'数值：落入错误分支的试验中，默认解光心到真值光心的距离（中位数，格内为 cm）',transform=ax.transAxes,fontsize=9.2,color='#475569',ha='left',va='top')
    fig.savefig(OUT/'ch5_wrong_branch_position_offset.png',dpi=220); fig.savefig(OUT/'ch5_wrong_branch_position_offset.svg'); plt.close(fig)
def main():
    prof=load_profiles()
    make_fig41(prof); make_fig53(prof); make_fig54(); make_fig55()
    for f in sorted(OUT.glob('ch4_within_basin_profile.*')): print('wrote',f)
    for f in sorted(OUT.glob('ch5_*.png')): print('wrote',f)

if __name__=='__main__': main()