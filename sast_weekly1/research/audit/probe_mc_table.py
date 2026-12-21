import numpy as np
print('per-point contingency: default basin vs IPPE flip (N=400, sigma=0.4)')
for th,d in [(25.0,0.4),(20.0,1.2),(10.0,0.5),(10.0,0.8),(10.0,1.2),(2.0,1.2)]:
    Z=np.load(f'research/audit/mc_th{th:g}_d{d:g}.npz')
    m0,m1=Z['m0rot'],Z['m1rot']; dr=Z['defrot']
    near_err=np.minimum(m0,m1); far_err=np.maximum(m0,m1)
    # default basin is min whose rot error is nearer to defrot
    basin0=np.abs(dr-m0)<=np.abs(dr-m1)
    # which min is the truth-side one
    near_is_m0=(m0<=m1)
    wrong=np.where(near_is_m0, ~basin0, basin0)
    # meaningful branch: one min near truth (<8 deg) and separation > 10 deg
    meaning=(near_err<8)&(far_err-near_err>10)
    print('== th',th,'d',d,'meaningful',meaning.sum(),'/',len(dr))
    if meaning.sum():
        f=Z['flip'][meaning]; w=wrong[meaning]
        print('   flip %.1f%%  default-wrong %.1f%%  both %d flip-only %d wrong-only %d neither %d'%(100*f.mean(),100*w.mean(),(f&w).sum(),(f&~w).sum(),(w&~f).sum(),(~f&~w).sum()))
    print('   all: flip %.1f%% wrong %.1f%%'%(100*Z['flip'].mean(),100*wrong.mean()))
# aggregated over theta>=10 meaningful
F=W=both=fo=wo=0
for th,d in [(25.0,0.4),(20.0,1.2),(10.0,0.8),(10.0,1.2)]:
    Z=np.load(f'research/audit/mc_th{th:g}_d{d:g}.npz')
    m0,m1=Z['m0rot'],Z['m1rot']; dr=Z['defrot']; near_err=np.minimum(m0,m1); far_err=np.maximum(m0,m1)
    basin0=np.abs(dr-m0)<=np.abs(dr-m1); wrong=np.where(m0<=m1, ~basin0, basin0)
    meaning=(near_err<8)&(far_err-near_err>10)
    f=Z['flip'][meaning]; w=wrong[meaning]
    F+=f.sum(); W+=w.sum(); both+=(f&w).sum(); fo+=(f&~w).sum(); wo+=(w&~f).sum()
print('aggregate meaningful: flip %d wrong %d both %d flip-only %d wrong-only %d'%(F,W,both,fo,wo))
