import numpy as np
for th,d in [(25.0,0.4),(20.0,1.2),(10.0,0.5),(10.0,0.8),(10.0,1.2),(2.0,1.2)]:
    Z=np.load(f'research/audit/mc_th{th:g}_d{d:g}.npz')
    gap=Z['mm_gap']; distinct=gap>1.0
    print('== th',th,'d',d,'distinct-min trials:',distinct.sum(),'/',len(gap))
    # which minimum is nearer truth by rotation? m0rot vs m1rot
    m0better=Z['m0rot']<Z['m1rot']
    print('   M0 closer to truth:',m0better.sum(),' M1 closer:',(~m0better).sum(),' (among distinct:',m0better[distinct].sum(),(~m0better)[distinct].sum(),')')
    # default basin: nearest by rotation to M0 or M1
    near0 = np.abs(Z['defrot']-Z['m0rot'])<=np.abs(Z['defrot']-Z['m1rot'])
    print('   default nearer M0 (all):',near0.mean(),' among distinct:',near0[distinct].mean())
    # among distinct define wrong_default = default basin near the minimum that is farther from truth
    wrong = np.where(m0better, ~near0, near0)
    print('   default in wrong basin (distinct):',wrong[distinct].sum(),'/',distinct.sum(),' flip among distinct:',Z['flip'][distinct].mean())
    # cross table for distinct trials
    f=Z['flip'] & distinct; w=wrong & distinct
    print('   distinct: flip',f.sum(),'wrong',w.sum(),'both',(f&w).sum(),'flip only',(f&~w).sum(),'wrong only',(w&~f).sum())
    # rotations of mismatch cases
    idx=np.where(distinct & (f!=(wrong)))[0][:20]
    for k in idx: print('     mismatch k',k,'flip',Z['flip'][k],'wrong',wrong[k],'defrot',round(float(Z['defrot'][k]),2),'m0rot',round(float(Z['m0rot'][k]),2),'m1rot',round(float(Z['m1rot'][k]),2),'c0rot',round(float(Z['c0rot'][k]),2),'c1rot',round(float(Z['c1rot'][k]),2),'e0',round(float(Z['e0'][k]),4),'e1',round(float(Z['e1'][k]),4),'gap',round(float(gap[k]),2))
