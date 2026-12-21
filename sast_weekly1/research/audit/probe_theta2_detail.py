import numpy as np
for th,d in [(2.0,1.2),(10.0,1.2),(20.0,1.2)]:
    Z=np.load(f'research/audit/mc_th{th:g}_d{d:g}.npz')
    print('===',th,d,'N',len(Z['flip']),'flip',Z['flip'].mean())
    for k in ['c0rot','c1rot','m0rot','m1rot','defrot','mm_gap','c_gap']:
        print(' ',k,np.round(np.quantile(Z[k],[.1,.25,.5,.75,.9]),1))
    print('  m0 closer truth frac',np.mean(Z['m0rot']<Z['m1rot']),' m0rot dist median',np.median(np.abs(Z['m0rot']-Z['m1rot'])))
    print('  defrot>15 frac',np.mean(Z['defrot']>15),'defrot>10',np.mean(Z['defrot']>10))
    # for (2,1.2): conditional on flip
    f=Z['flip']
    print('  flip=True: med defrot %.1f; flip=False: med defrot %.1f'%(np.median(Z['defrot'][f]),np.median(Z['defrot'][~f])))
    print('  flip=True: med m0rot %.1f m1rot %.1f ; flip=False: med m0rot %.1f m1rot %.1f'%(np.median(Z['m0rot'][f]),np.median(Z['m1rot'][f]),np.median(Z['m0rot'][~f]),np.median(Z['m1rot'][~f])))
