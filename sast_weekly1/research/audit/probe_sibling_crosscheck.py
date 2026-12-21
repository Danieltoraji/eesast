import numpy as np
Z=np.load('research/experiments/_core_arrays.npz')
print(list(Z.keys())[:20])
pts=[(0.4,25.0),(1.2,2.0),(1.2,10.0),(1.2,20.0)]
for pi,(d,th) in enumerate(pts):
    g=lambda k: Z[f'{pi}_{k}']
    flip=g('aC1')>g('aC2'); aD=g('aD'); aMa=g('aMa'); aMb=g('aMb'); dMM=g('dMM')
    print('===',d,th,'N',len(aD),'flip %.3f'%flip.mean(),'aD>15', (aD>15).sum(),'eq',np.array_equal(flip,aD>15),'diff',np.sum(flip!=(aD>15)))
    print('  med aD %.2f, med aC1 %.2f, med aMa %.2f'%(np.median(aD),np.median(g('aC1')),np.median(aMa)))
    print('  init closer C1: %.3f, closer C2 %.3f'%((g('init_angC1')<g('init_angC2')).mean(),(g('init_angC1')>g('init_angC2')).mean()))
    print('  near Mb:',(g('angDMb')<g('angDMa')).mean(),' default near Mb & flip?', np.mean((g('angDMb')<g('angDMa'))==flip))
