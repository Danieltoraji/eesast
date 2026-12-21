import runpy, numpy as np
m=runpy.run_path('research/tmp_nice_param.py')
for d in [0.28,0.3,0.375,0.4,0.25]:
 hits=[t for t in np.arange(5,40.01,0.5) if m['exists'](float(t),d)]
 print(d, 'first', hits[:3])