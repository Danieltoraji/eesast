import runpy, numpy as np
m=runpy.run_path('research/tmp_nice_param.py')
for d in [0.18,0.19,0.20,0.21,0.22,0.25,0.30,0.35,0.40,0.50]:
 hits=[t for t in np.arange(1,45.01,0.5) if m['exists'](float(t),d)]
 print(d, hits[:5], 'first', hits[0] if hits else None)