import runpy, numpy as np
m=runpy.run_path('research/tmp_nice_param.py')
for d in [0.2,0.25,0.3,0.4]:
 print('d',d,[(t,m['exists'](t,d)) for t in range(2,46,2)])