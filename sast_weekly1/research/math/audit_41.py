# -*- coding: utf-8 -*-
# Independent check for article 6_articlev4.md section 4.1 (line 657-698).
import numpy as np, math
f=800.0; L=0.025
print('d, eps, ell_2L, dEll_max, dEll_25deg')
for d in [0.1,0.2,0.3,0.5,0.8,1.0,1.2]:
    eps=L/d; ell=2*f*L/d; de=4*f*L**2/(d*d-L*L); de25=4*f*L**2*math.sin(math.radians(25))/(d*d-L*L*math.sin(math.radians(25))**2)
    print(f'{d:.2f} {eps:.6f} {ell:.4f} {de:.4f} {de25:.4f}')
print()
# exact corner widths from the projection at tilt theta
for d in [0.1,0.2,0.3,0.5,0.8,1.0,1.2]:
    for th in [25.0,90.0]:
        s=math.sin(math.radians(th)); wminus=2*f*L/(d-L*s); wplus=2*f*L/(d+L*s); de=wminus-wplus
        formula=4*f*L**2*s/(d*d-L*L*s*s)
        print(f'd={d:.2f} th={th:.0f}: w-={wminus:.4f} w+={wplus:.4f} diff={de:.4f} formula={formula:.4f}')
print()
# check re-expression: 2*ell*eps*s/(1-eps^2 s^2) with ell=2fL/d
for d in [0.1,0.2,0.3,0.5,0.8,1.0,1.2]:
    for th in [25.0,90.0]:
        s=math.sin(math.radians(th)); eps=L/d; ell=2*f*L/d; a=2*ell*eps*s/(1-eps*eps*s*s); b=4*f*L**2*s/(d*d-L*L*s*s)
        assert abs(a-b)<1e-10
print('re-expression OK (requires ell=2fL/d).')
print('if ell=fL/d (Length=L): 2*ell*eps*s/(1-...) is half of dEll:')
d=0.4; th=25; s=math.sin(math.radians(th)); eps=L/d
print('  2*(fL/d)*eps*s/(1-...) =',2*(f*L/d)*eps*s/(1-eps*eps*s*s),'while dEll=',4*f*L**2*s/(d*d-L*L*s*s))
print(); print('theta=25,d=1: dEll=',4*f*L**2*math.sin(math.radians(25))/(1-L*L*math.sin(math.radians(25))**2),'px vs max 2.00 px')