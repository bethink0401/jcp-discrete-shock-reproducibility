import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import sys,json,csv
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'output/shock_robustness'))
import bases as b
import spectra as s
import numpy as np
from targeted_modes import target_pair,sensitivity
rows=[]
for M in (6,10):
    z=np.load(ROOT/f'output/shock_robustness/bases/M{M}_reference.npz')
    sp=s.arrays(b.normal_components(z['U'],z['inflow'],float(z['dx']),float(z['alpha'])))
    ep,info,c,sh,rend=s.endpoint(sp)
    assert max(np.linalg.norm(sp[k].toarray()) for k in ('Qt','At'))<1e-15
    for stencil in ('wide','nearest'):
        p=6 if stencil=='wide' else 2
        factor=1 if stencil=='wide' else 16
        for divisor in (16,32,64,128,256):
            delta=np.pi/divisor
            # Extend the target branch from the endpoint using steps <= pi/256.
            base=target_pair(s.matrices(sp,0)[0],ep.eigenvalue,right_seed=rend)
            for d in np.linspace(0,delta,max(2,int(np.ceil(delta/(np.pi/256)))+1))[1:]:
                g=np.sin(d)*(np.sin(d/2)**2 if stencil=='wide' else 1)
                A=(sp['X']-32j*g*sp['Ay']-64*np.cos(d/2)**2*sp['Q']).tocsc()
                base=target_pair(A,base['value'],base['right'],base['left'])
            B=sp['Bx']; q=.198
            pair=target_pair(A+q*B,base['value'],base['right'],base['left'])
            act=q*np.vdot(pair['left'],B@base['right'])/np.vdot(pair['left'],base['right'])
            sens=sensitivity(pair,B);pred=delta**p*factor*ep.displacement_coefficient(q)
            ps=delta**p*factor*ep.coefficient(q)
            rows.append(dict(M=M,stencil=stencil,divisor=divisor,q=q,power=p,
                actual_re=act.real,actual_im=act.imag,prediction_re=pred.real,prediction_im=pred.imag,
                sensitivity_re=sens.real,sensitivity_im=sens.imag,
                relative_error=abs(pred-act)/abs(act),sensitivity_relative_error=abs(ps-sens)/abs(sens),
                right_residual=pair['right_residual'],left_residual=pair['left_residual'],condition=pair['condition'],
                local_gap=pair['local_gap'],overlap=abs(np.vdot(pair['right'],base['right']))/(np.linalg.norm(pair['right'])*np.linalg.norm(base['right']))))
path=ROOT/'paper/section5/paired_stencils.csv'
with path.open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for M in (6,10):
    for stencil in ('wide','nearest'):
        rr=[r for r in rows if r['M']==M and r['stencil']==stencil]
        print(M,stencil,[(r['divisor'],r['relative_error']) for r in rr])
        a,bb=rr[-2:]
        print('order',np.log2(abs(complex(a['actual_re'],a['actual_im']))/abs(complex(bb['actual_re'],bb['actual_im']))),'err_order',np.log2(a['relative_error']/bb['relative_error']))
assert max(max(r['right_residual'],r['left_residual']) for r in rows)<1e-12
assert min(r['overlap'] for r in rows)>.99
print('maxres',max(max(r['right_residual'],r['left_residual']) for r in rows))
