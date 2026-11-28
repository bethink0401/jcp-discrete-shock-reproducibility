"""Independent scalar flux derivatives and 50-digit paired eigenvalue differences."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
import numpy as np
from precision import m,make_blocks,build,inverse_iteration
from experiment import setup,DATA,rowsave
from spectral import symbol,mode
selected=json.loads((DATA/'frozen_selections.json').read_text())
protocol=json.loads((DATA/'protocol_before_selection.json').read_text())
out=[]
for M in [6,10]:
 m.mp.dps=50
 z=np.load(DATA/f'accepted_main_M{M}_N128.npz');co=setup(M)
 cm=make_blocks([list(map(m.mpf,row)) for row in z['U']],list(map(m.mpf,z['inflow'])),'main')
 qs={0.}
 for x in selected:
  if x['M']==M:
   q=x['q_selected'];qs.add(q);qs.add(protocol['q_candidates'][protocol['q_candidates'].index(q)+1])
 baseline=None
 for q in sorted(qs):
  val,l,r,k=mode(symbol(co,15*np.pi/16,1/32,q,(.5,.25)),18 if M==6 else 45)
  D=np.tile([1,1,1j,1],128);rt=r/D
  seed=[m.matrix([m.mpc(complex(t)) for t in rt[i:i+4]]) for i in range(0,len(rt),4)]
  A,B=build(cm,m.pi/16,m.mpf(str(q)),32,True)
  lam,rr,res=inverse_iteration(A,seed,m.mpc(complex(val)) + m.mpf('.05'))
  if baseline is None:baseline=lam
  row=dict(M=M,q=q,dps=50,lambda_re=str(lam.real),lambda_im=str(lam.imag),shift=str((lam-baseline).real),residual=str(res))
  out.append(row);print(row,flush=True);rowsave('high_precision.csv',out)
