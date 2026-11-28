"""Endpoint-only discrete parameter selection; run prediction before validation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json, csv, argparse, hashlib
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from spectral import components, symbol, mode, channel
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
def save(name,x): (DATA/name).write_text(json.dumps(x,indent=2))
def rowsave(name,rows):
 with (DATA/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def setup(M):
 z=np.load(DATA/f'accepted_main_M{M}_N128.npz')
 return components(z['U'],z['inflow'],1/128,h=1e-25)
def predictor(co):
 c=np.array([4*i+j for i in range(128) for j in [0,1,3]]);s=np.arange(128)*4+2
 A=symbol(co,np.pi,1/32,0);B=channel(co,np.pi,1/32)
 val,l,r,k=mode(A[np.ix_(c,c)])
 Ay=np.zeros_like(A)
 for i in range(128): Ay[4*i:4*i+4,4*i:4*i+4]=co['Ay'][i]
 E=-Ay[np.ix_(c,s)]*32;F=-Ay[np.ix_(s,c)]*32
 S=A[np.ix_(s,s)];Bs=B[np.ix_(s,s)];fr=F@r;le=l.conj()@E;lr=np.vdot(l,r)
 def chi(q):
  H=val*np.eye(128)-S-q*Bs
  return float((-le@solve(H,Bs@solve(H,fr))/lr/16).real)
 def integral(q,n):
  if q==0:return 0.
  x,w=np.polynomial.legendre.leggauss(n)
  return sum(q/2*wi*chi(q/2*(xi+1)) for xi,wi in zip(x,w))
 return val,chi,integral
def predict():
 protocol=dict(problem='Maximize q from a fixed discrete set subject to a modal growth-increment budget; no stabilization claim.',
   q_candidates=[round(float(x),3) for x in np.arange(0,.376,.025)]+[.396],
   Mach=[6,10],Nx=128,Ny=32,ell=15,dx=1/128,dy=1/32,
   budgets=[2.5e-7,5e-7,1e-6],prediction='delta^6 integral_0^q Re chi6(s) ds',
   rule='largest q with predicted increment <= budget, no safety factor, no refit',
   success='selected q is feasible and equals largest directly verified feasible candidate',
   limitations='Existing q=.396 results and asymptotic behavior were known. This is a new frozen decision rule, not an externally preregistered or historically blind experiment. Budget values are illustrative design tolerances, not physical thresholds.')
 save('protocol_before_selection.json',protocol)
 predictions=[]; selections=[]
 delta=np.pi/16
 for M in protocol['Mach']:
  co=setup(M);val,chi,I=predictor(co)
  rr=[]
  for q in protocol['q_candidates']:
   i8=I(q,8);i4=I(q,4)
   rr.append(dict(M=M,q=q,endpoint_lambda=val.real,chi6=chi(q),integral8=i8,
      predicted_shift=delta**6*i8,quadrature_difference=delta**6*abs(i8-i4)))
  predictions+=rr
  for budget in protocol['budgets']:
   pick=max((r for r in rr if r['predicted_shift']<=budget),key=lambda r:r['q'])
   selections.append(dict(M=M,budget=budget,q_selected=pick['q'],predicted_shift=pick['predicted_shift']))
 rowsave('endpoint_predictions.csv',predictions);save('frozen_selections.json',selections)
 print(json.dumps(selections,indent=2),flush=True)
def validate():
 protocol=json.loads((DATA/'protocol_before_selection.json').read_text())
 frozen=json.loads((DATA/'frozen_selections.json').read_text())
 rr=[];checks=[]
 for M in protocol['Mach']:
  co=setup(M);end=predictor(co)[0];prev=end;baseline=None;oldr=None
  for q in protocol['q_candidates']:
   A=symbol(co,15*np.pi/16,1/32,q,(.5,.25));val,l,r,k=mode(A,prev)
   gapvals=np.linalg.eigvals(A);gap=float(np.sort(abs(gapvals-val))[1])
   overlap=1. if oldr is None else float(abs(np.vdot(oldr,r))/np.linalg.norm(oldr)/np.linalg.norm(r))
   if baseline is None:baseline=val
   rr.append(dict(M=M,q=q,lambda_re=val.real,lambda_im=val.imag,shift=(val-baseline).real,
      eigen_residual=float(np.linalg.norm(A@r-val*r)/(np.linalg.norm(A)*np.linalg.norm(r))),gap=gap,overlap=overlap,condition=k))
   prev=val;oldr=r
  for s in [x for x in frozen if x['M']==M]:
   actual=next(r for r in rr if r['M']==M and r['q']==s['q_selected'])
   feasible=[r for r in rr if r['M']==M and r['shift']<=s['budget']]
   best=max(feasible,key=lambda r:r['q'])
   checks.append(dict(**s,actual_shift=actual['shift'],relative_error=abs(s['predicted_shift']/actual['shift']-1),
     feasible=bool(actual['shift']<=s['budget']),direct_best_q=best['q'],same_choice=best['q']==s['q_selected']))
 rowsave('full_candidate_validation.csv',rr);rowsave('selection_validation.csv',checks)
 print(json.dumps(checks,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['predict','validate']);a=p.parse_args()
 (predict if a.stage=='predict' else validate)()
