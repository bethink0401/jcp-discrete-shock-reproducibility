import sys,json,csv
from pathlib import Path
import numpy as np
import os
ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0,'output/prediction_guard')
from adapter import Model

root=Path('output/prediction_guard')
registry=json.loads((root/'data/registry.json').read_text())['cases']
rows=[]
for path in sorted((root/'cases').glob('*.npz')):
 model=Model(path);ep=model.ep;n=len(ep.B)
 qs=registry[model.fingerprint]['q_by_quantity']['displacement']
 z0=ep.solve(0.,ep.F_right);h0=ep.B@z0
 for q in qs:
  A=ep.eigenvalue*np.eye(n)-ep.S0-q*ep.B
  An=np.linalg.norm(A,2)
  def residual(x,rhs):
   return float(np.linalg.norm(A@x-rhs)/(An*np.linalg.norm(x)+np.linalg.norm(rhs)))
  z=ep.solve(q,ep.F_right);rhs=ep.B@z;w=ep.solve(q,rhs)
  y=ep.solve(q,h0)
  rows.append(dict(case=path.stem,q=q,eta_z=residual(z,ep.F_right),eta_w=residual(w,rhs),eta_y=residual(y,h0)))
with open('paper/section4/linear_solve_audit.csv','w') as f:
 wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
result={'bases':len(set(r['case'] for r in rows)),'parameter_points':len(rows),
        'linear_solves':3*len(rows),'max_residual':max(r[k] for r in rows for k in ['eta_z','eta_w','eta_y'])}
Path('paper/section4/linear_solve_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
