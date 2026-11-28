"""Algebra/software checks only. These are NOT Euler/shock benchmark results."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve,eig
from closed_endpoint import AffineEndpoint
from targeted_modes import target_pair,sensitivity

rng=np.random.default_rng(1062026);n=24
S=np.diag(-np.linspace(2,4,n))+np.diag(np.full(n-1,.31),1)+np.diag(np.full(n-1,-.17),-1)
B=np.diag(-np.linspace(.1,.5,n))+np.diag(np.full(n-1,.04),1)
lam=.7+.2j;left=rng.normal(size=n)+1j*rng.normal(size=n);rhs=rng.normal(size=n)+1j*rng.normal(size=n)
model=AffineEndpoint(lam,S,B,left,rhs,q_reference=.05)
checks=[]
for q in [.05,.075,.175,.396]:
    result=model.displacement_coefficient(q)
    truth=left@(solve(lam*np.eye(n)-S-q*B,rhs)-solve(lam*np.eye(n)-S-.05*B,rhs))
    quad=model.quadrature_shift(q,1.,32)
    rel=abs(result-quad)/max(abs(result),1e-30)
    checks.append(dict(q=q,relative_to_32_point_quadrature=float(rel),absolute_to_resolvent_difference=float(abs(result-truth))))
    assert abs(result-quad)<2e-13*max(1,abs(result))
    assert abs(result-truth)<2e-13*max(1,abs(result))

# Independent complete block eigenproblem checks: retain a delta^2 diagonal
# correction so the leading displacement has a genuine delta^2 relative error.
C=np.diag([.7,-.8,-1.2]);E=rng.normal(size=(3,n))*.08;F=rng.normal(size=(n,3))*.08
V=np.diag([.4,.1,-.2]);ell=np.array([1.,0,0]);r=ell.copy()
end=AffineEndpoint(.7,S,B,ell@E,F@r,power=6)
out=[]
for delta in [.2,.1,.05]:
    values=[];pair=None
    for q in [0,.396]:
        A=np.block([[C+delta**2*V,delta**3*E],[delta**3*F,S+q*B]])
        ev=eig(A,left=False,right=False);exact=ev[np.argmin(abs(ev-.7))]
        pair=target_pair(A,.7)
        assert abs(pair['value']-exact)<1e-11
        assert pair['right_residual']<1e-11 and pair['left_residual']<1e-11
        values.append(exact)
    direct=values[1]-values[0];pred=end.shifts([.396],delta)[0]
    out.append(dict(delta=delta,direct_shift=float(direct.real),predicted_shift=float(pred.real),relative_error=float(abs(pred-direct)/abs(direct))))
assert out[-1]['relative_error']<out[0]['relative_error']

# Independently verify the direct left/right sensitivity against symmetric
# parameter differences; this tests conjugation conventions and LU reuse.
delta=.15;q=.1;A=np.block([[C+delta**2*V,delta**3*E],[delta**3*F,S+q*B]])
BB=np.zeros_like(A);BB[3:,3:]=B
pair=target_pair(A,.7);s=sensitivity(pair,BB);h=.001
v=[]
for sign in [-1,1]:
    e=eig(A+sign*h*BB,left=False,right=False);v.append(e[np.argmin(abs(e-pair['value']))])
fd=(v[1]-v[0])/(2*h);assert abs(fd-s)/abs(s)<.01

report=dict(status='algebra_and_solver_component_checks_passed',euler_or_shock_data_used=False,performance_benchmark_run=False,
    quadrature_equivalence=checks,synthetic_full_block_checks=out,sensitivity_parameter_difference_relative_error=float(abs(fd-s)/abs(s)))
(Path(__file__).parent/'component_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
