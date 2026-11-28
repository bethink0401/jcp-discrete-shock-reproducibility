"""Recompute Rusanov steady shocks; never reuse a research-flux base."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import json
import numpy as np
from scipy.optimize import least_squares
from core import far_states,primitive,normal_residual,normal_flux,face_jacobian,assemble

ROOT=Path(__file__).resolve().parent

def solve_base(M,n=64):
    left,right=far_states(M);dx=1/n;c=np.array([4*i+k for i in range(n) for k in (0,1,3)])
    scale=np.array([1.,left[1],left[3]])
    fscale=np.maximum(abs(normal_flux(left,right*0+left)[[0,1,3]]),1.)
    s=(1+np.tanh((np.arange(n)-(n-1)/2)/2))/2
    start=left[None,:]*(1-s[:,None])+right[None,:]*s[:,None]
    target_mass=np.sum(start[:,0])
    def unpack(x):
        U=np.zeros((n,4));U[:,[0,1,3]]=x.reshape(n,3)*scale;return U
    def fun(x):
        U=unpack(x)
        with np.errstate(divide='ignore',invalid='ignore'):
            rho,_,_,p=primitive(U)
        if np.any(rho<=0) or np.any(p<=0) or not np.all(np.isfinite(p)):
            return np.full(3*n+1,1e10*(1+np.linalg.norm(x)))
        r=normal_residual(U,left,dx)[:,[0,1,3]]*dx/fscale
        return np.r_[r.ravel(),(np.sum(U[:,0])-target_mass)/n]
    def jac(x):
        U=unpack(x);jl,jr=face_jacobian(np.vstack((left,U)),np.vstack((U,U[-1])))
        A=assemble(jl,jr,dx)[np.ix_(c,c)]
        A=A*dx/np.tile(fscale,n)[:,None]*np.tile(scale,n)[None,:]
        mass=np.zeros(3*n);mass[::3]=1/n
        return np.vstack((A,mass))
    x=start[:,[0,1,3]]/scale
    ans=least_squares(fun,x.ravel(),jac=jac,xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=400)
    U=unpack(ans.x)
    r=normal_residual(U,left,dx)
    rho,u,v,p=primitive(U)
    result=dict(M=M,Nx=n,nfev=ans.nfev,status=int(ans.status),message=ans.message,
                normalized_flux_residual=float(np.max(abs(r[:,[0,1,3]]*dx/fscale))),raw_residual=float(np.max(abs(r))),
                mass_constraint_error=float((sum(U[:,0])-target_mass)/n),min_density=float(min(rho)),min_pressure=float(min(p)),
                provenance='New standard Rusanov solve from Rankine-Hugoniot/tanh initialization; phase is total density; fixed inflow/copy outflow.')
    print(json.dumps(result),flush=True)
    if result['normalized_flux_residual']>1e-10 or min(p)<=0 or min(rho)<=0:raise RuntimeError('Base failed')
    d=ROOT/'data';d.mkdir(exist_ok=True)
    np.savez(d/f'rusanov_M{M}_N{n}.npz',U=U,inflow=left,scale=np.tile([1,left[1],left[1],left[3]],n))
    return result

if __name__=='__main__':
    data=[solve_base(M) for M in (6,10)]
    (ROOT/'data/base_checks.json').write_text(json.dumps(data,indent=2))
