"""Sparse shift-invert comparator; no full-spectrum solve in timed queries.

Both left/right solves reuse one sparse LU. All LU setup is inside the query.
Callers provide fixed state scaling before calling this function and retain
warm starts. Residuals are backward-error diagnostics, not forward guarantees.
"""
import numpy as np
from scipy.sparse import csc_matrix,eye
from scipy.sparse.linalg import eigs,splu,LinearOperator,norm

def target_pair(A,target,right_seed=None,left_seed=None,need_left=True,tol=1e-12):
    A=csc_matrix(A,dtype=complex);n=A.shape[0]
    sigma=complex(target)+.05+.02j
    lu=splu(A-sigma*eye(n,format='csc',dtype=complex))
    inv=LinearOperator(A.shape,matvec=lu.solve,dtype=complex)
    values,vectors=eigs(A,k=2,sigma=sigma,OPinv=inv,which='LM',v0=right_seed,ncv=min(n,16),tol=tol,maxiter=3000)
    j=np.argmin(abs(values-target));value=values[j];r=vectors[:,j]
    size=norm(A,ord=np.inf)
    result=dict(value=value,right=r,right_residual=np.linalg.norm(A@r-value*r)/(size*np.linalg.norm(r)),local_gap=float(abs(values[1-j]-value)))
    if need_left:
        AH=A.getH();inverse_H=LinearOperator(A.shape,matvec=lambda x:lu.solve(x,trans='H'),dtype=complex)
        lv,L=eigs(AH,k=2,sigma=sigma.conjugate(),OPinv=inverse_H,which='LM',v0=left_seed,ncv=min(n,16),tol=tol,maxiter=3000)
        k=np.argmin(abs(lv-value.conjugate()));l=L[:,k]
        result.update(left=l,left_residual=np.linalg.norm(AH@l-value.conjugate()*l)/(norm(AH,ord=np.inf)*np.linalg.norm(l)),condition=np.linalg.norm(l)*np.linalg.norm(r)/abs(np.vdot(l,r)))
    return result

def sensitivity(pair,B):
    return np.vdot(pair['left'],B@pair['right'])/np.vdot(pair['left'],pair['right'])
