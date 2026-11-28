"""Cancellation-avoiding leading endpoint displacement, without quadrature.

These are leading-coefficient evaluations, not exact finite-delta eigenvalues.
E_p and F_p must already include the leading stencil factors (1/4 each for
the manuscript wide stencil). No research data are generated in this module.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded

@dataclass
class AffineEndpoint:
    eigenvalue: complex
    S0: np.ndarray
    B: np.ndarray
    left_E: np.ndarray
    F_right: np.ndarray
    q_reference: float = 0.0
    power: int = 6

    def __post_init__(self):
        self.S0=np.asarray(self.S0,dtype=complex)
        self.B=np.asarray(self.B,dtype=complex)
        self.left_E=np.asarray(self.left_E,dtype=complex).reshape(-1)
        self.F_right=np.asarray(self.F_right,dtype=complex).reshape(-1)
        n=len(self.F_right)
        if self.S0.shape!=(n,n) or self.B.shape!=(n,n) or len(self.left_E)!=n:
            raise ValueError('Inconsistent complementary-block dimensions')
        # This backend must not silently discard off-band couplings.
        ii,jj=np.indices((n,n));outside=abs(ii-jj)>1
        if np.any(self.S0[outside]!=0) or np.any(self.B[outside]!=0):
            raise ValueError('This low-cost backend requires exactly tridiagonal S0 and B')
        self._s0=self._band(self.S0);self._b=self._band(self.B)
        self._base_vector=self.solve(self.q_reference,self.F_right)
        self._shared_rhs=self.multiply_B(self._base_vector)

    @staticmethod
    def _band(A):
        n=len(A);ab=np.zeros((3,n),complex)
        ab[0,1:]=np.diag(A,1);ab[1]=np.diag(A);ab[2,:-1]=np.diag(A,-1)
        return ab

    def solve(self,q,rhs):
        ab=-self._s0-q*self._b
        ab[1]+=self.eigenvalue
        return solve_banded((1,1),ab,rhs,check_finite=False)

    def multiply_B(self,z):
        out=self._b[1]*z
        out[:-1]+=self._b[0,1:]*z[1:]
        out[1:]+=self._b[2,:-1]*z[:-1]
        return out

    def coefficient(self,q):
        """l*E R(q) B R(q)F r/(l*r), with normalized left_E supplied."""
        z=self.solve(q,self.F_right)
        return self.left_E@self.solve(q,self.multiply_B(z))

    def displacement_coefficient(self,q):
        """Integral of the leading sensitivity coefficient from q_reference."""
        dq=q-self.q_reference
        if dq==0:return 0j
        return dq*(self.left_E@self.solve(q,self._shared_rhs))

    def shifts(self,candidates,delta):
        return delta**self.power*np.array([self.displacement_coefficient(q) for q in candidates])

    def quadrature_shift(self,q,delta,order=8):
        """Original quadrature formulation for equivalence/timing comparison."""
        dq=q-self.q_reference
        if dq==0:return 0j
        x,w=np.polynomial.legendre.leggauss(order)
        return delta**self.power*dq/2*sum(wi*self.coefficient(self.q_reference+dq*(xi+1)/2) for xi,wi in zip(x,w))
